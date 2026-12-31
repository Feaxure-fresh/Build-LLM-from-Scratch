"""A compact but complete pretraining trainer inspired by OLMo-core."""

from __future__ import annotations

from contextlib import nullcontext
import json
import math
from pathlib import Path
import time

import torch
import torch.distributed as dist

from checkpoint import CheckpointManager, rng_state, restore_rng_state
from config import TrainConfig
from distributed import DistributedContext
from optimizer import LearningRateSchedule, SkipStepGuard, build_optimizer
from precision import autocast_context, compute_dtype
from pretrain_data import build_dataloader


def unwrap(model):
    return model.module if hasattr(model, "module") else model


def maybe_wrap_fsdp(model, config: TrainConfig, distributed: DistributedContext):
    if not config.parallel.use_fsdp:
        return model
    if distributed.world_size == 1:
        return model
    if any((config.parallel.tensor_parallel_size > 1,
            config.parallel.context_parallel_size > 1,
            config.parallel.expert_parallel_size > 1)):
        raise ValueError("The baseline FSDP path currently composes only with data parallelism")
    from torch.distributed.fsdp import CPUOffload, FullyShardedDataParallel as FSDP, MixedPrecision
    return FSDP(
        model, process_group=distributed.group("data").group,
        use_orig_params=True,
        mixed_precision=MixedPrecision(
            param_dtype=compute_dtype(config),
            reduce_dtype=getattr(torch, config.mixed_precision.reduce_dtype),
            buffer_dtype=torch.float32,
        ),
        cpu_offload=CPUOffload(offload_params=config.parallel.fsdp_cpu_offload),
        device_id=distributed.device if distributed.device.type == "cuda" else None,
    )


class Callback:
    def on_train_start(self, trainer): pass
    def on_step_end(self, trainer, metrics): pass
    def on_train_end(self, trainer): pass


class JsonLogger(Callback):
    def __init__(self, output_dir, enabled=True):
        self.path, self.enabled, self.file = Path(output_dir) / "metrics.jsonl", enabled, None

    def on_train_start(self, trainer):
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.file = self.path.open("a" if trainer.resumed else "w")

    def on_step_end(self, trainer, metrics):
        if self.file and (trainer.step == 1 or trainer.step % trainer.config.log_every == 0):
            line = json.dumps(metrics)
            self.file.write(line + "\n"); self.file.flush(); print(line)

    def on_train_end(self, trainer):
        if self.file:
            self.file.close()


class EvaluationCallback(Callback):
    def on_step_end(self, trainer, metrics):
        if trainer.step % trainer.config.eval_every == 0 or trainer.should_stop:
            result = trainer.evaluate()
            metrics.update(result)
            if trainer.distributed.is_main:
                print(json.dumps({"step": trainer.step, **result}))


class CheckpointCallback(Callback):
    def on_step_end(self, trainer, metrics):
        if trainer.step % trainer.config.checkpoint_every == 0 or trainer.should_stop:
            trainer.save_checkpoint()


class Trainer:
    def __init__(self, config: TrainConfig, distributed: DistributedContext,
                 model: torch.nn.Module, train_loader, validation_loader):
        self.config, self.distributed = config, distributed
        self.model = maybe_wrap_fsdp(model, config, distributed)
        if config.compile_model:
            self.model = torch.compile(self.model)
        self.train_loader, self.validation_loader = train_loader, validation_loader
        self.optimizer = build_optimizer(self.model, config.optimizer)
        tokens_per_step = config.batch_size * config.sequence_length * distributed.data_world_size
        schedule_steps = min(config.steps, math.ceil(config.token_budget / tokens_per_step)
                             if config.token_budget else config.steps)
        self.scheduler = LearningRateSchedule(self.optimizer, config.optimizer, schedule_steps)
        self.guard = SkipStepGuard(config.optimizer.skip_step_window,
                                   config.optimizer.skip_step_sigma)
        self.checkpoints = CheckpointManager(config.output_dir, distributed,
                                             config.keep_checkpoints)
        self.step = self.tokens_seen = 0
        self.started = time.perf_counter()
        self.resumed = False
        self.callbacks = [EvaluationCallback(), CheckpointCallback(),
                          JsonLogger(config.output_dir, distributed.is_main)]
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=compute_dtype(config) == torch.float16 and distributed.device.type == "cuda"
        )

    @property
    def should_stop(self):
        return self.step >= self.config.steps or (
            self.config.token_budget is not None and self.tokens_seen >= self.config.token_budget
        )

    def _autocast(self):
        return autocast_context(self.config, self.distributed.device)

    def _batch_context(self, batch):
        inputs = self._split_context(batch["input_ids"].to(self.distributed.device))
        labels = self._split_context(batch["labels"].to(self.distributed.device))
        documents = batch.get("document_ids")
        if documents is not None:
            documents = documents.to(self.distributed.device)
        return inputs, labels, documents

    def _backward_weight(self, micro_labels, all_labels):
        # Normalize over valid targets, including CP partitions and padded batches.
        # DP replicas are averaged by synchronization, so compensate for that average.
        count = (all_labels != -100).sum().float()
        if self.distributed.world_size > 1:
            dist.all_reduce(count)
        valid = (micro_labels != -100).sum().float()
        return valid * self.distributed.world_size / count.clamp(min=1)

    def _split_context(self, tensor):
        cp = self.distributed.group("context")
        return tensor.chunk(cp.size, dim=1)[cp.rank].contiguous()

    def _sync_gradients(self):
        """Average replicated gradients while leaving TP/EP parameter shards local."""
        if self.distributed.world_size == 1 or self.config.parallel.use_fsdp:
            return
        dp, cp, ep, tp = (self.distributed.group(name)
                          for name in ("data", "context", "expert", "tensor"))
        for parameter in self.model.parameters():
            if parameter.grad is None:
                continue
            gradient = parameter.grad.to(getattr(torch, self.config.mixed_precision.reduce_dtype))
            for group in (dp, cp):
                if group.size > 1:
                    dist.all_reduce(gradient, group=group.group)
                    gradient.div_(group.size)
            if ep.size > 1 and not getattr(parameter, "_ep_sharded", False):
                dist.all_reduce(gradient, group=ep.group)
                gradient.div_(ep.size)
            if tp.size > 1 and getattr(parameter, "_tp_sum_grad", False):
                dist.all_reduce(gradient, group=tp.group)
            parameter.grad.copy_(gradient.to(parameter.grad.dtype))

    def _reduce_mean(self, value: torch.Tensor):
        result = value.detach().float()
        if self.distributed.world_size > 1:
            dist.all_reduce(result)
            result /= self.distributed.world_size
        return float(result)

    def _clip_grad_norm(self):
        """Compute one norm without double-counting replicated model-parallel weights."""
        if hasattr(self.model, "clip_grad_norm_"):
            return self.model.clip_grad_norm_(self.config.optimizer.grad_clip)
        squared = torch.zeros((), device=self.distributed.device)
        dp = self.config.parallel.data_parallel_size
        cp = self.config.parallel.context_parallel_size
        tp = self.config.parallel.tensor_parallel_size
        ep = self.config.parallel.expert_parallel_size
        for parameter in self.model.parameters():
            if parameter.grad is None:
                continue
            replication = dp * cp
            if not getattr(parameter, "_tp_sharded", False):
                replication *= tp
            if not getattr(parameter, "_ep_sharded", False):
                replication *= ep
            squared += parameter.grad.detach().float().pow(2).sum() / replication
        if self.distributed.world_size > 1:
            dist.all_reduce(squared)
        norm = squared.sqrt()
        scale = (self.config.optimizer.grad_clip / (norm + 1e-6)).clamp(max=1.0)
        for parameter in self.model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(scale.to(parameter.grad.dtype))
        return norm

    def dry_run(self):
        """Compile kernels and catch shape/OOM failures without changing training state."""
        state = rng_state()
        sampler_state = self.train_loader.sampler.state_dict()
        batch = next(iter(self.train_loader))
        inputs, labels, documents = self._batch_context(batch)
        micro_inputs, micro_labels = inputs[:self.config.microbatch_size], labels[:self.config.microbatch_size]
        with self._autocast():
            losses = self.model(micro_inputs, micro_labels,
                                position_offset=self.distributed.group("context").rank * inputs.shape[1],
                                document_ids=(documents[:self.config.microbatch_size]
                                              if documents is not None else None))
        losses["loss"].backward()
        self.optimizer.zero_grad(set_to_none=True)
        # A dry run consumed sampler indices; reset it and the random streams.
        self.train_loader.sampler.load_state_dict(sampler_state)
        restore_rng_state(state)

    def _train_step(self, batch):
        inputs, labels, documents = self._batch_context(batch)
        totals = {name: 0.0 for name in ("loss", "cross_entropy", "z_loss",
                                        "load_balance_loss")}
        self.optimizer.zero_grad(set_to_none=True)
        for start in range(0, inputs.shape[0], self.config.microbatch_size):
            stop = start + self.config.microbatch_size
            micro_inputs, micro_labels = inputs[start:stop], labels[start:stop]
            with self._autocast():
                losses = self.model(
                    micro_inputs, micro_labels,
                    position_offset=self.distributed.group("context").rank * inputs.shape[1],
                    document_ids=documents[start:stop] if documents is not None else None,
                )
                microbatch_weight = float(self._backward_weight(micro_labels, labels))
                scaled_loss = losses["loss"] * microbatch_weight
            self.scaler.scale(scaled_loss).backward()
            for name in totals:
                totals[name] += float(losses[name].detach()) * microbatch_weight
        self.scaler.unscale_(self.optimizer)
        self._sync_gradients()
        grad_norm = self._clip_grad_norm()
        learning_rate = self.scheduler.step(self.step)
        skipped = self.guard.should_skip(totals["cross_entropy"], float(grad_norm))
        if self.distributed.world_size > 1:
            decision = torch.tensor(int(skipped), device=self.distributed.device)
            dist.all_reduce(decision, op=dist.ReduceOp.MAX)
            skipped = bool(decision.item())
        if not skipped:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        return totals, float(grad_norm), learning_rate, skipped

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        self.validation_loader.sampler.epoch = 0
        self.validation_loader.sampler.offset = 0
        total, count = 0.0, 0
        for index, batch in enumerate(self.validation_loader):
            if index >= self.config.eval_batches:
                break
            inputs, labels, documents = self._batch_context(batch)
            with self._autocast():
                losses = self.model(
                    inputs, labels,
                    position_offset=self.distributed.group("context").rank * inputs.shape[1],
                    document_ids=documents,
                )
            valid = (labels != -100).sum()
            total += self._reduce_mean(losses["cross_entropy"] * valid)
            count += self._reduce_mean(valid)
        self.model.train()
        if not count:
            raise ValueError("Validation loader produced no batches")
        mean = total / count
        return {"validation_loss": mean,
                "validation_perplexity": math.exp(min(mean, 20.0))}

    def save_checkpoint(self):
        self.checkpoints.save(
            self.step, model=self.model, optimizer=self.optimizer,
            sampler=self.train_loader.sampler,
            trainer_state={"step": self.step, "tokens_seen": self.tokens_seen},
            guard=self.guard, scaler=self.scaler, config=self.config,
        )

    def maybe_resume(self):
        if self.config.resume:
            state = self.checkpoints.load_latest(
                model=self.model, optimizer=self.optimizer, sampler=self.train_loader.sampler,
                guard=self.guard, map_location=self.distributed.device,
                scaler=self.scaler, config=self.config,
            )
            if state:
                self.step, self.tokens_seen = state["step"], state["tokens_seen"]
                self.resumed = True
                return
        if self.config.init_checkpoint:
            self.checkpoints.load(
                self.config.init_checkpoint, model=self.model, optimizer=self.optimizer,
                sampler=self.train_loader.sampler, guard=self.guard,
                map_location=self.distributed.device, config=self.config,
                load_optimizer=self.config.load_optimizer_state, restore_trainer=False,
            )

    def fit(self):
        self.maybe_resume()
        if not self.resumed:
            self.dry_run()
        for callback in self.callbacks:
            callback.on_train_start(self)
        metrics = {"step": self.step, "tokens_seen": self.tokens_seen,
                   "stage": self.config.stage_name}
        iterator = iter(self.train_loader)
        while not self.should_stop:
            try:
                batch = next(iterator)
            except StopIteration:
                self.train_loader.sampler.next_epoch()
                iterator = iter(self.train_loader)
                batch = next(iterator)
            self.step += 1
            local_sequences = batch["labels"].shape[0]
            self.tokens_seen += (local_sequences * self.config.sequence_length *
                                 self.distributed.data_world_size)
            totals, grad_norm, learning_rate, skipped = self._train_step(batch)
            metrics = {
                "step": self.step, "tokens_seen": self.tokens_seen,
                "stage": self.config.stage_name,
                **{name: self._reduce_mean(torch.tensor(value, device=self.distributed.device))
                   for name, value in totals.items()},
                "grad_norm": grad_norm, "learning_rate": learning_rate,
                "optimizer_step_skipped": skipped,
                "seconds": time.perf_counter() - self.started,
            }
            for callback in self.callbacks:
                callback.on_step_end(self, metrics)
        for callback in self.callbacks:
            callback.on_train_end(self)
        return metrics


def build_loaders(config: TrainConfig, distributed: DistributedContext):
    common = dict(root=config.data_root, sequence_length=config.sequence_length,
                  batch_size=config.batch_size, seed=config.seed,
                  rank=distributed.data_rank, world_size=distributed.data_world_size,
                  document_packing=config.document_packing,
                  intra_document_masking=config.intra_document_masking)
    return (build_dataloader(split="train", shuffle=True, **common),
            build_dataloader(split="validation", shuffle=False, **common))
