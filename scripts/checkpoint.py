"""Topology-preserving distributed checkpoints for learning and resumption."""

from __future__ import annotations

import json
from pathlib import Path
import random
import shutil

import numpy as np
import torch


def model_state_dict(model):
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
    try:
        from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP,
                                            ShardedStateDictConfig, StateDictType)
    except ImportError:
        FSDP = ()
    if isinstance(model, FSDP):
        with FSDP.state_dict_type(
            model, StateDictType.SHARDED_STATE_DICT,
            ShardedStateDictConfig(offload_to_cpu=True),
        ):
            return model.state_dict()
    return model.state_dict()


def load_model_state_dict(model, state):
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
    try:
        from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP,
                                            ShardedStateDictConfig, StateDictType)
    except ImportError:
        FSDP = ()
    if isinstance(model, FSDP):
        with FSDP.state_dict_type(
            model, StateDictType.SHARDED_STATE_DICT,
            ShardedStateDictConfig(offload_to_cpu=True),
        ):
            model.load_state_dict(state)
    else:
        model.load_state_dict(state)


def optimizer_state_dict(model, optimizer, state=None):
    """Translate FSDP optimizer state by parameter name instead of rank-local IDs."""
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
    from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP,
        ShardedStateDictConfig, ShardedOptimStateDictConfig, StateDictType)
    if isinstance(model, FSDP):
        with FSDP.state_dict_type(model, StateDictType.SHARDED_STATE_DICT,
                                 ShardedStateDictConfig(offload_to_cpu=True),
                                 ShardedOptimStateDictConfig(offload_to_cpu=True)):
            if state is None:
                return FSDP.optim_state_dict(model, optimizer)
            optimizer.load_state_dict(FSDP.optim_state_dict_to_load(model, optimizer, state))
    elif state is not None:
        optimizer.load_state_dict(state)
    else:
        return optimizer.state_dict()


def rng_state():
    state = {"python": random.getstate(), "numpy": np.random.get_state(),
             "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


class CheckpointManager:
    """Save one file per rank, allowing TP/CP/EP-local state to be restored exactly."""

    def __init__(self, output_dir, distributed, keep=3):
        self.root = Path(output_dir) / "checkpoints"
        self.distributed, self.keep = distributed, keep

    def latest(self):
        marker = self.root / "latest.json"
        if not marker.exists():
            return None
        return self.root / json.loads(marker.read_text())["directory"]

    def save(self, step, *, model, optimizer, sampler, trainer_state, guard,
             scaler=None, config=None):
        directory = self.root / f"step-{step:08d}"
        directory.mkdir(parents=True, exist_ok=True)
        payload = {"model": model_state_dict(model), "optimizer": optimizer_state_dict(model, optimizer),
                   "sampler": sampler.state_dict(), "trainer": trainer_state,
                   "guard": guard.state_dict(), "rng": rng_state(),
                   "world_size": self.distributed.world_size}
        payload["scaler"] = scaler.state_dict() if scaler is not None else {}
        payload["config"] = config.to_dict() if config is not None else None
        torch.save(payload, directory / f"rank-{self.distributed.global_rank:05d}.pt")
        self.distributed.barrier()
        if self.distributed.is_main:
            self.root.mkdir(parents=True, exist_ok=True)
            (self.root / "latest.json").write_text(
                json.dumps({"directory": directory.name, "step": step}, indent=2) + "\n"
            )
            directories = sorted(self.root.glob("step-*"))
            for old in directories[:-self.keep]:
                shutil.rmtree(old)
        self.distributed.barrier()

    def load_latest(self, *, model, optimizer, sampler, guard, map_location,
                    scaler=None, config=None):
        directory = self.latest()
        if directory is None:
            return None
        return self.load(directory, model=model, optimizer=optimizer, sampler=sampler,
                         guard=guard, map_location=map_location, scaler=scaler,
                         config=config, restore_trainer=True)

    def load(self, path, *, model, optimizer, sampler, guard, map_location,
             scaler=None, config=None, restore_trainer=False, load_optimizer=True):
        path = Path(path)
        if path.is_dir() and (path / "checkpoints").is_dir():
            path = path / "checkpoints"
        if path.is_dir() and (path / "latest.json").is_file():
            path = path / json.loads((path / "latest.json").read_text())["directory"]
        if path.is_dir():
            candidate = path / f"rank-{self.distributed.global_rank:05d}.pt"
            require_rank = restore_trainer or (config is not None and config.parallel.use_fsdp)
            path = candidate if candidate.exists() or require_rank else path / "rank-00000.pt"
        payload = torch.load(
            path,
            map_location=map_location, weights_only=False,
        )
        saved = payload.get("config")
        if restore_trainer and payload["world_size"] != self.distributed.world_size:
            raise ValueError("This baseline checkpoint requires the same world size on resume")
        if config is not None and saved is not None:
            current = config.to_dict()
            # Model-parallel shards cannot be reinterpreted as full tensors.
            for key in ("tensor_parallel_size", "expert_parallel_size"):
                if saved["parallel"][key] != current["parallel"][key]:
                    raise ValueError(f"Checkpoint requires matching {key}; consolidate shards first")
            if saved["parallel"]["use_fsdp"] or current["parallel"]["use_fsdp"]:
                if saved["parallel"] != current["parallel"]:
                    raise ValueError("FSDP checkpoint transitions require the same topology")
            if restore_trainer:
                for key in ("model", "parallel", "data_root", "sequence_length", "seed",
                            "batch_size", "document_packing", "intra_document_masking",
                            "optimizer", "mixed_precision", "precision", "stage_name"):
                    if saved[key] != current[key]:
                        raise ValueError(f"Resume changed {key}; use init_checkpoint for a new stage")
        elif payload["world_size"] != self.distributed.world_size:
            raise ValueError("Legacy checkpoints require matching world size")
        load_model_state_dict(model, payload["model"])
        if load_optimizer:
            # A new stage retains moments but uses its own optimizer hyperparameters.
            options = [{k: v for k, v in group.items() if k != "params"}
                       for group in optimizer.param_groups]
            optimizer_state_dict(model, optimizer, payload["optimizer"])
            if not restore_trainer:
                for group, opts in zip(optimizer.param_groups, options):
                    group.update(opts)
        if restore_trainer:
            sampler.load_state_dict(payload["sampler"])
            guard.load_state_dict(payload["guard"])
            restore_rng_state(payload["rng"])
            if scaler is not None and payload.get("scaler"):
                scaler.load_state_dict(payload["scaler"])
        return payload["trainer"]
