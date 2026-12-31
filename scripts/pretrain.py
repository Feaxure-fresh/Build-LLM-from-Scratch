#!/usr/bin/env python3
"""Run the configurable GPT-600 OLMo-style pretraining baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from config import TrainConfig, resolve_paths
from distributed import (DistributedContext, seed_everything,
                         synchronize_model_parameters)
from model import TinyDecoderLM
from trainer import Trainer, build_loaders
from precision import configure_precision

ROOT = Path(__file__).resolve().parents[1]


def set_nested(raw, expression):
    key, separator, value = expression.partition("=")
    if not separator:
        raise ValueError(f"Override must have KEY=VALUE form: {expression}")
    target = raw
    parts = key.split(".")
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    try:
        target[parts[-1]] = json.loads(value)
    except json.JSONDecodeError:
        target[parts[-1]] = value


def parse_config():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/baseline.json")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=JSON_VALUE",
                        help="Override a dotted config value; repeat as needed")
    # Compatibility/convenience flags for the original tutorial command.
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--microbatch-size", type=int)
    parser.add_argument("--sequence-length", type=int)
    parser.add_argument("--dim", type=int)
    parser.add_argument("--heads", type=int)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--mlp-hidden-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--grad-clip", type=float)
    parser.add_argument("--eval-batches", type=int)
    parser.add_argument("--log-every", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    raw = json.loads(args.config.read_text())
    mapping = {
        "steps": "steps", "batch_size": "batch_size",
        "microbatch_size": "microbatch_size", "sequence_length": "sequence_length",
        "seed": "seed", "device": "device", "output_dir": "output_dir",
        "eval_batches": "eval_batches", "log_every": "log_every",
        "dim": "model.dim", "heads": "model.num_heads", "layers": "model.num_layers",
        "mlp_hidden_size": "model.mlp_hidden_size",
        "learning_rate": "optimizer.learning_rate",
        "weight_decay": "optimizer.weight_decay", "grad_clip": "optimizer.grad_clip",
    }
    for argument, key in mapping.items():
        value = getattr(args, argument)
        if value is not None:
            set_nested(raw, f"{key}={json.dumps(value)}")
    for expression in args.set:
        set_nested(raw, expression)
    return resolve_paths(TrainConfig.from_dict(raw), ROOT)


def main():
    config = parse_config()
    distributed = DistributedContext.initialize(config.parallel, config.device)
    try:
        config.validate(distributed.world_size)
        seed_everything(config.seed, distributed.global_rank)
        manifest = json.loads((Path(config.data_root) / "manifest.json").read_text())
        config.model.vocab_size = manifest["vocab_size"]
        model = TinyDecoderLM(
            config.model,
            tensor_group=distributed.group("tensor"),
            context_group=distributed.group("context"),
            expert_group=distributed.group("expert"),
            activation_checkpointing=config.activation_checkpointing,
        ).to(distributed.device)
        configure_precision(model, config, distributed.device)
        synchronize_model_parameters(model, distributed)
        parameter_count = model.num_parameters()
        train_loader, validation_loader = build_loaders(config, distributed)
        output_dir = Path(config.output_dir)
        if distributed.is_main:
            output_dir.mkdir(parents=True, exist_ok=True)
            run = {"config": config.to_dict(), "parameters_on_rank": parameter_count,
                   "world_size": distributed.world_size, "torch_version": torch.__version__}
            (output_dir / "config.json").write_text(json.dumps(run, indent=2) + "\n")
        distributed.barrier()
        Trainer(config, distributed, model, train_loader, validation_loader).fit()
    finally:
        distributed.close()


if __name__ == "__main__":
    main()
