#!/usr/bin/env python3
"""Execute several stage recipes with the same pretrain.py training engine."""

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

from config import TrainConfig, resolve_paths
from pretrain import ROOT, set_nested


def merge(base, updates):
    result = copy.deepcopy(base)
    for key, value in updates.items():
        result[key] = (merge(result.get(key, {}), value)
                       if isinstance(value, dict) else copy.deepcopy(value))
    return result


def stage_configs(recipe, overrides=()):
    previous = None
    for stage in recipe["stages"]:
        raw = merge(recipe.get("shared", {}), stage)
        if previous is not None and "init_checkpoint" not in stage:
            raw["init_checkpoint"] = previous
        for expression in overrides:
            set_nested(raw, expression)
        config = resolve_paths(TrainConfig.from_dict(raw), ROOT)
        config.validate()
        if previous == config.output_dir:
            raise ValueError("Each stage must have its own output directory")
        previous = config.output_dir
        yield config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/three_stage.json")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--dry-plan", action="store_true",
                        help="Print resolved stage configurations without training")
    args = parser.parse_args()
    configs = list(stage_configs(json.loads(args.config.read_text()), args.set))
    if len({c.output_dir for c in configs}) != len(configs):
        raise ValueError("Stage output directories must be distinct")
    if args.dry_plan:
        print(json.dumps([config.to_dict() for config in configs], indent=2))
        return
    for config in configs:
        output = Path(config.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        path = output / f"stage-config-rank-{int(os.environ.get('RANK', 0)):05d}.json"
        path.write_text(json.dumps(config.to_dict(), indent=2) + "\n")
        subprocess.run([sys.executable, str(ROOT / "scripts/pretrain.py"),
                        "--config", str(path)], check=True)


if __name__ == "__main__":
    main()
