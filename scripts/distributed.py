"""Small, explicit distributed topology used by the learning trainer."""

from __future__ import annotations

from dataclasses import dataclass
import os

import torch
import torch.distributed as dist

from config import ParallelConfig


@dataclass(frozen=True)
class GroupInfo:
    group: dist.ProcessGroup | None
    ranks: tuple[int, ...]
    rank: int
    size: int


class DistributedContext:
    """A four-dimensional DP × EP × CP × TP rank mesh.

    The right-most coordinate changes fastest. Every process creates all process
    groups in the same order, which is required by torch.distributed.
    """

    def __init__(self, config: ParallelConfig, device: torch.device):
        self.config = config
        self.device = device
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.global_rank = dist.get_rank() if dist.is_initialized() else 0
        config.validate(self.world_size)
        self.coords = self._coords(self.global_rank)
        groups: dict[str, GroupInfo] = {}
        for axis in ("data", "expert", "context", "tensor"):
            selected = None
            for ranks in self._axis_rank_lists(axis):
                process_group = dist.new_group(ranks=list(ranks)) if self.world_size > 1 else None
                if self.global_rank in ranks:
                    selected = GroupInfo(
                        process_group, ranks, ranks.index(self.global_rank), len(ranks)
                    )
            assert selected is not None
            groups[axis] = selected
        self.groups = groups

    @classmethod
    def initialize(cls, config: ParallelConfig, requested_device: str) -> "DistributedContext":
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if requested_device == "auto":
            if torch.cuda.is_available():
                device = torch.device("cuda", local_rank)
            elif torch.backends.mps.is_available() and world_size == 1:
                device = torch.device("mps")
            else:
                device = torch.device("cpu")
        else:
            device = torch.device(requested_device)
            if device.type == "cuda" and device.index is None:
                device = torch.device("cuda", local_rank)
        if device.type == "cuda":
            torch.cuda.set_device(device)
        if world_size > 1 and not dist.is_initialized():
            dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
        return cls(config, device)

    def _coords(self, rank: int) -> tuple[int, int, int, int]:
        tp = rank % self.config.tensor_parallel_size
        rank //= self.config.tensor_parallel_size
        cp = rank % self.config.context_parallel_size
        rank //= self.config.context_parallel_size
        ep = rank % self.config.expert_parallel_size
        dp = rank // self.config.expert_parallel_size
        return dp, ep, cp, tp

    def _rank(self, dp: int, ep: int, cp: int, tp: int) -> int:
        return (((dp * self.config.expert_parallel_size + ep)
                 * self.config.context_parallel_size + cp)
                * self.config.tensor_parallel_size + tp)

    def _axis_rank_lists(self, axis: str):
        sizes = {
            "data": self.config.data_parallel_size,
            "expert": self.config.expert_parallel_size,
            "context": self.config.context_parallel_size,
            "tensor": self.config.tensor_parallel_size,
        }
        axis_index = {"data": 0, "expert": 1, "context": 2, "tensor": 3}[axis]
        ranges = [
            range(self.config.data_parallel_size),
            range(self.config.expert_parallel_size),
            range(self.config.context_parallel_size),
            range(self.config.tensor_parallel_size),
        ]
        import itertools
        other = [i for i in range(4) if i != axis_index]
        for fixed in itertools.product(*(ranges[i] for i in other)):
            coords = [0, 0, 0, 0]
            for index, value in zip(other, fixed):
                coords[index] = value
            ranks = []
            for value in range(sizes[axis]):
                coords[axis_index] = value
                ranks.append(self._rank(*coords))
            yield tuple(ranks)

    def group(self, axis: str) -> GroupInfo:
        return self.groups[axis]

    @property
    def is_main(self) -> bool:
        return self.global_rank == 0

    @property
    def data_rank(self) -> int:
        """Ranks with different DP or EP coordinates consume different examples."""
        dp, ep, _, _ = self.coords
        return dp * self.config.expert_parallel_size + ep

    @property
    def data_world_size(self) -> int:
        return self.config.data_parallel_size * self.config.expert_parallel_size

    def barrier(self) -> None:
        if self.world_size > 1:
            dist.barrier()

    def close(self) -> None:
        if dist.is_initialized():
            dist.destroy_process_group()


def seed_everything(seed: int, rank: int = 0) -> None:
    import random
    import numpy as np

    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + rank)


def synchronize_model_parameters(model: torch.nn.Module, context: DistributedContext) -> None:
    """Make replicas identical without overwriting tensor/expert-local shards."""
    if context.world_size == 1:
        return
    for parameter in model.parameters():
        for axis in ("data", "context", "tensor", "expert"):
            group = context.group(axis)
            if group.size == 1:
                continue
            if axis == "tensor" and getattr(parameter, "_tp_sharded", False):
                continue
            if axis == "expert" and getattr(parameter, "_ep_sharded", False):
                continue
            dist.broadcast(parameter.data, src=group.ranks[0], group=group.group)
