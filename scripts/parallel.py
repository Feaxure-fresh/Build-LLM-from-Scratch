"""Readable tensor-, context-, and expert-parallel primitives."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
from torch import nn
import torch.nn.functional as F

from distributed import GroupInfo
from precision import linear


class _ReduceFromTensorParallel(torch.autograd.Function):
    """Sum partial forward results; replicated losses need identity backward."""

    @staticmethod
    def forward(ctx, x, process_group, size):
        ctx.process_group, ctx.size = process_group, size
        output = x.clone()
        if size > 1:
            dist.all_reduce(output, group=process_group)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None


class _CopyToTensorParallel(torch.autograd.Function):
    """Replicate input in forward and combine shard contributions in backward."""

    @staticmethod
    def forward(ctx, x, process_group, size):
        ctx.process_group, ctx.size = process_group, size
        return x

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.size == 1:
            return grad_output, None, None
        result = grad_output.clone()
        dist.all_reduce(result, group=ctx.process_group)
        return result, None, None


def _all_reduce_sum(x: torch.Tensor, group: GroupInfo) -> torch.Tensor:
    return _ReduceFromTensorParallel.apply(x, group.group, group.size)


def all_gather_sequence(x: torch.Tensor, group: GroupInfo) -> torch.Tensor:
    """Gather equal sequence chunks, retaining gradients for remote K/V use."""
    if group.size == 1:
        return x
    gathered = dist_nn.all_gather(x, group=group.group)
    return torch.cat(gathered, dim=2)


class ColumnParallelLinear(nn.Module):
    """Shard a linear layer's output features over tensor-parallel ranks."""

    def __init__(self, in_features: int, out_features: int, tp: GroupInfo, bias: bool = False):
        super().__init__()
        if out_features % tp.size:
            raise ValueError("Column-parallel output must divide the TP size")
        self.tp = tp
        self.out_features = out_features // tp.size
        self.weight = nn.Parameter(torch.empty(self.out_features, in_features))
        self.weight._tp_sharded = True
        self.bias = nn.Parameter(torch.zeros(self.out_features)) if bias else None
        self._tp_sharded = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _CopyToTensorParallel.apply(x, self.tp.group, self.tp.size)
        return linear(x, self.weight, self.bias, getattr(self, "fp8_backend", None))


class RowParallelLinear(nn.Module):
    """Shard input features and sum partial outputs over TP ranks."""

    def __init__(self, in_features: int, out_features: int, tp: GroupInfo, bias: bool = False):
        super().__init__()
        if in_features % tp.size:
            raise ValueError("Row-parallel input must divide the TP size")
        self.tp = tp
        self.weight = nn.Parameter(torch.empty(out_features, in_features // tp.size))
        self.weight._tp_sharded = True
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self._tp_sharded = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = _all_reduce_sum(linear(x, self.weight, None, getattr(self, "fp8_backend", None)), self.tp)
        return output if self.bias is None else output + self.bias


class ExpertExchange(torch.autograd.Function):
    """Variable-size all-to-all with a reverse all-to-all in backward."""

    @staticmethod
    def forward(ctx, x, send_counts, recv_counts, process_group):
        ctx.send_counts = tuple(send_counts)
        ctx.recv_counts = tuple(recv_counts)
        ctx.process_group = process_group
        output_shape = (sum(recv_counts),) + tuple(x.shape[1:])
        output = x.new_empty(output_shape)
        dist.all_to_all_single(
            output,
            x.contiguous(),
            output_split_sizes=list(recv_counts),
            input_split_sizes=list(send_counts),
            group=process_group,
        )
        return output

    @staticmethod
    def backward(ctx, grad_output):
        grad_input_shape = (sum(ctx.send_counts),) + tuple(grad_output.shape[1:])
        grad_input = grad_output.new_empty(grad_input_shape)
        dist.all_to_all_single(
            grad_input,
            grad_output.contiguous(),
            output_split_sizes=list(ctx.send_counts),
            input_split_sizes=list(ctx.recv_counts),
            group=ctx.process_group,
        )
        return grad_input, None, None, None


def exchange_counts(send_counts: list[int], group: GroupInfo) -> list[int]:
    if group.size == 1:
        return send_counts
    device = torch.device("cuda", torch.cuda.current_device()) if dist.get_backend(group.group) == "nccl" else torch.device("cpu")
    send = torch.tensor(send_counts, dtype=torch.int64, device=device)
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group.group)
    return [int(value) for value in recv.cpu().tolist()]


def exchange_metadata(
    values: torch.Tensor, send_counts: list[int], recv_counts: list[int], group: GroupInfo
) -> torch.Tensor:
    if group.size == 1:
        return values
    output = values.new_empty((sum(recv_counts),) + values.shape[1:])
    dist.all_to_all_single(
        output,
        values.contiguous(),
        output_split_sizes=recv_counts,
        input_split_sizes=send_counts,
        group=group.group,
    )
    return output
