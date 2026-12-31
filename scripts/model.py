#!/usr/bin/env python3
"""OLMo-inspired decoder components, including TP, CP, and MoE/EP paths."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from config import ModelConfig
from distributed import GroupInfo
from parallel import (ColumnParallelLinear, ExpertExchange, RowParallelLinear,
                      all_gather_sequence, exchange_counts, exchange_metadata)


def _singleton_group() -> GroupInfo:
    return GroupInfo(None, (0,), 0, 1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        source_dtype = x.dtype
        x = x.float()
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
                * self.weight.float()).to(source_dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary positions to ``[batch, heads, time, head_dim]``."""
    left, right = x.float().chunk(2, dim=-1)
    rotated = torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
    return rotated.to(x.dtype)


def yarn_frequencies(config: ModelConfig, head_dim: int):
    """OLMo's YaRN frequency ramp and m-scale (applied to both Q and K)."""
    inverse = config.rope_theta ** (-torch.arange(0, head_dim, 2).float() / head_dim)
    if config.yarn_factor == 1:
        return inverse, 1.0
    def cutoff(rotations):
        return (head_dim * math.log(config.yarn_original_context_length /
                (rotations * 2 * math.pi)) / (2 * math.log(config.rope_theta)))
    low = max(math.floor(cutoff(config.yarn_beta_fast)), 0)
    high = min(math.ceil(cutoff(config.yarn_beta_slow)), head_dim // 2 - 1)
    ramp = ((torch.arange(head_dim // 2).float() - low) / max(high - low, 1e-3)).clamp(0, 1)
    return (inverse * (1 - ramp) + inverse / config.yarn_factor * ramp,
            1 + 0.1 * math.log(config.yarn_factor))


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig, tensor_group: GroupInfo | None = None,
                 context_group: GroupInfo | None = None):
        super().__init__()
        self.tp = tensor_group or _singleton_group()
        self.cp = context_group or _singleton_group()
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads or config.num_heads
        self.local_heads = self.num_heads // self.tp.size
        self.local_kv_heads = self.num_kv_heads // self.tp.size
        self.head_dim = config.dim // config.num_heads
        self.q_proj = ColumnParallelLinear(config.dim, self.num_heads * self.head_dim, self.tp)
        self.k_proj = ColumnParallelLinear(config.dim, self.num_kv_heads * self.head_dim, self.tp)
        self.v_proj = ColumnParallelLinear(config.dim, self.num_kv_heads * self.head_dim, self.tp)
        self.out_proj = RowParallelLinear(config.dim, config.dim, self.tp)
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps) if config.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps) if config.qk_norm else nn.Identity()
        if config.qk_norm:
            self.q_norm.weight._tp_sum_grad = True
            self.k_norm.weight._tp_sum_grad = True
        positions = torch.arange(config.max_sequence_length, dtype=torch.float32)
        inverse, self.yarn_mscale = yarn_frequencies(config, self.head_dim)
        angles = torch.outer(positions, inverse)
        self.register_buffer("rope_cos", (angles.cos() * self.yarn_mscale)[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", (angles.sin() * self.yarn_mscale)[None, None, :, :], persistent=False)

    def forward(self, x: torch.Tensor, position_offset: int = 0,
                document_ids: torch.Tensor | None = None) -> torch.Tensor:
        batch, local_time, _ = x.shape
        q = self.q_proj(x).view(batch, local_time, self.local_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, local_time, self.local_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, local_time, self.local_kv_heads, self.head_dim).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        positions = slice(position_offset, position_offset + local_time)
        q = apply_rope(q, self.rope_cos[:, :, positions], self.rope_sin[:, :, positions])
        k = apply_rope(k, self.rope_cos[:, :, positions], self.rope_sin[:, :, positions])
        repeats = self.local_heads // self.local_kv_heads
        if repeats > 1:
            k, v = k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1)
        k, v = all_gather_sequence(k, self.cp), all_gather_sequence(v, self.cp)
        if self.cp.size == 1 and document_ids is None:
            attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            query_positions = torch.arange(position_offset, position_offset + local_time,
                                           device=x.device)[:, None]
            key_positions = torch.arange(k.shape[2], device=x.device)[None, :]
            mask = key_positions <= query_positions
            if document_ids is not None:
                # Metadata stays global: local queries must see remote document IDs.
                local_docs = document_ids[:, position_offset:position_offset + local_time]
                mask = (mask[None, None] &
                        (local_docs[:, None, :, None] == document_ids[:, None, None, :]))
            attention = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        local = attention.transpose(1, 2).contiguous().view(
            batch, local_time, self.local_heads * self.head_dim
        )
        return self.out_proj(local)


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig, tensor_group: GroupInfo | None = None):
        super().__init__()
        self.tp = tensor_group or _singleton_group()
        self.gate = ColumnParallelLinear(config.dim, config.mlp_hidden_size, self.tp)
        self.up = ColumnParallelLinear(config.dim, config.mlp_hidden_size, self.tp)
        self.down = RowParallelLinear(config.mlp_hidden_size, config.dim, self.tp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MixtureOfExperts(nn.Module):
    """Top-k MoE with differentiable all-to-all expert dispatch."""

    def __init__(self, config: ModelConfig, expert_group: GroupInfo | None = None):
        super().__init__()
        self.ep = expert_group or _singleton_group()
        self.num_experts, self.top_k = config.moe_num_experts, config.moe_top_k
        if not self.num_experts or self.num_experts % self.ep.size:
            raise ValueError("Number of experts must be positive and divisible by EP size")
        self.experts_per_rank = self.num_experts // self.ep.size
        self.router = nn.Linear(config.dim, self.num_experts, bias=False)
        self.experts = nn.ModuleList(
            SwiGLU(config, _singleton_group()) for _ in range(self.experts_per_rank)
        )
        for expert in self.experts:
            for parameter in expert.parameters():
                parameter._ep_sharded = True

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        original_shape = x.shape
        tokens = x.reshape(-1, x.shape[-1])
        probabilities = self.router(tokens).softmax(dim=-1)
        gates, expert_ids = probabilities.topk(self.top_k, dim=-1)
        route_tokens = tokens[:, None, :].expand(-1, self.top_k, -1).reshape(-1, x.shape[-1])
        route_experts = expert_ids.reshape(-1)
        owners = torch.div(route_experts, self.experts_per_rank, rounding_mode="floor")
        order = owners.argsort(stable=True)
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.numel(), device=order.device)
        sorted_tokens, sorted_experts = route_tokens[order], route_experts[order]
        send_counts = torch.bincount(owners, minlength=self.ep.size).tolist()
        recv_counts = exchange_counts(send_counts, self.ep)
        if self.ep.size > 1:
            received_tokens = ExpertExchange.apply(sorted_tokens, send_counts, recv_counts,
                                                   self.ep.group)
            received_experts = exchange_metadata(sorted_experts, send_counts, recv_counts,
                                                 self.ep)
        else:
            received_tokens, received_experts = sorted_tokens, sorted_experts
        local_ids = received_experts - self.ep.rank * self.experts_per_rank
        # Keep an autograd edge even when a rank receives zero routed tokens.
        processed = received_tokens * 0.0
        for local_id, expert in enumerate(self.experts):
            mask = local_ids == local_id
            if mask.any():
                processed[mask] = expert(received_tokens[mask]).to(processed.dtype)
        returned = (ExpertExchange.apply(processed, recv_counts, send_counts, self.ep.group)
                    if self.ep.size > 1 else processed)
        returned = returned[inverse].view(tokens.shape[0], self.top_k, -1)
        combined = (returned * gates.unsqueeze(-1)).sum(dim=1).view(original_shape)
        assignment = F.one_hot(expert_ids, self.num_experts).float().mean((0, 1))
        load_balance = self.num_experts * (assignment * probabilities.mean(0)).sum()
        return combined, load_balance


class DecoderBlock(nn.Module):
    def __init__(self, config: ModelConfig, layer_index: int,
                 tensor_group: GroupInfo | None = None,
                 context_group: GroupInfo | None = None,
                 expert_group: GroupInfo | None = None):
        super().__init__()
        self.reordered_norm = config.reordered_norm
        self.checkpoint_ffn = False
        self.attention_norm = RMSNorm(config.dim, config.rms_norm_eps)
        self.attention = CausalSelfAttention(config, tensor_group, context_group)
        self.ffn_norm = RMSNorm(config.dim, config.rms_norm_eps)
        use_moe = config.moe_num_experts > 0 and (layer_index + 1) % config.moe_frequency == 0
        self.ffn = MixtureOfExperts(config, expert_group) if use_moe else SwiGLU(config, tensor_group)

    def forward(self, x: torch.Tensor, position_offset: int = 0,
                document_ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        auxiliary = x.new_zeros(())
        if self.reordered_norm:
            x = x + self.attention_norm(self.attention(x, position_offset, document_ids))
            branch = (checkpoint(self.ffn, x, use_reentrant=False)
                      if self.checkpoint_ffn and self.training else self.ffn(x))
            if isinstance(branch, tuple):
                branch, auxiliary = branch
            x = x + self.ffn_norm(branch)
        else:
            x = x + self.attention(self.attention_norm(x), position_offset, document_ids)
            normed = self.ffn_norm(x)
            branch = (checkpoint(self.ffn, normed, use_reentrant=False)
                      if self.checkpoint_ffn and self.training else self.ffn(normed))
            if isinstance(branch, tuple):
                branch, auxiliary = branch
            x = x + branch
        return x, auxiliary


class TinyDecoderLM(nn.Module):
    """A compact OLMo-style decoder with optional model-parallel groups."""

    def __init__(self, config: ModelConfig, *, tensor_group: GroupInfo | None = None,
                 context_group: GroupInfo | None = None,
                 expert_group: GroupInfo | None = None,
                 activation_checkpointing: bool | str = False):
        super().__init__()
        config.validate()
        self.config = config
        self.cp = context_group or _singleton_group()
        self.activation_checkpointing = activation_checkpointing in {True, "full"}
        self.token_embedding = nn.Embedding(config.vocab_size, config.dim)
        self.blocks = nn.ModuleList(
            DecoderBlock(config, i, tensor_group, context_group, expert_group)
            for i in range(config.num_layers)
        )
        self.final_norm = RMSNorm(config.dim, config.rms_norm_eps)
        for block in self.blocks:
            block.checkpoint_ffn = activation_checkpointing == "feed_forward"
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding, ColumnParallelLinear, RowParallelLinear)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, *,
                position_offset: int = 0, return_aux: bool = False,
                document_ids: torch.Tensor | None = None):
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if position_offset + input_ids.shape[1] > self.config.max_sequence_length:
            raise ValueError("Input positions exceed max_sequence_length")
        x, auxiliary = self.token_embedding(input_ids), None
        auxiliary = x.new_zeros(())
        for block in self.blocks:
            if self.activation_checkpointing and self.training:
                x, block_aux = checkpoint(block, x, position_offset, document_ids, use_reentrant=False)
            else:
                x, block_aux = block(x, position_offset, document_ids)
            auxiliary = auxiliary + block_aux
        logits = self.lm_head(self.final_norm(x))
        if labels is not None:
            return self._loss_from_logits(logits, labels, auxiliary)
        return (logits, auxiliary) if return_aux else logits

    def _loss_from_logits(self, logits: torch.Tensor, labels: torch.Tensor,
                          auxiliary: torch.Tensor) -> dict[str, torch.Tensor]:
        flat_logits, flat_labels = logits.float().flatten(0, 1), labels.flatten()
        cross_entropy = (F.cross_entropy(flat_logits, flat_labels, ignore_index=-100)
                         if (flat_labels != -100).any() else flat_logits.sum() * 0)
        valid = flat_labels != -100
        log_z = torch.logsumexp(flat_logits[valid].float(), dim=-1)
        z_loss = (log_z.square().mean().to(cross_entropy.dtype)
                  if valid.any() else cross_entropy.new_zeros(()))
        total = (cross_entropy + self.config.z_loss_multiplier * z_loss +
                 self.config.moe_aux_loss_multiplier * auxiliary)
        return {"loss": total, "cross_entropy": cross_entropy, "z_loss": z_loss,
                "load_balance_loss": auxiliary}

    def compute_loss(self, input_ids: torch.Tensor, labels: torch.Tensor) -> dict[str, torch.Tensor]:
        position_offset = self.cp.rank * input_ids.shape[1]
        return self(input_ids, labels, position_offset=position_offset)

    def loss(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.compute_loss(input_ids, labels)["loss"]

    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
