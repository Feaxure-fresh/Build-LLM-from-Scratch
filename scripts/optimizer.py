"""OLMo-style optimizer safeguards and cosine schedule."""

from __future__ import annotations

from collections import deque
import math

import torch

from config import OptimizerConfig


def build_optimizer(model: torch.nn.Module, config: OptimizerConfig):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (no_decay if "token_embedding" in name else decay).append(parameter)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": config.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=config.learning_rate, betas=config.betas, eps=config.eps,
    )


class LearningRateSchedule:
    def __init__(self, optimizer, config: OptimizerConfig, total_steps: int):
        self.optimizer, self.config = optimizer, config
        self.total_steps = total_steps

    def value(self, step: int) -> float:
        if step <= self.config.warmup_steps:
            return self.config.learning_rate * step / max(1, self.config.warmup_steps)
        progress = min(1.0, (step - self.config.warmup_steps) /
                       max(1, self.total_steps - self.config.warmup_steps))
        if self.config.schedule == "constant":
            decay = 1.0
        elif self.config.schedule == "linear":
            decay = 1.0 - progress
        else:
            decay = (1 + math.cos(math.pi * progress)) / 2
        multiplier = self.config.final_lr_ratio + (1 - self.config.final_lr_ratio) * decay
        return self.config.learning_rate * multiplier

    def step(self, step: int) -> float:
        learning_rate = self.value(step)
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate
        return learning_rate


class SkipStepGuard:
    """Reject unusually large loss/gradient observations after a warm-up history."""

    def __init__(self, window: int = 128, sigma: float = 6.0):
        self.window, self.sigma = window, sigma
        self.losses, self.grad_norms = deque(maxlen=window), deque(maxlen=window)

    @staticmethod
    def _outlier(value: float, history, sigma: float) -> bool:
        if len(history) < max(2, history.maxlen // 2):
            return False
        values = torch.tensor(list(history), dtype=torch.float64)
        std = float(values.std(unbiased=False))
        return value > float(values.mean()) + sigma * max(std, 1e-12)

    def should_skip(self, loss: float, grad_norm: float) -> bool:
        skip = (not math.isfinite(loss) or not math.isfinite(grad_norm) or
                self._outlier(loss, self.losses, self.sigma) or
                self._outlier(grad_norm, self.grad_norms, self.sigma))
        if math.isfinite(loss):
            self.losses.append(loss)
        if math.isfinite(grad_norm):
            self.grad_norms.append(grad_norm)
        return skip

    def state_dict(self):
        return {"losses": list(self.losses), "grad_norms": list(self.grad_norms)}

    def load_state_dict(self, state):
        self.losses.extend(state.get("losses", []))
        self.grad_norms.extend(state.get("grad_norms", []))


# Preserve the original tutorial import.
CosineWithWarmup = LearningRateSchedule
