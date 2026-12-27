#!/usr/bin/env python3
"""Small from-scratch optimizers used by the low-RAM trainers.

``AdafactorLite`` implements the same update as PyTorch 2.14's Adafactor
(relative step ``rho_t = min(lr, 1/sqrt(t))``, parameter-RMS scaling, factored
row/column second moments, update clipping).  It is written as a
per-parameter object so the trainer can step it from a
``post_accumulate_grad_hook``.  That is the trick that keeps a 1B fp32 model
trainable in 7.5 GB of RAM: gradients are consumed and freed one parameter at
a time instead of being stored for the whole model.

Checkpoint format: one state dictionary per parameter, matching the existing
1B trainers.
"""

from __future__ import annotations

import math

import torch


class AdafactorLite:
    """Factored second-moment optimizer for one parameter tensor."""

    def __init__(
        self,
        param: torch.Tensor,
        lr: float = 1e-2,
        eps: tuple[float, float] = (1e-30, 1e-3),
        d: float = 1.0,
        beta2_decay: float = -0.8,
        weight_decay: float = 0.0,
    ):
        self.param = param
        self.lr = lr
        self.eps1 = eps[0] if eps[0] is not None else 1e-30
        self.eps2 = eps[1]
        self.d = d
        self.beta2_decay = beta2_decay
        self.weight_decay = weight_decay
        self.state: dict[str, torch.Tensor | int] = {"step": 0}

    @torch.no_grad()
    def step(self) -> None:
        param = self.param
        grad = param.grad
        if grad is None:
            return
        if grad.is_sparse:
            raise RuntimeError("AdafactorLite does not support sparse gradients.")

        state = self.state
        state["step"] = int(state["step"]) + 1
        step = int(state["step"])
        beta2t = 1.0 - step ** self.beta2_decay
        rho = min(self.lr, 1.0 / math.sqrt(step))
        rms = param.norm(2).item() / math.sqrt(max(1, param.numel()))
        alpha = max(self.eps2, rms) * rho
        if self.weight_decay:
            param.mul_(1.0 - self.lr * self.weight_decay)

        grad_sq = grad.float().pow(2)
        if grad.dim() >= 2:
            row = state.get("row")
            col = state.get("col")
            if not isinstance(row, torch.Tensor):
                row = torch.zeros(grad.shape[0], device=grad.device, dtype=torch.float32)
                col = torch.zeros(grad.shape[1], device=grad.device, dtype=torch.float32)
                state["row"], state["col"] = row, col
            row.mul_(beta2t).add_(grad_sq.mean(dim=1), alpha=1.0 - beta2t)
            col.mul_(beta2t).add_(grad_sq.mean(dim=0), alpha=1.0 - beta2t)
            denominator = max(float(row.mean().item()), self.eps1)
            variance = (row[:, None] * col[None, :]) / denominator
        else:
            variance = state.get("exp_avg_sq")
            if not isinstance(variance, torch.Tensor):
                variance = torch.zeros_like(grad_sq)
                state["exp_avg_sq"] = variance
            variance.mul_(beta2t).add_(grad_sq, alpha=1.0 - beta2t)

        update = grad.float() / variance.sqrt().clamp_min_(self.eps1)
        update_rms = update.norm(2).item() / math.sqrt(max(1, update.numel()))
        update = update / max(1.0, update_rms / self.d)
        param.add_(update, alpha=-alpha)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.param.grad = None

    def state_dict(self) -> dict:
        return {
            "lr": self.lr,
            "eps": (self.eps1, self.eps2),
            "d": self.d,
            "beta2_decay": self.beta2_decay,
            "weight_decay": self.weight_decay,
            "state": dict(self.state),
        }

    def load_state_dict(self, state: dict) -> None:
        self.lr = float(state.get("lr", self.lr))
        eps = state.get("eps", (self.eps1, self.eps2))
        self.eps1 = float(eps[0]) if eps[0] is not None else 1e-30
        self.eps2 = float(eps[1])
        self.d = float(state.get("d", self.d))
        self.beta2_decay = float(state.get("beta2_decay", self.beta2_decay))
        self.weight_decay = float(state.get("weight_decay", self.weight_decay))
        self.state = dict(state.get("state", {"step": 0}))


def make_step_hook(optimizer: AdafactorLite):
    """Run one optimizer step immediately after a parameter's grad is complete."""

    @torch.no_grad()
    def hook(param: torch.Tensor) -> None:
        optimizer.step()
        param.grad = None

    return hook


def build_adafactor_lite(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float = 0.0,
) -> list[AdafactorLite]:
    optimizers: list[AdafactorLite] = []
    for param in model.parameters():
        optimizer = AdafactorLite(param, lr=lr, weight_decay=weight_decay)
        param.register_post_accumulate_grad_hook(make_step_hook(optimizer))
        optimizers.append(optimizer)
    return optimizers


def set_lr(optimizers: list[AdafactorLite], lr: float) -> None:
    for optimizer in optimizers:
        optimizer.lr = lr
