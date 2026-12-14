"""Arm "lora": LoRA (Hu et al. 2021) on the reduced FFN projections, merged into the weights before scoring."""

from __future__ import annotations

import math

import torch
from torch import nn

from origami.r13 import config


class LoRALinear(nn.Module):
    """``base(x) + scale * x A^T B^T`` with ``base`` frozen; B starts at zero, so the start equals ``base``."""

    def __init__(self, base: nn.Linear, rank: int = config.LORA_RANK, alpha: float = config.LORA_ALPHA,
                 generator: torch.Generator | None = None) -> None:
        super().__init__()
        self.base = base
        base.weight.requires_grad_(False)
        out_f, in_f = base.weight.shape
        a = torch.empty(rank, in_f, dtype=torch.float32)
        bound = 1.0 / math.sqrt(in_f)  # kaiming_uniform_(a=sqrt(5)), as nn.Linear and peft initialise A
        a.uniform_(-bound, bound, generator=generator)
        self.lora_a = nn.Parameter(a.to(base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros(out_f, rank, device=base.weight.device))
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * ((x @ self.lora_a.T.to(x.dtype)) @ self.lora_b.T.to(x.dtype))

    def merged(self) -> nn.Linear:
        w = self.base.weight
        lin = nn.Linear(w.shape[1], w.shape[0], bias=False, device=w.device, dtype=w.dtype)
        with torch.no_grad():
            delta = self.scale * (self.lora_b.double() @ self.lora_a.double())
            lin.weight.copy_((w.double() + delta).to(w.dtype))
        return lin


def attach(model, layers: tuple[int, ...] = config.LAYERS, targets: tuple[str, ...] = config.LORA_TARGETS,
           seed: int = config.SEED) -> dict[str, LoRALinear]:
    """Wrap each target projection of each layer; A is drawn from one CPU generator in a fixed order."""
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for i in layers:
        mlp = model.model.layers[i].mlp
        for name in targets:
            wrapped = LoRALinear(getattr(mlp, name), generator=gen)
            setattr(mlp, name, wrapped)
            out[f"layer_{i:02d}.{name}"] = wrapped
    return out


def merge(model, layers: tuple[int, ...] = config.LAYERS, targets: tuple[str, ...] = config.LORA_TARGETS) -> None:
    for i in layers:
        mlp = model.model.layers[i].mlp
        for name in targets:
            setattr(mlp, name, getattr(mlp, name).merged())
