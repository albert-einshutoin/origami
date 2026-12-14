"""Arm "l0": hard-concrete gates (Louizos, Welling and Kingma 2018) over FFN neurons, and the keep constraint.

Each layer in ``LAYERS`` gets one gate per intermediate neuron, multiplied into ``act(gate(x)) * up(x)`` before
``down_proj``. The base model is frozen; only the gate logits (log alpha) and the Lagrange multipliers train.
The constraint is the Lagrangian of CoFi (Xia et al. 2022), per layer: lambda1 (e - t) + lambda2 (e - t)^2,
with e the layer's expected kept fraction and t the target, minimised over the gates and maximised over the
multipliers. At the end each layer keeps exactly ``K`` neurons: the top ``K`` log alphas (ties to the lower
index), with each kept neuron's deterministic gate value folded into its ``down_proj`` column.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from origami.ffn import reduce
from origami.r13 import config


class HardConcrete(nn.Module):
    def __init__(self, n: int, init: float = config.LOG_ALPHA_INIT) -> None:
        super().__init__()
        self.log_alpha = nn.Parameter(torch.full((n,), float(init)))

    def sample(self, u: torch.Tensor) -> torch.Tensor:
        """Stretched, clamped concrete sample from uniform noise ``u`` in (0, 1)."""
        s = torch.sigmoid((torch.log(u) - torch.log1p(-u) + self.log_alpha) / config.BETA)
        return (s * (config.ZETA - config.GAMMA) + config.GAMMA).clamp(0.0, 1.0)

    def deterministic(self) -> torch.Tensor:
        return (torch.sigmoid(self.log_alpha) * (config.ZETA - config.GAMMA) + config.GAMMA).clamp(0.0, 1.0)

    def expected_keep(self) -> torch.Tensor:
        """Expected fraction of non-zero gates, P(z > 0) averaged over neurons."""
        shift = config.BETA * math.log(-config.GAMMA / config.ZETA)
        return torch.sigmoid(self.log_alpha - shift).mean()


class GatedMLP(nn.Module):
    """``mlp`` (a Qwen3 MLP) with one gate per intermediate neuron; ``z`` is set before every forward."""

    def __init__(self, mlp: nn.Module, gate: HardConcrete) -> None:
        super().__init__()
        self.mlp = mlp
        self.gate = gate
        self.z: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.z is None:
            raise RuntimeError("gate values not set for this forward")
        m = self.mlp
        return m.down_proj(m.act_fn(m.gate_proj(x)) * m.up_proj(x) * self.z.to(x.dtype))


def attach(model, layers: tuple[int, ...] = config.LAYERS) -> dict[int, HardConcrete]:
    blocks = model.model.layers
    gates = {}
    for i in layers:
        mlp = blocks[i].mlp
        n = mlp.down_proj.weight.shape[1]
        gates[i] = HardConcrete(n).to(mlp.down_proj.weight.device)
        blocks[i].mlp = GatedMLP(mlp, gates[i])
    return gates


def noise_seed(step: int, micro: int, seed: int = config.SEED) -> int:
    """A fresh generator seed per micro-batch: nothing to checkpoint, and a resumed run draws the same noise."""
    return (seed * 1_000_003 + step) * 64 + micro


def set_sampled(model, gates: dict[int, HardConcrete], seed: int) -> None:
    gen = torch.Generator().manual_seed(seed)  # CPU generator: the same draws on any device
    for i in sorted(gates):
        u = torch.rand(gates[i].log_alpha.shape, generator=gen, dtype=torch.float32).clamp(1e-6, 1 - 1e-6)
        model.model.layers[i].mlp.z = gates[i].sample(u.to(gates[i].log_alpha.device))


def set_deterministic(model, gates: dict[int, HardConcrete]) -> None:
    for i, g in gates.items():
        model.model.layers[i].mlp.z = g.deterministic()


def target_keep(step: int, steps: int = config.STEPS, keep: float = config.KEEP,
                ramp: float = config.RAMP_FRACTION) -> float:
    """Target kept fraction at ``step``: linear from 1.0 at step 0 to ``keep`` at ``ramp * steps``, then flat."""
    end = ramp * steps
    if step >= end:
        return keep
    return 1.0 - (1.0 - keep) * step / end


class Lagrangian(nn.Module):
    def __init__(self, layers: tuple[int, ...] = config.LAYERS) -> None:
        super().__init__()
        self.layers = tuple(layers)
        self.lambda1 = nn.Parameter(torch.zeros(len(layers)))
        self.lambda2 = nn.Parameter(torch.zeros(len(layers)))

    def forward(self, gates: dict[int, HardConcrete], target: float) -> torch.Tensor:
        gap = torch.stack([gates[i].expected_keep() for i in self.layers]) - target
        gap = gap.to(self.lambda1.device)
        return (self.lambda1 * gap + self.lambda2 * gap * gap).sum()


def detach(model, gates: dict[int, HardConcrete]) -> None:
    """Put the original MLPs back (the gates stay in ``gates``)."""
    for i in gates:
        model.model.layers[i].mlp = model.model.layers[i].mlp.mlp


def final_maps(model, gates: dict[int, HardConcrete], k: int = config.K) -> tuple[dict[str, torch.Tensor], dict]:
    """``variants.apply_maps`` input for the gated model: top-``k`` log alphas, down columns scaled by z.

    Call on the original (ungated or gated) weights; the result is float64 on CPU."""
    maps, facts = {}, {}
    for i in sorted(gates):
        layer = model.model.layers[i].mlp
        mlp = layer.mlp if isinstance(layer, GatedMLP) else layer
        log_alpha = gates[i].log_alpha.detach().to("cpu", torch.float64)
        index = reduce.top_k(log_alpha, k)
        z = gates[i].deterministic().detach().to("cpu", torch.float64)[index]
        down = mlp.down_proj.weight.detach().to("cpu", torch.float64)[:, index] * z
        maps[f"layer_{i:02d}.index"] = index
        maps[f"layer_{i:02d}.down"] = down
        facts[i] = {"k": k, "kept_nonzero": int((z > 0).sum()), "z_min": float(z.min()), "z_mean": float(z.mean()),
                    "expected_keep": float(gates[i].expected_keep().detach())}
    return maps, facts
