"""Model variants for Phase 1 rows, applied in place to a freshly loaded original model.

Spec strings (one per results row):
    orig                                    E00, the unmodified model
    ffn:<selection>:<recovery>:<keep>       E02-E05: every layer in ``layers`` keeps
                                            round(keep * 3072) intermediate neurons
    ffn:none:none:0                         the FFN of ``layers`` removed (output 0)
    gguf:<path>                             E01: weights dequantized from a GGUF file
    maps:<path>                             precomputed reductions (Q5 arm C): per layer, the kept neurons
                                            ``layer_NN.index`` and the d x k output map ``layer_NN.down``
                                            from a safetensors file; gate/up are sliced to the index
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from origami.ffn import reduce


@dataclass(frozen=True)
class Variant:
    kind: str  # orig | ffn | gguf | maps
    selection: str = "none"
    recovery: str = "none"
    keep: float = 1.0
    path: str = ""

    @classmethod
    def parse(cls, spec: str) -> Variant:
        parts = spec.split(":")
        if parts == ["orig"]:
            return cls("orig")
        if parts[0] in ("gguf", "maps") and len(parts) == 2:
            return cls(parts[0], path=parts[1])
        if parts[0] == "ffn" and len(parts) == 4:
            v = cls("ffn", parts[1], parts[2], float(parts[3]))
            v.validate()
            return v
        raise ValueError(f"bad variant spec {spec!r}")

    def validate(self) -> None:
        if not 0 <= self.keep < 1:
            raise ValueError(f"keep must be in [0, 1), got {self.keep}")
        if self.keep == 0:
            if (self.selection, self.recovery) != ("none", "none"):
                raise ValueError("keep 0 removes the FFN; use ffn:none:none:0")
            return
        if self.selection not in reduce.SELECTIONS or self.recovery not in reduce.RECOVERIES:
            raise ValueError(f"bad selection/recovery {self.selection}/{self.recovery}")

    @property
    def spec(self) -> str:
        if self.kind == "ffn":
            return f"ffn:{self.selection}:{self.recovery}:{self.keep:g}"
        return f"{self.kind}:{self.path}" if self.kind in ("gguf", "maps") else "orig"

    @property
    def name(self) -> str:
        """File-safe row name."""
        if self.kind in ("gguf", "maps"):
            return f"{self.kind}-{Path(self.path).stem}"
        return self.spec.replace(":", "-")

    def kept(self, n: int) -> int:
        return round(self.keep * n)


class ZeroMLP(nn.Module):
    """An FFN removed entirely: contributes nothing to the residual stream."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)


def _linear(weight: torch.Tensor, like: nn.Linear) -> nn.Linear:
    out_f, in_f = weight.shape
    lin = nn.Linear(in_f, out_f, bias=False, device=like.weight.device, dtype=like.weight.dtype)
    with torch.no_grad():
        lin.weight.copy_(weight.to(like.weight.dtype))
    return lin


def apply_ffn(model, variant: Variant, layers: list[int], grams: dict[int, torch.Tensor], ridge: float) -> dict:
    """Replace the MLP of each layer in ``layers`` by its reduced form; returns per-layer facts."""
    blocks = model.model.layers
    n = model.config.intermediate_size
    k = variant.kept(n)
    facts = {}
    for i in layers:
        mlp = blocks[i].mlp
        if k == 0:
            blocks[i].mlp = ZeroMLP()
            facts[i] = {"k": 0}
            continue
        gate, up, down = (m.weight.detach().to("cpu", torch.float64) for m in (mlp.gate_proj, mlp.up_proj, mlp.down_proj))
        red = reduce.reduce_layer(gate, up, down, grams[i], k, variant.selection, variant.recovery, ridge)
        mlp.gate_proj = _linear(red.gate, mlp.gate_proj)
        mlp.up_proj = _linear(red.up, mlp.up_proj)
        mlp.down_proj = _linear(red.down, mlp.down_proj)
        facts[i] = {"k": k, "calib_output_rel_error": reduce.output_error(down, grams[i], red.index, red.down),
                    "index_sha": _index_digest(red.index)}
    return facts


def apply_maps(model, layers: list[int], maps: dict[str, torch.Tensor]) -> dict:
    """Replace the MLP of each layer in ``layers`` by gate/up sliced to ``layer_NN.index`` and ``layer_NN.down``."""
    blocks = model.model.layers
    facts = {}
    for i in layers:
        mlp = blocks[i].mlp
        index = maps[f"layer_{i:02d}.index"].to(torch.int64)
        m = maps[f"layer_{i:02d}.down"]
        gate, up = (p.weight.detach().to("cpu", torch.float64) for p in (mlp.gate_proj, mlp.up_proj))
        if m.shape != (mlp.down_proj.weight.shape[0], len(index)):
            raise ValueError(f"layer {i}: map shape {tuple(m.shape)} does not fit k = {len(index)}")
        mlp.gate_proj = _linear(gate[index], mlp.gate_proj)
        mlp.up_proj = _linear(up[index], mlp.up_proj)
        mlp.down_proj = _linear(m.double(), mlp.down_proj)
        facts[i] = {"k": len(index), "index_sha": _index_digest(index)}
    return facts


def _index_digest(index: torch.Tensor) -> str:
    import hashlib

    return hashlib.sha256(index.to(torch.int64).numpy().tobytes()).hexdigest()[:16]


def param_counts(model, layers: list[int]) -> dict[str, int]:
    """Unique parameters (tied embeddings counted once) and FFN parameters of ``layers``."""
    seen, total = set(), 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    ffn = sum(p.numel() for i in layers for p in model.model.layers[i].mlp.parameters())
    return {"total": total, "ffn_layers": ffn}
