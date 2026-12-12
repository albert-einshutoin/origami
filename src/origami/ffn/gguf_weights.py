"""Load the exact weights of a llama.cpp GGUF file into the torch Qwen3 model (E01 quality).

Each tensor is dequantized with gguf-py's reference dequantizer (``gguf.quants.dequantize``),
the same block formats llama.cpp's kernels read, and copied into the HF module it came from.
The quality metrics then run through the unchanged Phase 0 harness, on the exact values the
quantized file stores; only the matmul precision differs from llama.cpp's own kernels.

llama.cpp stores ``output.weight`` separately from ``token_embd.weight`` (Q4_K_M quantizes them
to different types), so the HF model's tied LM head is untied before loading. A file without
``output.weight`` (Q2 arm T, the single-copy GGUF) keeps the head tied to ``token_embd.weight``,
which is what llama.cpp does when that tensor is absent.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

GLOBAL = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
}
PER_BLOCK = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "attn_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}


def hf_name(gguf_name: str) -> str:
    if gguf_name in GLOBAL:
        return GLOBAL[gguf_name]
    parts = gguf_name.split(".")
    if len(parts) == 4 and parts[0] == "blk" and parts[2] in PER_BLOCK and parts[3] == "weight":
        return f"model.layers.{int(parts[1])}.{PER_BLOCK[parts[2]]}.weight"
    raise KeyError(f"no HF name for GGUF tensor {gguf_name!r}")


def read(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """{hf name: float32 array in HF layout}, {hf name: GGUF tensor type}."""
    from gguf import GGUFReader
    from gguf.quants import dequantize

    reader = GGUFReader(str(path))
    arrays, types = {}, {}
    for t in reader.tensors:
        name = hf_name(t.name)
        # GGUF shapes are listed fastest-dim first; dequantize returns the row-major array.
        arr = dequantize(t.data, t.tensor_type).reshape([int(x) for x in reversed(t.shape)])
        arrays[name] = arr.astype(np.float32, copy=False)
        types[name] = t.tensor_type.name
    return arrays, types


def load_into(model, path: Path) -> dict:
    """Overwrite every weight of ``model`` with the GGUF file's dequantized values."""
    arrays, types = read(path)
    if "lm_head.weight" in arrays and model.lm_head.weight is model.model.embed_tokens.weight:
        model.lm_head.weight = nn.Parameter(model.lm_head.weight.detach().clone())
        model.config.tie_word_embeddings = False
    params = dict(model.named_parameters(remove_duplicate=False))
    if "lm_head.weight" not in arrays and model.lm_head.weight is model.model.embed_tokens.weight:
        del params["lm_head.weight"]  # tied: written through embed_tokens
    missing = sorted(set(params) - set(arrays))
    extra = sorted(set(arrays) - set(params))
    if missing or extra:
        raise RuntimeError(f"GGUF/HF tensor mismatch: missing {missing[:5]}, extra {extra[:5]}")
    with torch.no_grad():
        for name, p in params.items():
            src = torch.from_numpy(np.array(arrays[name]))  # writable copy
            if tuple(src.shape) != tuple(p.shape):
                raise RuntimeError(f"{name}: GGUF shape {tuple(src.shape)} != HF {tuple(p.shape)}")
            p.copy_(src.to(p.dtype))
    counts: dict[str, int] = {}
    for t in types.values():
        counts[t] = counts.get(t, 0) + 1
    return {"file": str(path), "bytes": path.stat().st_size, "tensor_types": counts}
