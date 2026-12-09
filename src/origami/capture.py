"""FFN activation capture on the calibration set.

Captured tensor: the INPUT of ``mlp.down_proj`` in each selected decoder layer,
i.e. ``act_fn(gate_proj(x)) * up_proj(x)`` (SiLU-gated product), shape
[tokens, intermediate_size=3072], where x is the post-attention RMSNorm output.
This is the vector the down projection maps back to the residual stream, which
is the natural snapshot matrix for POD/SVD/DEIM-style FFN reduction.

Each calibration item is rendered with the same chat template / prompt builders
as the eval set (thinking off) plus its self-written reference answer, and run
through ONE teacher-forced forward pass (no generation). Tokens are stored in
item order; per-token metadata says which item/category/position they came from
and whether they belong to the assistant answer.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from origami import envinfo
from origami.evals import prompts
from origami.evals.runner import render
from origami.modeling import load, seed_all
from origami.paths import EVALS_DIR, rel

TENSOR_NAME = "mlp.down_proj input = act_fn(gate_proj(x)) * up_proj(x)"
STORE_DTYPE = torch.float16
FP16_MAX = torch.finfo(torch.float16).max


def data_hashes() -> dict[str, str]:
    files = [EVALS_DIR / "calibration" / f"{c}.jsonl" for c in prompts.CATEGORIES] + [EVALS_DIR / "tools.json"]
    return {rel(f): envinfo.sha256_file(f) for f in files}


def _calibration_tokens(tokenizer) -> list[dict]:
    """Rendered token ids + assistant mask per calibration item, in fixed order."""
    out = []
    for cat_index, category in enumerate(prompts.CATEGORIES):
        for item in prompts.load_split("calibration", category):
            messages, tools = prompts.build_messages(category, item)
            prompt = render(tokenizer, messages, tools, add_generation_prompt=True)["input_ids"][0]
            full = render(tokenizer, messages + [prompts.reference_message(category, item)], tools, False)["input_ids"][0]
            if not torch.equal(full[: len(prompt)], prompt):
                raise RuntimeError(f"prompt is not a prefix of the full rendering for {item['id']}")
            out.append({"id": item["id"], "category": cat_index, "ids": full, "prompt_len": len(prompt)})
    return out


class _Writer:
    """Buffers per-layer activations and flushes fixed-size safetensors chunks."""

    def __init__(self, out_dir: Path, layers: list[int], chunk_bytes: int) -> None:
        self.out_dir, self.layers, self.chunk_bytes = out_dir, layers, chunk_bytes
        self.buf: dict[str, list[torch.Tensor]] = {}
        self.buf_bytes = 0
        self.chunks: list[dict] = []

    def add(self, tensors: dict[str, torch.Tensor], nbytes: int) -> None:
        for key, value in tensors.items():
            self.buf.setdefault(key, []).append(value)
        self.buf_bytes += nbytes
        if self.buf_bytes >= self.chunk_bytes:
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        name = f"chunk_{len(self.chunks):04d}.safetensors"
        merged = {k: torch.cat(v).contiguous() for k, v in self.buf.items()}
        save_file(merged, str(self.out_dir / name))
        self.chunks.append({"file": name, "tokens": int(merged["token_ids"].shape[0]),
                            "sha256": envinfo.sha256_file(self.out_dir / name)})
        self.buf, self.buf_bytes = {}, 0


def capture(layers: list[int], device: str, dtype: str, max_bytes: int, chunk_bytes: int,
            out_dir: Path, seed: int, item_limit: int | None = None) -> dict:
    seed_all(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("chunk_*.safetensors"):
        stale.unlink()
    loaded = load(device, dtype)
    blocks = loaded.model.model.layers
    hidden = loaded.model.config.intermediate_size
    bytes_per_token = len(layers) * hidden * STORE_DTYPE.itemsize
    current: dict[int, torch.Tensor] = {}

    def hook(index: int):
        def fn(_module, args):
            current[index] = args[0][0].detach().float().cpu()
        return fn

    handles = [blocks[i].mlp.down_proj.register_forward_pre_hook(hook(i)) for i in layers]
    stats = {i: {"max_abs": 0.0, "over_fp16": 0, "nonfinite": 0} for i in layers}
    writer = _Writer(out_dir, layers, chunk_bytes)
    items = _calibration_tokens(loaded.tokenizer)[:item_limit]
    total_tokens, used_items, truncated, start = 0, [], False, time.perf_counter()
    try:
        for item_index, item in enumerate(items):
            n = len(item["ids"])
            if (total_tokens + n) * bytes_per_token > max_bytes:
                truncated = True
                break
            with torch.inference_mode():
                loaded.model(input_ids=item["ids"][None].to(device))
            tensors = {}
            for i in layers:
                act = current.pop(i)
                stats[i]["max_abs"] = max(stats[i]["max_abs"], float(act.abs().max()))
                stats[i]["over_fp16"] += int((act.abs() > FP16_MAX).sum())
                stats[i]["nonfinite"] += int((~torch.isfinite(act)).sum())
                tensors[f"layer_{i:02d}"] = act.to(STORE_DTYPE)
            positions = torch.arange(n, dtype=torch.int32)
            tensors.update({
                "token_ids": item["ids"].to(torch.int32),
                "item_index": torch.full((n,), item_index, dtype=torch.int32),
                "category": torch.full((n,), item["category"], dtype=torch.int8),
                "position": positions,
                "is_assistant": (positions >= item["prompt_len"]).to(torch.int8),
            })
            writer.add(tensors, n * bytes_per_token)
            total_tokens += n
            used_items.append({"id": item["id"], "tokens": n, "prompt_tokens": item["prompt_len"]})
    finally:
        for handle in handles:
            handle.remove()
    writer.flush()
    env = envinfo.collect()
    manifest = {
        "tensor": TENSOR_NAME,
        "layers": layers,
        "layer_indexing": "0-based index into model.model.layers (28 layers total)",
        "intermediate_size": hidden,
        "compute_device": device,
        "compute_dtype": dtype,
        "store_dtype": "float16",
        "seed": seed,
        "model_id": env["model_id"],
        "model_revision": env["model_revision"],
        "thinking_mode": prompts.ENABLE_THINKING,
        "data_files_sha256": data_hashes(),
        "categories": list(prompts.CATEGORIES),
        "items": used_items,
        "n_items": len(used_items),
        "n_tokens": total_tokens,
        "n_assistant_tokens": sum(i["tokens"] - i["prompt_tokens"] for i in used_items),
        "bytes_activations": total_tokens * bytes_per_token,
        "max_bytes": max_bytes,
        "truncated_by_cap": truncated,
        "chunks": writer.chunks,
        "layer_stats": {f"layer_{i:02d}": s for i, s in stats.items()},
        "seconds": time.perf_counter() - start,
        "packages": env["packages"],
        "python": env["python"],
        "git": env["git"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def parse_layers(spec: str) -> list[int]:
    """'12:16' -> [12, 13, 14, 15] (half-open) or '3,7' -> [3, 7]."""
    if ":" in spec:
        lo, hi = (int(x) for x in spec.split(":"))
        return list(range(lo, hi))
    return [int(x) for x in spec.split(",")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layers", default="12:16", help="half-open range 'a:b' or list 'i,j'")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="fp32")
    parser.add_argument("--max-bytes", type=int, default=2 * 1024**3)
    parser.add_argument("--chunk-bytes", type=int, default=256 * 1024**2)
    parser.add_argument("--item-limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = capture(parse_layers(args.layers), args.device, args.dtype, args.max_bytes, args.chunk_bytes,
                       args.out, args.seed, args.item_limit)
    print(json.dumps({k: manifest[k] for k in ("n_items", "n_tokens", "bytes_activations", "truncated_by_cap")}))


if __name__ == "__main__":
    main()
