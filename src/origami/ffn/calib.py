"""Gram matrices G = H^T H of the FFN intermediate activation on the calibration set.

Same tensor and same calibration rendering as ``origami.capture`` (the input of
``mlp.down_proj``; every token of each item's prompt plus its reference answer), but only the
n x n second-moment matrix is kept, accumulated in float64. Every layer's Gram is taken from
the ORIGINAL model in one pass, so reducing several layers uses statistics that ignore the
upstream reductions (one variable at a time; sequential re-calibration is a separate
experiment).

Two Grams per layer: ``all`` (every calibration item) and ``val`` (every fifth item, by item
order). Reductions use ``all``. Diagnostics fit on ``all - val`` and measure on ``val``, to
show whether least-squares recovery overfits the ~10k calibration tokens.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from origami import envinfo
from origami.capture import _calibration_tokens, data_hashes
from origami.modeling import load, seed_all

VAL_EVERY = 5
FILE = "gram.safetensors"


def _key(layer: int, part: str) -> str:
    return f"layer_{layer:02d}.{part}"


def collect(layers: list[int], device: str, dtype: str, seed: int, out_dir: Path) -> dict:
    seed_all(seed)
    loaded = load(device, dtype)
    blocks = loaded.model.model.layers
    n = loaded.model.config.intermediate_size
    grams = {_key(i, p): torch.zeros(n, n, dtype=torch.float64) for i in layers for p in ("all", "val")}
    current: dict[int, torch.Tensor] = {}

    def hook(index: int):
        def fn(_module, args):
            current[index] = args[0][0].detach().to("cpu", torch.float64)
        return fn

    handles = [blocks[i].mlp.down_proj.register_forward_pre_hook(hook(i)) for i in layers]
    items = _calibration_tokens(loaded.tokenizer)
    counts = {"all": 0, "val": 0}
    start = time.perf_counter()
    try:
        for item_index, item in enumerate(items):
            with torch.inference_mode():
                loaded.model(input_ids=item["ids"][None].to(device))
            is_val = item_index % VAL_EVERY == 0
            for i in layers:
                h = current.pop(i)
                g = h.T @ h
                grams[_key(i, "all")] += g
                if is_val:
                    grams[_key(i, "val")] += g
            counts["all"] += len(item["ids"])
            counts["val"] += len(item["ids"]) if is_val else 0
    finally:
        for handle in handles:
            handle.remove()
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(grams, str(out_dir / FILE))
    env = envinfo.collect()
    manifest = {
        "tensor": "G = H^T H, H = mlp.down_proj input (tokens x intermediate), float64",
        "layers": layers, "intermediate_size": n, "compute_device": device, "compute_dtype": dtype,
        "seed": seed, "n_items": len(items), "n_tokens": counts["all"], "n_val_tokens": counts["val"],
        "val_rule": f"item_index % {VAL_EVERY} == 0", "data_files_sha256": data_hashes(),
        "model_revision": env["model_revision"], "file": FILE, "sha256": envinfo.sha256_file(out_dir / FILE),
        "seconds": time.perf_counter() - start, "git": env["git"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_grams(out_dir: Path, layers: list[int]) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict]:
    """(all, val) Grams per layer, after checking the file hash and layer set against the manifest."""
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    if envinfo.sha256_file(out_dir / FILE) != manifest["sha256"]:
        raise RuntimeError(f"{out_dir / FILE} does not match its manifest sha256")
    missing = set(layers) - set(manifest["layers"])
    if missing:
        raise RuntimeError(f"Gram file has no layers {sorted(missing)}")
    tensors = load_file(str(out_dir / FILE))
    return ({i: tensors[_key(i, "all")] for i in layers}, {i: tensors[_key(i, "val")] for i in layers}, manifest)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layers", required=True, help="comma list of 0-based layers")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="fp32")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    m = collect([int(x) for x in args.layers.split(",")], args.device, args.dtype, args.seed, args.out)
    print(f"Gram: {m['n_items']} items, {m['n_tokens']} tokens, {m['seconds']:.0f} s")


if __name__ == "__main__":
    main()
