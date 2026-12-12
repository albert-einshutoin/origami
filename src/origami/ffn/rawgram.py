"""Gram matrices G = H^T H of the FFN intermediate activation over a raw text file (Q5 arm C, owner pick E).

Registered in ``docs/experiment-log.md`` ("Q5 pre-registration addendum"). Same tensor as ``calib`` (the input of
``mlp.down_proj``, accumulated in float64), but the data is a plain text file instead of the 45 chat-rendered
calibration items:

  1. The whole file is tokenized once with the pinned snapshot's HF tokenizer, ``add_special_tokens=False``, no
     chat template, no BOS. The caller checks these ids against ``llama-tok``'s before any forward pass.
  2. The ids are cut into consecutive non-overlapping windows of ``WINDOW`` tokens; the last one is shorter.
  3. Each window is one forward pass of the ORIGINAL model (every layer's Gram from the unreduced model), and every
     token of every window enters G once.

One Gram per layer and part (no ``val`` split: the hold-out is its own file).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from origami import envinfo
from origami.modeling import load, seed_all

WINDOW = 2048
FILE = "gram.safetensors"


def key(layer: int) -> str:
    return f"layer_{layer:02d}"


def windows(n_tokens: int, size: int = WINDOW) -> list[tuple[int, int]]:
    """[begin, end) of consecutive non-overlapping windows covering 0..n_tokens; the last one may be shorter."""
    if size <= 0:
        raise ValueError(f"window size must be positive, got {size}")
    return [(b, min(b + size, n_tokens)) for b in range(0, n_tokens, size)]


def hf_ids(tokenizer, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def first_difference(a: list[int], b: list[int]) -> int | None:
    """Index of the first position where the two id lists differ (a length difference counts); None if equal."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def accumulate(decoder, ids: list[int], layers: list[int], n: int, device: str, size: int = WINDOW) -> dict:
    """Run ``decoder`` (a model's ``.model``, no LM head) over the windows of ``ids``; float64 Gram per layer."""
    blocks = decoder.layers
    grams = {i: torch.zeros(n, n, dtype=torch.float64) for i in layers}
    current: dict[int, torch.Tensor] = {}

    def hook(index: int):
        def fn(_module, args):
            current[index] = args[0][0].detach().to("cpu", torch.float64)
        return fn

    handles = [blocks[i].mlp.down_proj.register_forward_pre_hook(hook(i)) for i in layers]
    spans = windows(len(ids), size)
    try:
        for begin, end in spans:
            with torch.inference_mode():
                decoder(input_ids=torch.tensor(ids[begin:end], dtype=torch.long)[None].to(device))
            for i in layers:
                h = current.pop(i)
                if h.shape[0] != end - begin:
                    raise RuntimeError(f"layer {i}: hooked {h.shape[0]} rows for a {end - begin}-token window")
                grams[i] += h.T @ h
    finally:
        for handle in handles:
            handle.remove()
    return {"grams": grams, "n_windows": len(spans), "n_tokens": len(ids),
            "last_window_tokens": spans[-1][1] - spans[-1][0] if spans else 0}


def collect(ids: list[int], text_sha256: str, layers: list[int], device: str, dtype: str, seed: int,
            out_dir: Path) -> dict:
    seed_all(seed)
    loaded = load(device, dtype)
    start = time.perf_counter()
    acc = accumulate(loaded.model.model, ids, layers, loaded.model.config.intermediate_size, device)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({key(i): g for i, g in acc["grams"].items()}, str(out_dir / FILE))
    env = envinfo.collect()
    manifest = {
        "tensor": "G = H^T H, H = mlp.down_proj input (tokens x intermediate), float64, original model",
        "layers": layers, "intermediate_size": loaded.model.config.intermediate_size, "compute_device": device,
        "compute_dtype": dtype, "seed": seed, "window": WINDOW, "n_windows": acc["n_windows"],
        "n_tokens": acc["n_tokens"], "last_window_tokens": acc["last_window_tokens"], "text_sha256": text_sha256,
        "ids_sha256": ids_sha256(ids), "model_revision": env["model_revision"], "file": FILE,
        "sha256": envinfo.sha256_file(out_dir / FILE), "seconds": time.perf_counter() - start, "git": env["git"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def ids_sha256(ids: list[int]) -> str:
    import hashlib

    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def load_grams(out_dir: Path, layers: list[int]) -> tuple[dict[int, torch.Tensor], dict]:
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    if envinfo.sha256_file(out_dir / FILE) != manifest["sha256"]:
        raise RuntimeError(f"{out_dir / FILE} does not match its manifest sha256")
    missing = set(layers) - set(manifest["layers"])
    if missing:
        raise RuntimeError(f"Gram file has no layers {sorted(missing)}")
    tensors = load_file(str(out_dir / FILE))
    return {i: tensors[key(i)] for i in layers}, manifest
