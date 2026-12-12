"""Model loading with an explicit (device, dtype) pair and timing."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from origami.paths import MODEL_FILE_PATTERNS, MODEL_ID, MODEL_REVISION

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
DEVICES = ("cpu", "mps")
ATTN_IMPLEMENTATION = "sdpa"


def model_dir(offline: bool = True) -> Path:
    """Local snapshot of the pinned revision (downloads only when offline=False)."""
    return Path(
        snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=MODEL_FILE_PATTERNS, local_files_only=offline)
    )


def disk_size(path: Path) -> dict[str, int]:
    files = [p for p in path.iterdir() if p.is_file()]
    sizes = {p.name: p.resolve().stat().st_size for p in files}
    return {
        "total_bytes": sum(sizes.values()),
        "weights_bytes": sum(v for k, v in sizes.items() if k.endswith(".safetensors")),
    }


def sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


@dataclass
class Loaded:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    load_seconds: float
    device: str
    dtype: str


def load(device: str, dtype: str) -> Loaded:
    if device not in DEVICES or dtype not in DTYPES:
        raise ValueError(f"unsupported device/dtype: {device}/{dtype}")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False")
    path = model_dir()
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=DTYPES[dtype], attn_implementation=ATTN_IMPLEMENTATION
    ).to(device)
    model.eval()
    sync(device)
    return Loaded(model, tokenizer, time.perf_counter() - start, device, dtype)


def seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def greedy_kwargs(tokenizer: PreTrainedTokenizerBase) -> dict[str, object]:
    """Greedy decoding; clears the sampling defaults from Qwen3's generation_config."""
    return {
        "do_sample": False,
        "temperature": None,
        "top_p": None,
        "top_k": None,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
    }
