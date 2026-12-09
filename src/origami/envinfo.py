"""Environment fingerprint recorded with every result."""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import subprocess
from pathlib import Path

import psutil
import torch

from origami.paths import MODEL_ID, MODEL_REVISION, PROJECT_ROOT

PACKAGES = ["torch", "transformers", "tokenizers", "huggingface-hub", "safetensors", "numpy", "psutil"]


def _cmd(args: list[str]) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, check=True, cwd=PROJECT_ROOT).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_state() -> dict[str, object]:
    return {
        "commit": _cmd(["git", "rev-parse", "HEAD"]),
        "dirty": _cmd(["git", "status", "--porcelain"]) not in ("", "unknown"),
    }


def collect() -> dict[str, object]:
    return {
        "machine": _cmd(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "macos": platform.mac_ver()[0],
        "arch": platform.machine(),
        "ram_bytes": psutil.virtual_memory().total,
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "perf_cores": _cmd(["sysctl", "-n", "hw.perflevel0.physicalcpu"]),
        "efficiency_cores": _cmd(["sysctl", "-n", "hw.perflevel1.physicalcpu"]),
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in PACKAGES},
        "torch_num_threads": torch.get_num_threads(),
        "mps_available": torch.backends.mps.is_available(),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "git": git_state(),
    }
