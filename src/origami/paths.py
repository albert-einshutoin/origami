"""Project-wide constants and paths.

Importing this module sets HF_HOME to a project-local cache (gitignored) unless the
caller already set it, so the model cache can be deleted with the project.
"""

from __future__ import annotations

import os
from pathlib import Path

MODEL_ID = "Qwen/Qwen3-0.6B"
# Exact Hugging Face commit of Qwen/Qwen3-0.6B used for every Phase 0 number.
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
MODEL_FILE_PATTERNS = ["*.json", "*.safetensors", "merges.txt", "LICENSE"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALS_DIR = PROJECT_ROOT / "evals"
RESULTS_DIR = PROJECT_ROOT / "results"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
HF_HOME = PROJECT_ROOT / ".cache" / "hf"

os.environ.setdefault("HF_HOME", str(HF_HOME))


def rel(path: Path) -> str:
    """Path relative to the project root, for anything written into results."""
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return Path(path).name
