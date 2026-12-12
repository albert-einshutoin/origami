"""Offline pin regression; imports only what every version of the code has."""

import os
import subprocess
import sys

from origami.paths import PROJECT_ROOT

UNKNOWN_SHA = "0" * 40

# Swap WikiText's pinned commit for one that does not exist, then load it offline. Patches
# both the current pin table and the older flat revision dict, so the same script runs
# against any version of the code.
_LOAD_WITH_UNKNOWN_PIN = f"""
import dataclasses
from origami.public import pins, wikitext
pins.DATASET_REVISIONS[wikitext.DATASET] = {UNKNOWN_SHA!r}
if hasattr(pins, "PINS"):
    pins.PINS[wikitext.DATASET] = dataclasses.replace(pins.PINS[wikitext.DATASET], revision={UNKNOWN_SHA!r})
text = wikitext.load_text()
print("loaded", len(text))
"""


def test_offline_load_with_unknown_pinned_revision_fails():
    """Regression: datasets' offline 'latest cached version' fallback must not satisfy a pin."""
    cache = PROJECT_ROOT / ".cache" / "hf"
    env = {**os.environ, "HF_HOME": str(cache), "HF_DATASETS_CACHE": str(cache / "datasets"),
           "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
    proc = subprocess.run([sys.executable, "-c", _LOAD_WITH_UNKNOWN_PIN], env=env,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode != 0, f"loaded data for a revision that does not exist: {proc.stdout.strip()}"
    assert UNKNOWN_SHA in proc.stderr
