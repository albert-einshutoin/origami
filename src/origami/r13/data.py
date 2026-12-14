"""R13 data: WikiText-2 raw v1 at the pinned dataset commit, three disjoint splits.

- train: training sequences for both trained arms, and the Gram that selects neurons and fits the LS map;
- validation: the hold-out Gram that picks the LS ridge (no scoring, no training);
- test: scoring only, every full window of ``CONTEXT`` tokens (``origami.public.wikitext`` convention).

Each split is read from one parquet file fetched by (pinned revision, path) and refused unless its bytes hash to
the sha256 below. The test pin is the one in ``origami.public.pins``; the train and validation pins live here so
the manifest that existing WikiText-2 results record does not change. Their sha256 values are the Git LFS oids at
the pinned commit, checked against the downloaded bytes on 2026-12-14.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from origami.public import datafiles, pins, wikitext
from origami.public.pins import PinnedFile
from origami.r13 import config

DATASET = wikitext.DATASET
CONFIG = wikitext.CONFIG
JOINER = wikitext.JOINER
SPLITS: dict[str, PinnedFile] = {
    "train": PinnedFile("wikitext-2-raw-v1/train-00000-of-00001.parquet",
                        "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"),
    "validation": PinnedFile("wikitext-2-raw-v1/validation-00000-of-00001.parquet",
                             "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"),
    "test": pins.files(DATASET, CONFIG)["test"],
}


def fetch(split: str) -> Path:
    """Local path of the split's parquet file, after its sha256 matched the pin."""
    return datafiles.fetch(DATASET, SPLITS[split])


def read_text(path: Path) -> str:
    import pyarrow.parquet as pq

    return JOINER.join(pq.read_table(path, columns=["text"]).column("text").to_pylist())


def ids_sha256(ids: list[int]) -> str:
    return hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()


def manifest() -> dict:
    return {"dataset": DATASET, "config": CONFIG, "revision": pins.revision(DATASET), "joiner": JOINER,
            "files": {s: {"path": f.path, "sha256": f.sha256} for s, f in SPLITS.items()}}


def n_chunks(n_tokens: int, size: int = config.SEQ_LEN) -> int:
    """Training sequences: consecutive non-overlapping ``size``-token chunks of the train ids; the tail is dropped."""
    n = n_tokens // size
    if n < config.BATCH:
        raise ValueError(f"{n_tokens} tokens give {n} chunks of {size}, fewer than one batch of {config.BATCH}")
    return n


def epoch_order(n: int, epoch: int, seed: int = config.SEED) -> np.ndarray:
    """Chunk order of one pass; a pure function of (seed, epoch), so a resumed run sees the same sequence."""
    return np.random.default_rng([seed, epoch]).permutation(n)


def step_chunks(step: int, n: int, seed: int = config.SEED, batch: int = config.BATCH) -> list[int]:
    """Chunk indices of optimizer step ``step``: global sequences [step * batch, (step + 1) * batch)."""
    out = []
    for g in range(step * batch, (step + 1) * batch):
        epoch, pos = divmod(g, n)
        out.append(int(epoch_order(n, epoch, seed)[pos]))
    return out


def batch_ids(ids: list[int], chunks: list[int], size: int = config.SEQ_LEN) -> np.ndarray:
    return np.stack([np.asarray(ids[c * size:(c + 1) * size], dtype=np.int64) for c in chunks])


def scoring_windows(n_tokens: int) -> list[wikitext.Window]:
    """Every full test window (``max_windows`` = 0); each scores ``CONTEXT - 1`` tokens."""
    return wikitext.windows(n_tokens, config.CONTEXT, config.STRIDE)
