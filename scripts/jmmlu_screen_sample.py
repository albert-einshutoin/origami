"""Build the JMMLU screening sample (owner decision 2026-12-11; registered before any use).

Rule (mechanical, no discretion):
1. Load the pinned JMMLU zip's test CSVs exactly as the harness does
   (``origami.public.jmmlu.read_archive``): subjects in sorted file-name order, rows in file order.
   ``doc_id`` is the item's 0-based position in that list (the lm-eval ``doc_id``).
2. ``rng = random.Random(SEED)``; one generator for every draw, in this order:
   a. ``extra = rng.sample(subjects, 32)`` with ``subjects`` in sorted order: these 32 subjects get a 4th item.
   b. For each subject in sorted order: ``rng.sample(range(n_subject), k)`` with k = 4 if the subject is in
      ``extra`` else 3, giving 0-based row indices within that subject's CSV.
3. 56 × 3 + 32 = 200 items. Output: one TSV row per item, sorted by ``doc_id``:
   ``doc_id``, ``subject``, ``subject_row``. Item ids only; no question text (the data licence is CC BY-NC-ND).

Usage: ``python scripts/jmmlu_screen_sample.py [out.tsv]`` (default ``evals/jmmlu_screen/items.tsv``).
Reads the pinned zip from the local HF cache (sha256-checked by ``datafiles.fetch``); runs no model.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

from origami.public import jmmlu

SEED = 20261211
PER_SUBJECT = 3
N_EXTRA = 32
TOTAL = 200


def sample(docs: list[dict]) -> list[tuple[int, str, int]]:
    by_subject: dict[str, list[int]] = {}
    for doc_id, d in enumerate(docs):
        by_subject.setdefault(d["subject"], []).append(doc_id)
    subjects = sorted(by_subject)
    rng = random.Random(SEED)
    extra = set(rng.sample(subjects, N_EXTRA))
    items = []
    for s in subjects:
        ids = by_subject[s]
        k = PER_SUBJECT + (s in extra)
        items += [(ids[r], s, r) for r in rng.sample(range(len(ids)), k)]
    items.sort()
    if len(items) != TOTAL or len({i for i, _, _ in items}) != TOTAL:
        raise ValueError(f"expected {TOTAL} distinct items, got {len(items)}")
    return items


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("evals/jmmlu_screen/items.tsv")
    items = sample(jmmlu.read_archive(jmmlu.archive_path()))
    lines = ["doc_id\tsubject\tsubject_row"] + [f"{i}\t{s}\t{r}" for i, s, r in items]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}: {len(items)} items, seed {SEED}")


if __name__ == "__main__":
    main()
