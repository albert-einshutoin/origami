"""JMMLU (nlp-waseda/JMMLU) as an lm-evaluation-harness task.

The HF repo ships a loading script plus ``JMMLU.zip``; datasets >= 4 no longer runs
scripts, so the pinned zip is read directly (56 subject CSVs, test split only, 7,536
questions). The prompt is lm-eval's own Japanese MMLU template (``global_mmlu`` ja):
question, the four options as "A. ..", then "Answer:"; the choices scored are the
letters A-D. Zero-shot: JMMLU has no dev split to draw shots from.

License: CC BY-NC-ND 4.0. The data stays in the local HF cache and is not committed.
"""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

from origami.public import datafiles
from origami.public.pins import files, revision

REPO = "nlp-waseda/JMMLU"
PREFIX = "JMMLU/test/"
HEADER = ["question", "A", "B", "C", "D", "answer"]
LETTERS = "ABCD"
TASK = "jmmlu"


def parse_csv(text: str, subject: str) -> list[dict]:
    """Rows of one subject CSV -> docs; raises on any malformed row."""
    rows = list(csv.reader(io.StringIO(text.lstrip("﻿"))))
    if not rows or rows[0] != HEADER:
        raise ValueError(f"{subject}: unexpected header {rows[:1]}")
    docs = []
    for i, row in enumerate(rows[1:], start=2):
        if len(row) != len(HEADER) or row[5] not in LETTERS or not row[5] or any(not c.strip() for c in row[:5]):
            raise ValueError(f"{subject} line {i}: malformed row {row}")
        docs.append({"subject": subject, "question": row[0], "choices": row[1:5], "answer": LETTERS.index(row[5])})
    return docs


def read_archive(path: Path) -> list[dict]:
    with zipfile.ZipFile(path) as z:
        names = sorted(n for n in z.namelist() if n.startswith(PREFIX) and n.endswith(".csv"))
        docs = [d for n in names for d in parse_csv(z.read(n).decode("utf-8"), n[len(PREFIX):-4])]
    if not docs:
        raise ValueError(f"no CSVs under {PREFIX} in {path}")
    return docs


def archive_path() -> Path:
    """The pinned zip, fetched at the pinned commit and checked against its sha256."""
    return datafiles.fetch(REPO, files(REPO, None)["test"])


def load(revision: str | None = None, **_metadata):
    """lm-eval ``custom_dataset`` hook."""
    from datasets import Dataset, DatasetDict

    datafiles.check_revision(REPO, revision)
    return DatasetDict({"test": Dataset.from_list(read_archive(archive_path()))})


def task_config() -> dict:
    return {
        "task": TASK,
        "custom_dataset": load,
        "dataset_path": REPO,
        "dataset_kwargs": {"revision": revision(REPO)},
        "test_split": "test",
        "output_type": "multiple_choice",
        "doc_to_text": "{{question.strip()}}\nA. {{choices[0]}}\nB. {{choices[1]}}\nC. {{choices[2]}}\nD. {{choices[3]}}\nAnswer:",
        "doc_to_choice": list(LETTERS),
        "doc_to_target": "answer",
        "metric_list": [{"metric": "acc", "aggregation": "mean", "higher_is_better": True}],
        "metadata": {"version": 1.0},
    }


def macro_accuracy(samples: list[dict]) -> dict:
    """Per-subject mean of ``acc`` and their unweighted mean, from lm-eval samples."""
    by_subject: dict[str, list[float]] = {}
    for s in samples:
        by_subject.setdefault(s["doc"]["subject"], []).append(float(s["acc"]))
    per = {k: sum(v) / len(v) for k, v in sorted(by_subject.items())}
    return {"macro_acc": sum(per.values()) / len(per), "n_subjects": len(per), "per_subject": per}
