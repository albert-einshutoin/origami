"""lm-evaluation-harness tasks with pinned dataset revisions, and result parsing."""

from __future__ import annotations

from functools import partial
from typing import Any

from origami.public import datafiles, jmmlu
from origami.public.pins import revision

STOCK_TASKS = ("arc_easy", "arc_challenge", "hellaswag", "piqa", "winogrande")
# Metric(s) reported per task. acc_norm is the length-normalized variant lm-eval also
# computes; it is the usual headline for ARC-challenge and HellaSwag in model cards,
# while compression papers usually report plain acc. Both are kept where they exist.
METRICS = {
    "arc_easy": ("acc", "acc_norm"),
    "arc_challenge": ("acc", "acc_norm"),
    "hellaswag": ("acc", "acc_norm"),
    "piqa": ("acc", "acc_norm"),
    "winogrande": ("acc",),
    jmmlu.TASK: ("acc",),
}
NUM_FEWSHOT = 0


def pin(cfg: dict[str, Any]) -> dict[str, Any]:
    """Copy of a task config with the dataset commit set as ``dataset_kwargs.revision``."""
    kwargs = {**(cfg.get("dataset_kwargs") or {}), "revision": revision(cfg["dataset_path"])}
    return {**cfg, "dataset_kwargs": kwargs}


def task_specs(names: list[str], task_manager) -> list[dict[str, Any]]:
    """Full inline configs: stock YAMLs (includes and !function resolved) or JMMLU, pinned."""
    from lm_eval.tasks._yaml_loader import load_yaml

    specs = []
    for name in names:
        if name == jmmlu.TASK:
            specs.append(pin(jmmlu.task_config()))
            continue
        if name not in STOCK_TASKS:
            raise ValueError(f"unknown public task {name!r}")
        cfg = load_yaml(task_manager.task_index[name].yaml_path, resolve_func=True)
        cfg.pop("tag", None)
        # Read the pinned, hash-checked parquet files instead of datasets' hub resolution.
        cfg["custom_dataset"] = partial(datafiles.load_splits, cfg["dataset_path"], cfg.get("dataset_name"))
        specs.append(pin(cfg))
    return specs


def summarize(out: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per-task scores, n-shot, sample counts and the dataset revision lm-eval actually used.

    Raises if a pinned revision did not reach the task config, if n-shot is not the fixed
    value, or if an expected metric is missing.
    """
    rows = {}
    for task, metrics in METRICS.items():
        if task not in out["results"]:
            continue
        res, cfg = out["results"][task], out["configs"][task]
        used_rev = (cfg.get("dataset_kwargs") or {}).get("revision")
        if used_rev != revision(cfg["dataset_path"]):
            raise ValueError(f"{task}: dataset revision {used_rev!r} is not the pinned one")
        n_shot = int(out["n-shot"][task])
        if n_shot != NUM_FEWSHOT:
            raise ValueError(f"{task}: ran {n_shot}-shot, expected {NUM_FEWSHOT}")
        scores = {}
        for m in metrics:
            if f"{m},none" not in res:
                raise ValueError(f"{task}: metric {m} missing from lm-eval results")
            scores[m] = {"value": float(res[f"{m},none"]), "stderr": float(res[f"{m}_stderr,none"])}
        rows[task] = {
            "metrics": scores,
            "n_shot": n_shot,
            "n_samples": out["n-samples"][task]["effective"],
            "n_samples_total": out["n-samples"][task]["original"],
            "dataset": cfg["dataset_path"],
            "dataset_name": cfg.get("dataset_name"),
            "revision": used_rev,
            "task_version": out["versions"][task],
        }
    return rows


def sample_rows(samples: list[dict]) -> list[dict]:
    """Compact per-item record (choice loglikelihoods, target, acc) for later comparisons."""
    out = []
    for s in sorted(samples, key=lambda s: s["doc_id"]):
        out.append({
            "doc_id": s["doc_id"],
            "target": s["target"],
            "loglik": [float(r[0]) for r in s["filtered_resps"]],
            **{k: float(s[k]) for k in ("acc", "acc_norm") if k in s},
        })
    return out
