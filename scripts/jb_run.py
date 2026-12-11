"""JB: the original Qwen3-0.6B BF16 on the JMMLU stratified screen sample (owner decision 2026-12-11).

Registered in ``docs/experiment-log.md`` ("Owner decisions on Q1") and the backlog JB row: the original
BF16 GGUF through ``llama-score`` (llama.cpp b13151), the runtime Q2 and QR use, on the 200 items of
``evals/jmmlu_screen/items.tsv``. Scoring settings are Q0's public-task settings (``results/e01_tiers``):
0-shot, lm-eval's JMMLU task (``origami.public.jmmlu``), n_ctx = score_ctx + 1 = 2049, 4 threads,
all layers on the GPU, seeds 0. Only the item selection differs: the listed doc_ids instead of the first 200.
JB has no pass or fail; it is the baseline later comparisons use.

Usage: ``python scripts/jb_run.py OUT_DIR``. Writes ``jb.json`` and ``jb_records.jsonl``; no absolute paths.
"""

from __future__ import annotations

import hashlib
import json
import math
import resource
import subprocess
import sys
import time
from pathlib import Path

from origami import envinfo
from origami.cli import _check_disk
from origami.ffn import llamacpp
from origami.paths import PROJECT_ROOT, rel
from origami.public import harness, jmmlu
from origami.public.bench import SEED
from origami.tiers import scorer

ITEMS = PROJECT_ROOT / "evals" / "jmmlu_screen" / "items.tsv"
ITEMS_SHA256 = "d9c59f2e033fab6836ce130d434ffc399304fa9c1f36c69c143a8b4ba43d2467"
MODEL = PROJECT_ROOT / "artifacts" / "e01" / "qwen3-0.6b-bf16.gguf"
MODEL_SHA256 = "b3314af73afc08afe683ff7772c536df84aa2970ab4ed0202976652151cf6bac"
SETTINGS = {"score_ctx": 2048, "n_ctx": 2049, "threads": 4, "n_gpu_layers": 99, "num_fewshot": harness.NUM_FEWSHOT,
            "seed": SEED, "bootstrap_iters": 100000, "task": jmmlu.TASK}
Z95 = 1.959963984540054


def wilson(k: int, n: int) -> tuple[float, float]:
    p, z2 = k / n, Z95 * Z95
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return centre - half, centre + half


def read_items() -> tuple[list[dict], str]:
    raw = ITEMS.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != ITEMS_SHA256:
        raise SystemExit(f"item list sha256 {sha} != registered {ITEMS_SHA256}")
    lines = raw.decode("utf-8").splitlines()
    if lines[0] != "doc_id\tsubject\tsubject_row":
        raise SystemExit(f"unexpected item-list header {lines[0]!r}")
    items = [dict(zip(("doc_id", "subject", "subject_row"), ln.split("\t"))) for ln in lines[1:]]
    items = [{"doc_id": int(i["doc_id"]), "subject": i["subject"], "subject_row": int(i["subject_row"])} for i in items]
    if len(items) != 200 or len({i["doc_id"] for i in items}) != 200:
        raise SystemExit("item list must hold 200 distinct doc_ids")
    return items, sha


def check_items(items: list[dict]) -> None:
    """Each doc_id must be the loader's item of that subject and subject row."""
    docs = jmmlu.read_archive(jmmlu.archive_path())
    first: dict[str, int] = {}
    for i, d in enumerate(docs):
        first.setdefault(d["subject"], i)
    for it in items:
        d = docs[it["doc_id"]]
        if d["subject"] != it["subject"] or it["doc_id"] - first[it["subject"]] != it["subject_row"]:
            raise SystemExit(f"doc_id {it['doc_id']} does not match {it['subject']} row {it['subject_row']}")


def score(items: list[dict]) -> tuple[dict, list[dict], dict]:
    from lm_eval import simple_evaluate
    from lm_eval.tasks import TaskManager

    ids = [i["doc_id"] for i in items]
    with scorer.Scorer(MODEL, SETTINGS["n_ctx"], SETTINGS["n_gpu_layers"], SETTINGS["threads"]) as sc:
        out = simple_evaluate(model=scorer.make_lm(sc), tasks=harness.task_specs([jmmlu.TASK], TaskManager()),
                              num_fewshot=SETTINGS["num_fewshot"], samples={jmmlu.TASK: ids}, log_samples=True,
                              random_seed=SEED, numpy_random_seed=SEED, torch_random_seed=SEED,
                              fewshot_random_seed=SEED, bootstrap_iters=SETTINGS["bootstrap_iters"])
        tokenizer = sc.info
    return harness.summarize(out)[jmmlu.TASK], out["samples"][jmmlu.TASK], tokenizer


def records(items: list[dict], samples: list[dict]) -> list[dict]:
    by_id = {s["doc_id"]: s for s in samples}
    if sorted(by_id) != sorted(i["doc_id"] for i in items):
        raise SystemExit("scored doc_ids differ from the item list")
    rows = []
    for it in items:
        s = by_id[it["doc_id"]]
        loglik = [float(r[0]) for r in s["filtered_resps"]]
        chosen = max(range(len(loglik)), key=loglik.__getitem__)
        gold = int(s["target"])
        correct = chosen == gold
        if correct != bool(s["acc"]):
            raise SystemExit(f"doc_id {it['doc_id']}: argmax disagrees with lm-eval acc")
        rows.append({**it, "chosen": "ABCD"[chosen], "gold": "ABCD"[gold], "correct": correct, "loglik": loglik})
    return rows


def summary(rows: list[dict]) -> dict:
    k, n = sum(r["correct"] for r in rows), len(rows)
    lo, hi = wilson(k, n)
    subjects: dict[str, list[int]] = {}
    for r in rows:
        subjects.setdefault(r["subject"], [0, 0])
        subjects[r["subject"]][0] += r["correct"]
        subjects[r["subject"]][1] += 1
    return {"k": k, "n": n, "acc": k / n, "wilson95": [lo, hi],
            "per_subject": {s: {"k": a, "n": b} for s, (a, b) in sorted(subjects.items())}}


def main() -> None:
    out_dir = Path(sys.argv[1])
    _check_disk()
    items, items_sha = read_items()
    check_items(items)
    model_sha = envinfo.sha256_file(MODEL)
    if model_sha != MODEL_SHA256:
        raise SystemExit(f"model sha256 {model_sha} != {MODEL_SHA256}")
    llama_commit = subprocess.run(["git", "-C", str(llamacpp.LLAMA), "rev-parse", "HEAD"], check=True,
                                  capture_output=True, text=True).stdout.strip()
    start = time.perf_counter()
    lm_row, samples, tokenizer = score(items)
    wall = time.perf_counter() - start
    rows = records(items, samples)
    result = {
        "job": "JB: original Qwen3-0.6B BF16, JMMLU stratified screen sample (owner decision 2026-12-11)",
        "summary": summary(rows),
        "lm_eval": lm_row,
        "items": {"path": rel(ITEMS), "sha256_at_run": items_sha, "n": len(items), "seed": 20261211},
        "model": {"path": rel(MODEL), "bytes": MODEL.stat().st_size, "sha256": model_sha},
        "runtime": {"scorer": "llama-score (native/llama_score.cpp)", "llama_cpp": {"tag": "b13151", "commit": llama_commit},
                    "tokenizer": tokenizer},
        "settings": SETTINGS,
        "wall_s": wall,
        "peak_rss_bytes": {"llama_score": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                           "driver": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
        "git": envinfo.git_state(),
        "records_file": "jb_records.jsonl",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "jb.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "jb_records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    s = result["summary"]
    print(f"JB: {s['k']}/{s['n']} = {s['acc']:.4f}, Wilson 95% [{s['wilson95'][0]:.4f}, {s['wilson95'][1]:.4f}]; "
          f"wall {wall:.1f} s")


if __name__ == "__main__":
    main()
