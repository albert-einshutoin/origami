"""Q2 arm T: the tied (single-copy) Q4_K_M GGUF on the JMMLU stratified screen sample, beside JB.

Same runtime, settings and items as JB (``scripts/jb_run.py``): ``llama-score`` from llama.cpp b13151,
lm-eval's JMMLU task, 0-shot, n_ctx 2049, 4 threads, all layers on the GPU, seeds 0, the 200 doc_ids of
``evals/jmmlu_screen/items.tsv``. Only the model differs. Q2 registers no JMMLU threshold; the paired
comparison against JB's per-item records is descriptive.

Usage: ``python scripts/q2_jmmlu.py OUT_DIR``. Writes ``q2_jmmlu.json`` and ``q2_jmmlu_records.jsonl``.
"""

from __future__ import annotations

import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import jb_run
from origami import envinfo
from origami.cli import _check_disk
from origami.ffn import llamacpp
from origami.paths import PROJECT_ROOT, rel

MODEL = PROJECT_ROOT / "artifacts" / "q2" / "qwen3-0.6b-tied-q4_k_m.gguf"
JB_RECORDS = PROJECT_ROOT / "results" / "jb" / "qwen3-0.6b" / "jb_records.jsonl"


def paired(rows: list[dict]) -> dict:
    jb = {r["doc_id"]: r["correct"] for r in map(json.loads, JB_RECORDS.read_text(encoding="utf-8").splitlines())}
    both = sum(r["correct"] and jb[r["doc_id"]] for r in rows)
    t_only = sum(r["correct"] and not jb[r["doc_id"]] for r in rows)
    jb_only = sum(jb[r["doc_id"]] and not r["correct"] for r in rows)
    return {"jb_k": sum(jb.values()), "both_correct": both, "t_only": t_only, "jb_only": jb_only,
            "neither": len(rows) - both - t_only - jb_only, "jb_records_sha256": envinfo.sha256_file(JB_RECORDS)}


def main() -> None:
    out_dir = Path(sys.argv[1])
    _check_disk()
    items, items_sha = jb_run.read_items()
    jb_run.check_items(items)
    jb_run.MODEL = MODEL
    model_sha = envinfo.sha256_file(MODEL)
    llama_commit = subprocess.run(["git", "-C", str(llamacpp.LLAMA), "rev-parse", "HEAD"], check=True,
                                  capture_output=True, text=True).stdout.strip()
    start = time.perf_counter()
    lm_row, samples, tokenizer = jb_run.score(items)
    wall = time.perf_counter() - start
    rows = jb_run.records(items, samples)
    result = {
        "job": "Q2 arm T: tied Q4_K_M GGUF, JMMLU stratified screen sample (compared with JB)",
        "summary": jb_run.summary(rows),
        "paired_vs_jb": paired(rows),
        "lm_eval": lm_row,
        "items": {"path": rel(jb_run.ITEMS), "sha256_at_run": items_sha, "n": len(items), "seed": 20261211},
        "model": {"path": rel(MODEL), "bytes": MODEL.stat().st_size, "sha256": model_sha},
        "runtime": {"scorer": "llama-score (native/llama_score.cpp)", "llama_cpp": {"tag": "b13151", "commit": llama_commit},
                    "tokenizer": tokenizer},
        "settings": jb_run.SETTINGS,
        "wall_s": wall,
        "peak_rss_bytes": {"llama_score": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                           "driver": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
        "git": envinfo.git_state(),
        "records_file": "q2_jmmlu_records.jsonl",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "q2_jmmlu.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "q2_jmmlu_records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    s, p = result["summary"], result["paired_vs_jb"]
    print(f"T: {s['k']}/{s['n']} = {s['acc']:.4f}, Wilson 95% [{s['wilson95'][0]:.4f}, {s['wilson95'][1]:.4f}]; "
          f"JB {p['jb_k']}/200; T-only {p['t_only']}, JB-only {p['jb_only']}; wall {wall:.1f} s")


if __name__ == "__main__":
    main()
