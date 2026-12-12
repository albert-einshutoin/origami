"""QR option C: score one frozen conversation batch on one model, on the original 200's pinned own-eval path.

Usage: ``python scripts/qr_optionc_run.py MODEL K`` (MODEL ``bf16`` or ``tied-q6_k``; K = 1, 2 or 3).
Reads the private ``evals/eval_v2/optionc/batch{K}.jsonl`` (sha256 must equal ``qr_own.BATCH_SHA256[K]``), starts a
fresh ``llama-server`` exactly as ``tiers.run.own_eval`` does (Q0's settings, ``experiments/e01_tiers.toml``,
llama.cpp b13151) and, per item, runs the same ``serve.generate`` + ``runner.score`` as ``serve.run_category``
(eval set ``eval_v2``, plain arm). Writes ``{OUT}/optionc/batch{K}/{MODEL}_records.jsonl`` (gitignored: it holds
generated text) and ``{OUT}/optionc/batch{K}/{MODEL}.json`` (ids-free summary, hashes, runtime). One heavy job.
Checked before a server starts: llama-server, batch, config and GGUF sha256, and free disk.
Rules: docs/experiment-log.md "QR option C: pre-registration of the conversation batches" and its amendment.
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import qr_run
from origami import envinfo, qr_own
from origami.cli import _check_disk
from origami.evals import runner
from origami.ffn import llamacpp
from origami.paths import EVALS_DIR, PROJECT_ROOT, rel
from origami.tiers import plan, serve

OUT = PROJECT_ROOT / "results/qr/qwen3-0.6b/optionc"
ALLOWED_MODELS = ("bf16", "tied-q6_k")
CONFIG_SHA256 = "5bd04877a1933f91f32598520f231984b7de0048873b4b574d67b82f4c1cec6c"
LLAMA_SERVER_SHA256 = "21666bf25837de71d86d8603940d702fa7b141211af974747d8a55a3b2b9deb9"  # b13151 build
CATEGORY, EVAL_SET, ARM = "conversation", "eval_v2", {}


def batch_path(k: int) -> Path:
    return EVALS_DIR / "eval_v2" / "optionc" / f"batch{k}.jsonl"


def load_batch(k: int) -> tuple[list[dict], str]:
    """The frozen batch K, checked against the registered sha256, ids and schema."""
    if k not in qr_own.BATCH_SHA256:
        raise SystemExit(f"K = {k}: only batches {sorted(qr_own.BATCH_SHA256)} are registered")
    path = batch_path(k)
    sha = envinfo.sha256_file(path)
    if sha != qr_own.BATCH_SHA256[k]:
        raise SystemExit(f"batch {k}: sha256 {sha} != registered {qr_own.BATCH_SHA256[k]}")
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if [it["id"] for it in items] != qr_own.BATCH_IDS[k]:
        raise SystemExit(f"batch {k}: ids differ from the registered convc range")
    for it in items:
        if set(it) != {"id", "user", "must_include_any"} or not it["must_include_any"]:
            raise SystemExit(f"batch {k}: {it.get('id')} has an unexpected schema")
    return items, sha


def check_server_binary() -> str:
    """The llama-server binary serve.Server will start must be the pinned b13151 build."""
    path = serve.BIN / "llama-server"
    sha = envinfo.sha256_file(path) if path.is_file() else "missing"
    if sha != LLAMA_SERVER_SHA256:
        raise SystemExit(f"llama-server sha256 {sha} != pinned {LLAMA_SERVER_SHA256} ({path})")
    return sha


def score_batch(server: serve.Server, items: list[dict], batch_sha: str, model_sha: str) -> tuple[dict, list[dict]]:
    """serve.run_category's loop, on the given items instead of a load_split file.

    Each record also carries the batch and GGUF sha256, which scripts/qr_optionc_stats.py checks.
    """
    start = time.perf_counter()
    records, scores = [], []
    for item in items:
        gen = serve.generate(server, CATEGORY, item, EVAL_SET, ARM)
        item_score = runner.score(CATEGORY, item, gen["output"], gen["finished"])
        scores.append(item_score)
        records.append({"id": item["id"], "category": CATEGORY, **gen, "score": item_score,
                        "batch_sha256": batch_sha, "model_sha256": model_sha})
    errors = sum("error" in r for r in records)
    if errors == len(records):
        raise RuntimeError(f"every {CATEGORY} request failed; first: {records[0]['error']}")
    summary = {**runner.aggregate(CATEGORY, scores), "seconds": time.perf_counter() - start, "errors": errors}
    return summary, records


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in ALLOWED_MODELS:
        raise SystemExit(f"usage: qr_optionc_run.py {{{'|'.join(ALLOWED_MODELS)}}} K")
    key, k = sys.argv[1], int(sys.argv[2])
    _check_disk()
    server_sha = check_server_binary()
    items, batch_sha = load_batch(k)
    config_sha = envinfo.sha256_file(plan.CONFIG)
    if config_sha != CONFIG_SHA256:
        raise SystemExit(f"config sha256 {config_sha} != {CONFIG_SHA256}")
    info = qr_run.model_info(key)
    if info["sha256"] != qr_own.MODEL_SHA256[key]:
        raise SystemExit(f"{key}: sha256 {info['sha256']} != option C pin {qr_own.MODEL_SHA256[key]}")
    s = qr_run.settings()
    out = OUT / f"batch{k}"
    records_file = out / f"{key}_records.jsonl"
    if records_file.exists():
        raise SystemExit(f"{rel(records_file)} exists: each batch is scored once per model")
    start = time.perf_counter()
    with serve.Server(PROJECT_ROOT / info["path"], s["server_ctx"], s["threads"], out / f"server_{key}.log") as srv:
        summary, records = score_batch(srv, items, batch_sha, info["sha256"])
    wall = time.perf_counter() - start
    out.mkdir(parents=True, exist_ok=True)
    records_file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    result = {"job": "optionc-batch", "batch": k, "batch_sha256": batch_sha, "model": info,
              "summary": {CATEGORY: summary}, "records_file": rel(records_file),
              "records_sha256": envinfo.sha256_file(records_file), "arm": ARM, "eval_set": EVAL_SET,
              "settings": s,
              "llama_cpp": {"tag": llamacpp.TAG, "commit": llamacpp.SHA, "llama_server_sha256": server_sha},
              "config_sha256": config_sha, "wall_s": wall,
              "peak_rss_bytes": {"children": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                                 "driver": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
              "git": envinfo.git_state(exclude="results")}
    (out / f"{key}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"batch": k, "model": key, **summary}, indent=1))


if __name__ == "__main__":
    main()
