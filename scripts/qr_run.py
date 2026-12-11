"""QR: score one candidate against the original BF16 under the prospective procedure.

Registered in ``docs/experiment-log.md`` ("QR. Reference quant search", "Own-eval procedure", "Frozen own-eval
floors") and ``docs/success-criteria.md`` ("Prospective procedure"). Runtime and settings are Q0's
(``experiments/e01_tiers.toml``, llama.cpp b13151): public tasks and WikiText-2 through ``llama-score``, own eval
through ``llama-server``. One heavy job per invocation.

Usage (``MODEL`` is ``bf16`` or a candidate key from ``MODELS``):
  python scripts/qr_run.py public MODEL LIMIT OUT_DIR   # the five non-JMMLU tasks; LIMIT 200 (stage A) or 0 (full)
  python scripts/qr_run.py jmmlu-screen MODEL OUT_DIR   # JMMLU stratified screen sample (JB's items and settings)
  python scripts/qr_run.py jmmlu-full MODEL OUT_DIR     # JMMLU, full task (stage B)
  python scripts/qr_run.py ppl MODEL OUT_DIR            # WikiText-2, 40 windows, per-window NLL
  python scripts/qr_run.py own MODEL OUT_DIR            # eval v2, all three categories, plain arm
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import jb_run
from origami import envinfo
from origami.cli import _check_disk
from origami.evals import prompts
from origami.ffn import llamacpp
from origami.paths import PROJECT_ROOT, rel
from origami.public import jmmlu, wikitext
from origami.tiers import plan, scorer
from origami.tiers import run as tiers_run

MODELS = {
    "bf16": ("artifacts/e01/qwen3-0.6b-bf16.gguf", "b3314af73afc08afe683ff7772c536df84aa2970ab4ed0202976652151cf6bac"),
    "T": ("artifacts/q2/qwen3-0.6b-tied-q4_k_m.gguf", None),
    "stock-q4_k_m": ("artifacts/e01/qwen3-0.6b-q4_k_m.gguf",
                     "5a66c1be5dc3196aa33dc1bed397aaee85042362d46298bc56ec7c2c4c1e3f75"),
    "tied-q5_k_s": ("artifacts/q2/qwen3-0.6b-tied-q5_k_s.gguf",
                    "becdc9efc062f59ea3faf4d4b4a48c65ffe95b26bf2cebe2e221ff23415ed6ea"),
    "tied-q5_k_m": ("artifacts/q2/qwen3-0.6b-tied-q5_k_m.gguf",
                    "dfb8ccea8a1f9eaea440333706fe7e3c6477e792ec885b8f49e9bf6dfa7c3476"),
    "tied-q6_k": ("artifacts/q2/qwen3-0.6b-tied-q6_k.gguf",
                  "3ef4b8335928452984f74a86855a8648e2d414c67f9b19361027627fc9fe2f22"),
    "tied-q8_0": ("artifacts/q2/qwen3-0.6b-tied-q8_0.gguf",
                  "95954f6b8ec11e5ffa62fb6e50644c68c58af9262d29ea875cc1683d1072792d"),
}
T_SHA_PREFIX, T_SHA_SUFFIX, T_BYTES = "d3cc1186", "2f75f41", 396_704_640
FIVE = ["arc_easy", "arc_challenge", "hellaswag", "piqa", "winogrande"]


def model_info(key: str) -> dict:
    path_s, sha_expected = MODELS[key]
    path = PROJECT_ROOT / path_s
    sha = envinfo.sha256_file(path)
    if sha_expected and sha != sha_expected:
        raise SystemExit(f"{key}: sha256 {sha} != {sha_expected}")
    if key == "T" and not (sha.startswith(T_SHA_PREFIX) and sha.endswith(T_SHA_SUFFIX)
                           and path.stat().st_size == T_BYTES):
        raise SystemExit(f"T: sha256 {sha} / bytes {path.stat().st_size} differ from Q2's file")
    return {"key": key, "path": rel(path), "bytes": path.stat().st_size, "sha256": sha}


def settings() -> dict:
    return plan.load_config()["settings"]


def public(model: Path, limit: int, out: Path, s: dict) -> dict:
    with scorer.Scorer(model, s["score_ctx"] + 1, threads=s["threads"]) as sc:
        rows = scorer.public_tasks(sc, FIVE, limit, out / "samples")
        return {"tasks": rows, "tokenizer": sc.info, "limit": limit}


def jmmlu_screen(model: Path, out: Path, s: dict) -> dict:
    items, items_sha = jb_run.read_items()
    jb_run.check_items(items)
    jb_run.MODEL = model
    _, samples, tokenizer = jb_run.score(items)
    rows = jb_run.records(items, samples)
    out.mkdir(parents=True, exist_ok=True)
    (out / "jmmlu_screen_records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return {"summary": jb_run.summary(rows), "items_sha256_at_run": items_sha, "tokenizer": tokenizer,
            "settings": jb_run.SETTINGS}


def jmmlu_full(model: Path, out: Path, s: dict) -> dict:
    with scorer.Scorer(model, s["score_ctx"] + 1, threads=s["threads"]) as sc:
        rows = scorer.public_tasks(sc, [jmmlu.TASK], 0, out / "samples")
        return {"tasks": rows, "tokenizer": sc.info, "limit": 0}


def ppl(model: Path, out: Path, s: dict) -> dict:
    """Same windows as Q0's ``scorer.wikitext_ppl``, with each window's NLL and token count kept."""
    with scorer.Scorer(model, s["ppl_context"] + 1, threads=s["threads"]) as sc:
        ids = sc.tokenize(wikitext.load_text(), add_special=False)
        ws = wikitext.windows(len(ids), s["ppl_context"], s["ppl_stride"])[: s["ppl_windows"] or None]
        bos = [sc.info["bos"]] if sc.info["add_bos"] else []
        windows = []
        for w in ws:
            lp, n, _ = sc.score(bos + ids[w.begin : w.end], len(bos) + w.score_from - w.begin)
            windows.append({"begin": w.begin, "end": w.end, "nll": -lp, "n": n})
    total, scored = sum(w["nll"] for w in windows), sum(w["n"] for w in windows)
    return {"context": s["ppl_context"], "stride": s["ppl_stride"], "n_tokens": len(ids), "n_windows": len(windows),
            "n_scored": scored, "total_nll": total, "ppl": wikitext.perplexity(total, scored),
            "bos_prepended": bool(bos), "windows": windows}


def own(model: Path, out: Path, s: dict) -> dict:
    return tiers_run.own_eval(model, s, prompts.CATEGORIES, {}, out / "own_records.jsonl", out / "server_own.log")


JOBS = {"public": public, "jmmlu-screen": jmmlu_screen, "jmmlu-full": jmmlu_full, "ppl": ppl, "own": own}


def main() -> None:
    job, key = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[3]) if job == "public" else None
    out = Path(sys.argv[4] if job == "public" else sys.argv[3])
    _check_disk()
    info = model_info(key)
    s = settings()
    model = PROJECT_ROOT / info["path"]
    start = time.perf_counter()
    data = JOBS[job](model, limit, out, s) if job == "public" else JOBS[job](model, out, s)
    wall = time.perf_counter() - start
    result = {"job": job, "model": info, **data, "settings": s,
              "llama_cpp": {"tag": llamacpp.TAG, "commit": llamacpp.SHA},
              "config_sha256": envinfo.sha256_file(plan.CONFIG), "wall_s": wall,
              "peak_rss_bytes": {"children": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                                 "driver": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
              "git": envinfo.git_state(exclude="results")}
    out.mkdir(parents=True, exist_ok=True)
    name = f"{job}.json"
    (out / name).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{job} {key}: wrote {name}; wall {wall:.1f} s")


if __name__ == "__main__":
    main()
