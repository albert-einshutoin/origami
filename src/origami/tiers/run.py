"""`origami-e01-tiers`: E01 per RAM tier (plain Q4_K_M, llama.cpp b13151) and E19 decode penalties.

Per candidate (each step is skipped when its output file exists, so a stopped run resumes):
  1. download the pinned HF snapshot; convert to BF16 GGUF; ``llama-quantize`` to Q4_K_M (D18 recipe)
  2. fit: CPU ``llama-bench -pg P,G -lm none`` (one P+G-token context, weights in process memory, so
     mapped file pages are not double-counted next to the CPU repack copy) under ``/usr/bin/time -l`` -> max RSS
  3. speed: ``llama-bench`` Metal and CPU (prompt 128/512, 128 generated, 5 repetitions)
  4. own eval (eval_v2, greedy, thinking off) through ``llama-server``
  5. public tasks (6 x first 200 items, 0-shot) and WikiText-2 PPL (Q4_K_M and BF16) through ``llama-score``
Then the tier picks, E19 arms on each pick's conversation set and on the original Qwen3-0.6B (BF16 GGUF,
the R22 kill test), and the report (``origami.tiers.report``). One heavy job at a time, by construction.
Writes ``results/e01_tiers/`` (``--quick``: ``results/quick/e01_tiers/``).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from origami import envinfo
from origami.cli import _check_disk
from origami.evals import prompts
from origami.ffn import llamacpp
from origami.paths import ARTIFACTS_DIR, PROJECT_ROOT, RESULTS_DIR, rel
from origami.tiers import plan, report, scorer, serve

GGUF_ROOT = ARTIFACTS_DIR / "e01_tiers"
HF_PATTERNS = ["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "*.tiktoken", "LICENSE*"]


def _log(msg: str) -> None:
    print(f"[e01-tiers {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _step(path: Path, label: str, fn) -> dict:
    """Run ``fn`` once and cache its JSON result at ``path``."""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    _check_disk()
    _log(label)
    start = time.perf_counter()
    data = {**fn(), "wall_s": time.perf_counter() - start}
    _write(path, data)
    return data


def _snapshot(c: plan.Candidate) -> tuple[Path, int]:
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(c.repo, revision=c.revision, allow_patterns=HF_PATTERNS))
    size = sum(p.resolve().stat().st_size for p in path.rglob("*") if p.is_file())
    return path, size


def ggufs(c: plan.Candidate, quant: str) -> dict:
    """BF16 and Q4_K_M GGUF paths for a candidate, building them if needed."""
    if c.q4_gguf:
        return {"bf16": PROJECT_ROOT / c.original_gguf, "q4": PROJECT_ROOT / c.q4_gguf, "download_bytes": 0}
    out = GGUF_ROOT / c.key
    bf16, q4 = out / f"{c.key}-bf16.gguf", out / f"{c.key}-{quant.lower()}.gguf"
    snap, size = _snapshot(c)
    _check_disk()
    out.mkdir(parents=True, exist_ok=True)
    if not bf16.exists():
        _log(f"{c.key}: convert to BF16 GGUF")
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONPATH": str(llamacpp.LLAMA / "gguf-py")}
        tmp = bf16.with_suffix(".tmp")
        subprocess.run(["uv", "run", "--with", llamacpp.SENTENCEPIECE, "python", str(llamacpp.LLAMA / "convert_hf_to_gguf.py"),
                        str(snap), "--outtype", "bf16", "--outfile", str(tmp)], check=True, env=env, cwd=PROJECT_ROOT)
        tmp.replace(bf16)
    if not q4.exists():
        _log(f"{c.key}: quantize {quant}")
        tmp = q4.with_suffix(".tmp")
        subprocess.run([str(llamacpp.BIN / "llama-quantize"), str(bf16), str(tmp), quant], check=True, capture_output=True)
        tmp.replace(q4)
    return {"bf16": bf16, "q4": q4, "download_bytes": size}


def fit_run(model: Path, s: dict) -> dict:
    cmd = ["/usr/bin/time", "-l", str(llamacpp.BIN / "llama-bench"), "-m", str(model), "-p", "0", "-n", "0",
           "-pg", f"{s['fit_ctx_prompt']},{s['fit_ctx_gen']}", "-r", "1", "-lm", "none", "-ngl", "0", "-t", str(s["threads"]),
           "-o", "json"]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return {"process": llamacpp.parse_time_l(proc.stderr), "tests": json.loads(proc.stdout),
            "cmd": " ".join(cmd[2:]).replace(str(PROJECT_ROOT) + "/", "")}


def speed_run(model: Path, s: dict) -> dict:
    return {backend: llamacpp.bench(model, ngl, s["bench_prompts"], s["bench_gen"], s["bench_reps"], s["threads"])
            for backend, ngl in llamacpp.BACKENDS.items()}


def own_eval(model: Path, s: dict, categories: tuple[str, ...], arm: dict, records_file: Path, log: Path) -> dict:
    summary, records = {}, []
    with serve.Server(model, s["server_ctx"], s["threads"], log) as srv:
        for cat in categories:
            summary[cat], recs = serve.run_category(srv, cat, s["eval_set"], s["eval_limit"], arm)
            records += recs
    records_file.parent.mkdir(parents=True, exist_ok=True)
    records_file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return {"summary": summary, "records_file": rel(records_file), "arm": arm}


def public_run(model: Path, s: dict, samples_dir: Path) -> dict:
    with scorer.Scorer(model, s["score_ctx"] + 1, threads=s["threads"]) as sc:
        rows = scorer.public_tasks(sc, s["public_tasks"], s["public_limit"], samples_dir)
        return {"tasks": rows, "acc_mean": scorer.public_average(rows), "tokenizer": sc.info}


def ppl_run(model: Path, s: dict) -> dict:
    with scorer.Scorer(model, s["ppl_context"] + 1, threads=s["threads"]) as sc:
        return scorer.wikitext_ppl(sc, s["ppl_context"], s["ppl_stride"], s["ppl_windows"])


def measure(c: plan.Candidate, s: dict, dest: Path) -> dict:
    d = dest / c.key
    files = _step(d / "files.json", f"{c.key}: GGUF files", lambda: {
        k: ({"path": rel(v), "bytes": v.stat().st_size, "sha256": envinfo.sha256_file(v)} if isinstance(v, Path) else v)
        for k, v in ggufs(c, s["quant_type"]).items()})
    q4, bf16 = PROJECT_ROOT / files["q4"]["path"], PROJECT_ROOT / files["bf16"]["path"]
    return {
        "candidate": c.__dict__, "files": files,
        "fit": _step(d / "fit.json", f"{c.key}: fit (CPU, one {s['fit_ctx_prompt'] + s['fit_ctx_gen']}-token context)",
                     lambda: fit_run(q4, s)),
        "speed": _step(d / "speed.json", f"{c.key}: llama-bench Metal + CPU", lambda: speed_run(q4, s)),
        "own": _step(d / "own.json", f"{c.key}: own eval ({s['eval_set']})", lambda: own_eval(
            q4, s, prompts.CATEGORIES, {}, d / "own_records.jsonl", d / "server_own.log")),
        "public": _step(d / "public.json", f"{c.key}: public tasks", lambda: public_run(q4, s, d / "public_samples")),
        "ppl_q4": _step(d / "ppl_q4.json", f"{c.key}: WikiText-2 PPL Q4_K_M", lambda: ppl_run(q4, s)),
        "ppl_bf16": _step(d / "ppl_bf16.json", f"{c.key}: WikiText-2 PPL BF16", lambda: ppl_run(bf16, s)),
    }


def e19_arms(key: str, model: Path, fmt: str, s: dict, arms: dict, dest: Path, with_base: bool) -> dict:
    """Conversation-only runs per arm (and the no-penalty base when ``with_base``)."""
    d = dest / key
    runs = {"none": {}} if with_base else {}
    runs.update(arms)
    return {name: _step(d / f"e19_{fmt}_{name}.json", f"{key}: E19 {fmt} arm {name}", lambda a=arm, n=name: own_eval(
        model, s, ("conversation",), a, d / f"e19_{fmt}_{n}_records.jsonl", d / f"server_e19_{fmt}_{n}.log"))
        for name, arm in runs.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--stop-after", choices=["measure"], help="skip E19 and the report (staged runs)")
    args = parser.parse_args()
    cfg = plan.load_config(quick=args.quick)
    s = cfg["settings"]
    dest = (RESULTS_DIR / "quick" / "e01_tiers") if args.quick else (RESULTS_DIR / "e01_tiers")
    dest.mkdir(parents=True, exist_ok=True)
    _check_disk()
    llamacpp.build_tools()
    models = {c.key: measure(c, s, dest) for c in cfg["candidates"]}
    if args.stop_after == "measure":
        return
    picks = report.tier_picks(cfg, models)
    for key in sorted({k for k in picks.values() if k}):
        models[key]["e19_q4"] = e19_arms(key, PROJECT_ROOT / models[key]["files"]["q4"]["path"], "q4", s, cfg["e19"],
                                         dest, with_base=False)
    orig = cfg["e19_original"]["model"]
    if orig in models:
        models[orig]["e19_bf16"] = e19_arms(orig, PROJECT_ROOT / models[orig]["files"]["bf16"]["path"], "bf16", s,
                                            cfg["e19"], dest, with_base=True)
    res = report.build(cfg, models, picks)
    res["env"] = {**envinfo.collect(), "git": envinfo.git_state(exclude="results")}
    res["llama_cpp"] = {"tag": llamacpp.TAG, "commit": llamacpp.SHA}
    res["config_sha256"] = envinfo.sha256_file(plan.CONFIG)
    _write(dest / "tiers.json", res)
    (dest / "tiers.md").write_text(report.render(res), encoding="utf-8")
    _log(f"wrote {rel(dest / 'tiers.md')}")


if __name__ == "__main__":
    main()
