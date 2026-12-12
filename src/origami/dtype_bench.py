"""`origami-h2`: CPU fp32 vs bf16 latency, interleaved in one session (H2b).

Both models are loaded once into this process. After discarded warm-up runs,
each round runs every (dtype, prompt length) cell once; dtype order alternates
every round (ABBA...) and length order every two rounds, so slow drift in
machine load hits both dtypes alike. A separate monitor process logs load
average and the busiest other processes every few seconds. The run starts only
after the quiet-machine gate passes (``origami.quiet``).

Outputs in results/h2_cpu_dtype/: h2.json, h2.md, runs.csv, monitor.jsonl.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import torch

from origami import envinfo, h2stats, quiet
from origami.modeling import load, seed_all
from origami.paths import EXPERIMENTS_DIR, PROJECT_ROOT, RESULTS_DIR, rel
from origami.perf import one_run, prompt_ids

CONFIG = EXPERIMENTS_DIR / "h2_cpu_dtype.toml"
OUT_DIR = RESULTS_DIR / "h2_cpu_dtype"
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
METRICS = ("ttft_s", "decode_tok_s", "e2e_s")
# The run counts as quiet if heavy jobs show up in at most this share of monitor samples.
MAX_HEAVY_FRACTION = 0.05


def _log(msg: str) -> None:
    print(msg, flush=True)


def _pin_threads(n: int) -> dict:
    wrong = {k: os.environ.get(k) for k in THREAD_ENV if os.environ.get(k) != str(n)}
    if wrong:
        sys.exit(f"set {', '.join(f'{k}={n}' for k in THREAD_ENV)} before starting (use `make h2`); got {wrong}")
    torch.set_num_threads(n)
    return {
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "env": {k: os.environ[k] for k in THREAD_ENV},
    }


def schedule(dtypes: list[str], lengths: list[int], rounds: int) -> list[tuple[int, str, int]]:
    """(round, dtype, prompt_tokens) in run order: dtype order flips every round, length order every 2."""
    order = []
    for r in range(rounds):
        ds = dtypes if r % 2 == 0 else dtypes[::-1]
        ls = lengths if r % 4 < 2 else lengths[::-1]
        order += [(r, d, p) for d in ds for p in ls]
    return order


def _measure(cfg: dict) -> tuple[list[dict], dict]:
    seed_all(cfg["seed"])
    models = {d: load(cfg["device"], d) for d in cfg["dtypes"]}
    ids = {p: prompt_ids(models[cfg["dtypes"][0]].tokenizer, p) for p in cfg["prompt_tokens"]}
    out_tok = cfg["output_tokens"]
    warm_start = time.time()
    for d in cfg["dtypes"]:
        for p in cfg["prompt_tokens"]:
            for _ in range(cfg["warmup"]):
                one_run(models[d], ids[p], out_tok)
    _log(f"[h2] warm-up done in {time.time() - warm_start:.0f} s")
    runs = []
    plan = schedule(cfg["dtypes"], cfg["prompt_tokens"], cfg["repeats"])
    for i, (r, d, p) in enumerate(plan):
        t = one_run(models[d], ids[p], out_tok)
        runs.append({"seq": i, "round": r, "dtype": d, "prompt_tokens": p, "t": time.time(),
                     "ttft_s": t.ttft_s, "decode_tok_s": t.decode_tok_s, "e2e_s": t.e2e_s})
        if (i + 1) % (4 * len(cfg["dtypes"]) * len(cfg["prompt_tokens"])) == 0:
            _log(f"[h2] {i + 1}/{len(plan)} runs, load {os.getloadavg()}")
    return runs, {"load_s": {d: m.load_seconds for d, m in models.items()}}


def _load_context(samples: list[dict], t0: float, t1: float) -> dict:
    inside = [s for s in samples if t0 <= s["t"] <= t1] or samples
    others = [p for s in inside for p in s["top"]]
    busiest = max(others, key=lambda p: p["cpu"], default=None)
    busiest_user = max((p for p in others if not p["system"]), key=lambda p: p["cpu"], default=None)
    return {
        "samples": len(inside),
        "load_avg_start": inside[0]["load_avg"],
        "load_avg_middle": inside[len(inside) // 2]["load_avg"],
        "load_avg_end": inside[-1]["load_avg"],
        "cpu_total_median": statistics.median(s["cpu_total"] for s in inside),
        "max_other_process": busiest,
        "max_other_non_system_process": busiest_user,
        "heavy_samples": [s for s in inside if s["heavy"]],
    }


def analyze(runs: list[dict], cfg: dict) -> dict:
    cells = {}
    for d in cfg["dtypes"]:
        for p in cfg["prompt_tokens"]:
            sel = [r for r in runs if r["dtype"] == d and r["prompt_tokens"] == p]
            cells[f"{d}/{p}"] = {m: h2stats.spread([r[m] for r in sel]) for m in METRICS}
    rule = cfg["rule"]
    per_length = {}
    for p in cfg["prompt_tokens"]:
        e2e = {d: [r["e2e_s"] for r in runs if r["dtype"] == d and r["prompt_tokens"] == p] for d in cfg["dtypes"]}
        per_length[p] = h2stats.verdict(e2e["fp32"], e2e["bf16"], rule["min_ratio_change"], rule["stability_tol"])
    return {"cells": cells, "per_length": per_length}


def _start_monitor(log_path: Path, interval: float) -> subprocess.Popen:
    log_path.unlink(missing_ok=True)
    return subprocess.Popen(
        [sys.executable, "-m", "origami.quiet", "--out", str(log_path), "--exclude", str(os.getpid()),
         "--interval", str(interval)],
        cwd=PROJECT_ROOT,
    )


def run(config: Path, out_dir: Path) -> dict:
    cfg = tomllib.loads(config.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    threads = _pin_threads(cfg["torch_threads"])
    env = envinfo.collect()
    q = cfg["quiet"]
    gate = quiet.wait_until_quiet({os.getpid(), os.getppid()}, q["window_s"], q["recheck_s"], q["give_up_s"], _log)
    monitor_log = out_dir / "monitor.jsonl"
    mon = _start_monitor(monitor_log, cfg["monitor_interval_s"])
    start = time.time()
    try:
        runs, extra = _measure(cfg)
    finally:
        mon.terminate()
        mon.wait()
    end = time.time()
    samples = [json.loads(line) for line in monitor_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    load_ctx = _load_context(samples, runs[0]["t"], runs[-1]["t"])
    analysis = analyze(runs, cfg)
    quiet_ok = len(load_ctx["heavy_samples"]) <= MAX_HEAVY_FRACTION * load_ctx["samples"]
    per_length = {p: (v["verdict"] if quiet_ok else h2stats.INCONCLUSIVE) for p, v in analysis["per_length"].items()}
    return {
        "config_file": rel(config),
        "config_sha256": envinfo.sha256_file(config),
        "config": cfg,
        "env": env,
        "threads": threads,
        "quiet_gate": gate,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(start)),
        "wall_s": end - start,
        "measured_span_s": runs[-1]["t"] - runs[0]["t"],
        **extra,
        "load": load_ctx,
        "quiet_during_run": quiet_ok,
        **analysis,
        "verdict_per_length": per_length,
        "verdict": h2stats.overall(per_length),
        "runs": runs,
    }


def _fmt_load(t: list[float]) -> str:
    return "/".join(f"{x:.2f}" for x in t)


def _proc(p: dict | None) -> str:
    return f"{p['name']} {p['cpu']:.0f}%" if p else "none"


def render(res: dict) -> str:
    cfg, load_ctx = res["config"], res["load"]
    lines = [
        "# H2b: CPU bf16 vs fp32, interleaved in one session", "",
        "Generated by `make h2` (`origami-h2`). Do not edit by hand. Rule: `docs/experiment-log.md` (H2b).", "",
        f"* started {res['started']}, wall time {res['wall_s']:.0f} s (measured span {res['measured_span_s']:.0f} s); "
        f"code `{res['env']['git']['commit'][:7]}`{' (dirty)' if res['env']['git']['dirty'] else ''}",
        f"* threads: torch {res['threads']['torch_num_threads']} intra-op / {res['threads']['torch_num_interop_threads']} "
        f"inter-op; env " + ", ".join(f"{k}={v}" for k, v in res["threads"]["env"].items()),
        f"* design: {cfg['warmup']} warm-up runs per cell discarded, then {cfg['repeats']} rounds; each round runs all "
        f"4 cells, dtype order flips every round, length order every 2 rounds. Output {cfg['output_tokens']} tokens, greedy.",
        f"* quiet gate before start: waited {res['quiet_gate']['waited_s']:.0f} s, {len(res['quiet_gate']['checks'])} check(s)",
        "", "## End-to-end, TTFT and decode per cell", "",
        "| dtype | prompt tok | metric | n | median | Q1 | Q3 | IQR | min | max | stdev |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, cell in res["cells"].items():
        d, p = key.split("/")
        for m in METRICS:
            s = cell[m]
            lines.append(f"| {d} | {p} | {m} | {s['n']} | {s['median']:.3f} | {s['q1']:.3f} | {s['q3']:.3f} | "
                         f"{s['iqr']:.3f} | {s['min']:.3f} | {s['max']:.3f} | {s['stdev']:.3f} |")
    lines += [
        "", "## Machine load during the measured runs", "",
        f"* monitor samples: {load_ctx['samples']} (every {cfg['monitor_interval_s']:.0f} s)",
        f"* load average 1/5/15: start {_fmt_load(load_ctx['load_avg_start'])}, middle "
        f"{_fmt_load(load_ctx['load_avg_middle'])}, end {_fmt_load(load_ctx['load_avg_end'])}",
        f"* median total CPU {load_ctx['cpu_total_median']:.0f}% (all cores = 100%)",
        f"* max CPU of any non-ORIGAMI process: {_proc(load_ctx['max_other_process'])} (% of one core); "
        f"non-system: {_proc(load_ctx['max_other_non_system_process'])}",
        f"* heavy-job samples: {len(load_ctx['heavy_samples'])} of {load_ctx['samples']} (limit "
        f"{MAX_HEAVY_FRACTION:.0%}) → quiet during run: {res['quiet_during_run']}",
        "", "## Verdict (pre-declared rule, end-to-end seconds)", "",
        "| prompt tok | bf16/fp32 median | both cells stable | verdict |", "|---:|---:|---|---|",
    ]
    for p, v in res["per_length"].items():
        lines.append(f"| {p} | {v['ratio_bf16_over_fp32']:.3f} | {v['stable']} | {res['verdict_per_length'][p]} |")
    lines += ["", f"**H2 overall: {res['verdict']}**", ""]
    return "\n".join(lines)


def _write(res: dict, out_dir: Path) -> None:
    (out_dir / "h2.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    with open(out_dir / "runs.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(res["runs"][0]))
        writer.writeheader()
        writer.writerows(res["runs"])
    (out_dir / "h2.md").write_text(render(res), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    res = run(args.config, args.out_dir)
    _write(res, args.out_dir)
    _log(f"wrote {rel(args.out_dir / 'h2.md')}; H2: {res['verdict']} ({res['wall_s']:.0f} s)")


if __name__ == "__main__":
    main()
