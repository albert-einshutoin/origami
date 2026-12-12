"""`origami-baseline`: regenerate the Phase 0 baseline results from scratch."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

from origami import envinfo, report
from origami.modeling import disk_size, model_dir
from origami.paths import ARTIFACTS_DIR, EXPERIMENTS_DIR, PROJECT_ROOT, RESULTS_DIR, rel

CONFIG = EXPERIMENTS_DIR / "baseline.toml"
MIN_FREE_BYTES = 10 * 1024**3


def _check_disk() -> None:
    for path in (Path("/"), PROJECT_ROOT):
        free = shutil.disk_usage(path).free
        if free < MIN_FREE_BYTES:
            sys.exit(f"stopping: only {free / 1024**3:.1f} GiB free on the volume holding {rel(path)} (< 10 GiB)")


def _ensure_model() -> Path:
    try:
        return model_dir(offline=True)
    except Exception:  # not cached yet: download the pinned revision once
        print("model not cached; downloading pinned revision", flush=True)
        return model_dir(offline=False)


def _run(args: list[str]) -> float:
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
    start = time.perf_counter()
    subprocess.run([sys.executable, *args], check=True, env=env, cwd=PROJECT_ROOT)
    return time.perf_counter() - start


def _run_rows(profile: dict, out_dir: Path, timings: dict) -> list[dict]:
    rows = []
    worker_profile = {k: v for k, v in profile.items() if k not in ("rows", "capture")}
    for spec in profile["rows"]:
        name = f"{spec['device']}-{spec['dtype']}"
        print(f"[row] {name}", flush=True)
        row_json = out_dir / f".row_{name}.json"
        outputs = out_dir / "eval_outputs" / f"{name}.jsonl"
        outputs.parent.mkdir(parents=True, exist_ok=True)
        timings[f"row {name}"] = _run([
            "-m", "origami.worker", "--device", spec["device"], "--dtype", spec["dtype"],
            "--profile-json", json.dumps(worker_profile), "--out", str(row_json), "--outputs", str(outputs),
        ])
        rows.append(json.loads(row_json.read_text(encoding="utf-8")))
        row_json.unlink()
    return rows


def _run_capture(profile: dict, quick: bool, timings: dict) -> dict:
    cap = profile["capture"]
    out = ARTIFACTS_DIR / "activations" / ("quick" if quick else "baseline")
    args = ["-m", "origami.capture", "--layers", cap["layers"], "--device", cap["device"], "--dtype", cap["dtype"],
            "--max-bytes", str(cap["max_bytes"]), "--chunk-bytes", str(cap["chunk_bytes"]),
            "--seed", str(profile["seed"]), "--out", str(out)]
    if cap["item_limit"]:
        args += ["--item-limit", str(cap["item_limit"])]
    print("[capture]", flush=True)
    timings["activation capture"] = _run(args)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    return {**manifest, "dir": rel(out), "disk_bytes": sum(p.stat().st_size for p in out.iterdir())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="smoke-test profile; writes results/quick/")
    args = parser.parse_args()
    _check_disk()
    profile_name = "quick" if args.quick else "full"
    profile = tomllib.loads(CONFIG.read_text(encoding="utf-8"))[profile_name]
    out_dir = RESULTS_DIR / "quick" if args.quick else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    env = envinfo.collect()  # git state as of the start of the run
    start = time.perf_counter()
    snapshot = _ensure_model()
    rows = _run_rows(profile, out_dir, timings)
    _check_disk()
    activations = _run_capture(profile, args.quick, timings)
    timings["total"] = time.perf_counter() - start
    results = {
        "profile": profile_name,
        "config_file": rel(CONFIG),
        "config_sha256": envinfo.sha256_file(CONFIG),
        "profile_settings": profile,
        "env": env,
        "model_disk": disk_size(snapshot),
        "eval_data_sha256": report.eval_data_hashes(),
        "rows": rows,
        "activations": activations,
        "wall_times_s": timings,
    }
    if not args.quick:
        results["h2_controlled"] = report.h2_summary(RESULTS_DIR / "h2_cpu_dtype" / "h2.json")
        results["public_bench"] = report.public_bench_summary(RESULTS_DIR / "public_bench" / "public_bench.json")
    report.write(results, out_dir)
    print(f"wrote {rel(out_dir / 'baseline.md')} in {timings['total']:.0f} s")


if __name__ == "__main__":
    main()
