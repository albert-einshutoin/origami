"""R05 kill test: zstd -19 on the E01 Q4_K_M GGUF, size and added (warm) load time.

Registered in ``docs/experiment-log.md`` ("R05 kill test pre-registration"). Clause A: >= 10 % smaller
(10 * zst <= 9 * orig). Clause B: median paired added load (decompress to disk + llama-bench, minus llama-bench on
the plain file) <= 1 s, warm page cache. Clause C: cold start was not measured in E01-per-tier, so it is unmet.
Run as ``python -m origami.r05``; writes ``results/r05/r05.json``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from origami import quiet
from origami.paths import ARTIFACTS_DIR, PROJECT_ROOT, RESULTS_DIR, rel

SOURCE = ARTIFACTS_DIR / "e01" / "qwen3-0.6b-q4_k_m.gguf"
SOURCE_BYTES = 484_219_840
SOURCE_SHA256 = "5a66c1be5dc3196aa33dc1bed397aaee85042362d46298bc56ec7c2c4c1e3f75"
LLAMA_BENCH = PROJECT_ROOT / ".cache" / "llama.cpp" / "build" / "bin" / "llama-bench"
SCRATCH = PROJECT_ROOT / ".cache" / "r05"
OUT = RESULTS_DIR / "r05" / "r05.json"

PRIMARY = ("-19", "-T1")
DESCRIPTIVE = ("-19", "--long=27", "-T1")
N_PAIRS = 11
MAX_ADDED_S = 1.0
MIN_FREE_KIB = 10 * 1024 * 1024  # 10 GiB
QUIET = {"window_s": 5.0, "recheck_s": 60.0, "give_up_s": 7200.0}
CLAUSE_C = False  # E01-per-tier recorded no load or cold-start time (see the pre-registration)


def size_passes(orig: int, zst: int) -> bool:
    """Clause A on exact integers: at least 10 % smaller."""
    return 10 * zst <= 9 * orig


def pair_order(i: int) -> tuple[str, str]:
    """Pair 0 runs A then B, pair 1 B then A, and so on."""
    return ("A", "B") if i % 2 == 0 else ("B", "A")


def added_summary(a: Sequence[float], b: Sequence[float]) -> dict:
    """Paired differences B - A, their median (clause B), spread and the near-the-line flag."""
    if len(a) != len(b) or not a:
        raise ValueError("need the same, non-zero number of A and B runs")
    diffs = [y - x for x, y in zip(a, b, strict=True)]
    q = statistics.quantiles(diffs, n=4, method="inclusive") if len(diffs) > 1 else [diffs[0]] * 3
    med = statistics.median(diffs)
    return {
        "diffs_s": diffs, "median_s": med, "min_s": min(diffs), "max_s": max(diffs), "iqr_s": [q[0], q[2]],
        "passes": med <= MAX_ADDED_S, "near_the_line": min(diffs) <= MAX_ADDED_S <= max(diffs),
    }


def verdict(clause_a: bool, clause_b: bool, clause_c: bool) -> str:
    return "PASS" if clause_a and clause_b and clause_c else "FAIL"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_source(path: Path = SOURCE, size: int = SOURCE_BYTES, digest: str = SOURCE_SHA256) -> None:
    if path.stat().st_size != size or sha256(path) != digest:
        raise ValueError(f"{path.name}: size or sha256 does not match the pre-registered pin")


def disk_ok(paths: Sequence[Path] = (PROJECT_ROOT, Path("/"))) -> None:
    for p in paths:
        free_kib = shutil.disk_usage(p).free // 1024
        if free_kib < MIN_FREE_KIB:
            raise RuntimeError(f"less than 10 GiB free on the disk holding {rel(p)}; stopping")


def _run(cmd: Sequence[str | Path], **kw) -> float:
    start = time.perf_counter()
    subprocess.run([str(c) for c in cmd], check=True, **kw)
    return time.perf_counter() - start


def compress(flags: Sequence[str], dest: Path) -> dict:
    disk_ok()
    seconds = _run(["zstd", *flags, "-q", "-f", SOURCE, "-o", dest])
    back = dest.with_suffix(".roundtrip")
    long_flags = [f for f in flags if f.startswith("--long")]
    _run(["zstd", "-d", "-q", "-f", *long_flags, dest, "-o", back])
    ok = sha256(back) == SOURCE_SHA256
    back.unlink()
    if not ok:
        raise RuntimeError(f"round trip of {dest.name} does not give back the pinned file")
    zst = dest.stat().st_size
    return {"flags": list(flags), "bytes": zst, "sha256": sha256(dest), "saved": 1 - zst / SOURCE_BYTES,
            "passes_10pct": size_passes(SOURCE_BYTES, zst), "compress_s": seconds, "roundtrip_ok": ok}


def _bench(model: Path) -> list[str | Path]:
    return [LLAMA_BENCH, "-m", model, "-p", "0", "-n", "1", "-r", "1", "--no-warmup", "-ngl", "99", "-o", "json"]


def path_a() -> float:
    return _run(_bench(SOURCE), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def path_b(zst: Path) -> float:
    scratch = SCRATCH / "scratch.gguf"
    disk_ok()
    try:
        return (_run(["zstd", "-d", "-q", "-T1", "-f", zst, "-o", scratch])
                + _run(_bench(scratch), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    finally:
        scratch.unlink(missing_ok=True)


def decompress_only(zst: Path) -> float:
    return _run(["zstd", "-d", "-q", "-T1", "-c", zst], stdout=subprocess.DEVNULL)


def timed_pairs(run_a: Callable[[], float], run_b: Callable[[], float], n: int = N_PAIRS) -> tuple[list, list]:
    """One untimed run of each path, then n pairs in alternating order."""
    run_a(), run_b()
    a, b = [], []
    for i in range(n):
        for which in pair_order(i):
            (a if which == "A" else b).append(run_a() if which == "A" else run_b())
    return a, b


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _machine() -> dict:
    up = subprocess.run(["uptime"], capture_output=True, text=True, check=True).stdout.strip()
    top = subprocess.run(["ps", "-Ao", "pcpu,comm", "-r"], capture_output=True, text=True, check=True).stdout
    return {"uptime": up, "top": [" ".join(line.split()[:1] + [Path(line.split(None, 1)[1]).name])
                                  for line in top.splitlines()[1:9] if len(line.split(None, 1)) == 2]}


def _gate() -> dict:
    try:
        return {"under_load": False, **quiet.wait_until_quiet(
            {os.getpid(), os.getppid()}, QUIET["window_s"], QUIET["recheck_s"], QUIET["give_up_s"], _log)}
    except SystemExit as stop:
        return {"under_load": True, "gave_up": str(stop)}


def _monitor_summary(log: Path) -> dict:
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []
    busiest: dict[str, float] = {}
    for row in rows:
        for p in row.get("top", []):
            busiest[p["name"]] = max(busiest.get(p["name"], 0.0), p["cpu"])
    return {"samples": len(rows), "max_load_1m": max((r["load_avg"][0] for r in rows), default=None),
            "busiest_other": dict(sorted(busiest.items(), key=lambda kv: -kv[1])[:5])}


def run_timing(zst: Path) -> dict:
    for f in (SOURCE, zst):
        _run(["cat", f], stdout=subprocess.DEVNULL)  # warm page cache, as registered
    before = _machine()
    gate = _gate()
    log = SCRATCH / "monitor.jsonl"
    log.unlink(missing_ok=True)
    mon = subprocess.Popen([sys.executable, "-m", "origami.quiet", "--out", str(log), "--exclude", str(os.getpid())])
    try:
        a, b = timed_pairs(path_a, lambda: path_b(zst))
        dec = [decompress_only(zst) for _ in range(N_PAIRS)]
    finally:
        mon.terminate()
        mon.wait()
    return {"machine_before": before, "gate": gate, "monitor": _monitor_summary(log), "a_s": a, "b_s": b,
            "added": added_summary(a, b), "decompress_only_s": dec,
            "decompress_only_median_s": statistics.median(dec)}


def main() -> None:
    check_source()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    primary_zst, extra_zst = SCRATCH / "q4.primary.zst", SCRATCH / "q4.long27.zst"
    report = {"source": {"path": rel(SOURCE), "bytes": SOURCE_BYTES, "sha256": SOURCE_SHA256},
              "zstd": subprocess.run(["zstd", "--version"], capture_output=True, text=True).stdout.strip()}
    try:
        report["size_primary"] = compress(PRIMARY, primary_zst)
        report["size_descriptive_long27"] = compress(DESCRIPTIVE, extra_zst)
        extra_zst.unlink()
        report["timing_warm"] = run_timing(primary_zst)
    finally:
        for f in SCRATCH.glob("q4.*"):
            f.unlink()
    a_ok, b_ok = report["size_primary"]["passes_10pct"], report["timing_warm"]["added"]["passes"]
    report["clauses"] = {"A_size": a_ok, "B_added_load_warm": b_ok, "C_cold_start_measured_problem": CLAUSE_C}
    report["verdict"] = verdict(a_ok, b_ok, CLAUSE_C)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("clauses", "verdict")}, indent=2))


if __name__ == "__main__":
    main()
