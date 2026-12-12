"""Reduce llama-server logs to aggregate-only timing summaries for the public tree.

A llama-server log holds one ``print_timing`` block per request (prompt processing, generation and total time).
The public tree keeps only aggregates: request count, mean, median, p95, min and max of each time and token
count, plus the server settings the log reports once (model file, slots, context, threads) and the run's wall
time. Each summary names its source file and that file's sha256, so it stays tied to the private original.

Usage:
  python scripts/summarize_server_logs.py LOG [LOG ...]   # writes <log stem>.summary.json next to each LOG
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

_TIMING = re.compile(
    r"task (?P<task>\d+) \|\s+(?P<kind>prompt eval|eval|total) time =\s+(?P<ms>[\d.]+) ms /\s+(?P<tok>\d+) tokens")
_RELEASE = re.compile(r"task (?P<task>\d+) \| stop processing: n_tokens = \d+, truncated = (?P<trunc>\d+)")
_STAMP = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) ")
_SETTINGS = {
    "model_file": re.compile(r"load_model: loading model '([^']+)'"),
    "n_slots": re.compile(r"n_slots = (\d+)"),
    "n_ctx_slot": re.compile(r"n_ctx_slot = (\d+)"),
    "n_threads": re.compile(r"threadpool init, n_threads = (\d+)"),
}
_KINDS = {"prompt eval": "prompt_processing", "eval": "generation", "total": "total"}
P95 = 0.95


def describe(values: list[float]) -> dict:
    """Mean, median, p95 (linear interpolation between order statistics), min and max."""
    ordered = sorted(values)
    pos = (len(ordered) - 1) * P95
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    p95 = ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)
    return {"mean": round(statistics.fmean(ordered), 3), "median": round(statistics.median(ordered), 3),
            "p95": round(p95, 3), "min": round(ordered[0], 3), "max": round(ordered[-1], 3)}


def _wall_seconds(stamp: re.Match) -> float:
    minutes, seconds, ms, us = (int(g) for g in stamp.groups())
    return minutes * 60 + seconds + ms / 1e3 + us / 1e6


def summarize(path: Path) -> dict:
    raw = path.read_bytes()
    per_task: dict[str, dict[str, tuple[float, int]]] = {}
    settings: dict[str, str | int] = {}
    truncated = 0
    last_stamp = None
    for line in raw.decode("utf-8").splitlines():
        stamp = _STAMP.match(line)
        if stamp:
            last_stamp = stamp
        if m := _TIMING.search(line):
            fields = per_task.setdefault(m["task"], {})
            if m["kind"] in fields:
                raise ValueError(f"{path.name}: task {m['task']} has two '{m['kind']} time' lines")
            fields[m["kind"]] = (float(m["ms"]), int(m["tok"]))
        elif m := _RELEASE.search(line):
            truncated += int(m["trunc"]) > 0
        for key, pattern in _SETTINGS.items():
            if key not in settings and (s := pattern.search(line)):
                settings[key] = s[1] if key == "model_file" else int(s[1])
    if not per_task:
        raise ValueError(f"{path.name}: no request timings found")
    incomplete = [t for t, f in per_task.items() if len(f) != len(_KINDS)]
    if incomplete:
        raise ValueError(f"{path.name}: {len(incomplete)} requests lack a prompt eval, eval or total time line")
    tasks = list(per_task.values())
    timings = {name: {"ms": describe([t[kind][0] for t in tasks]), "tokens": describe([t[kind][1] for t in tasks])}
               for kind, name in _KINDS.items()}
    return {
        "source": {"file": path.name, "sha256": hashlib.sha256(raw).hexdigest()},
        "note": "Aggregate-only summary of a llama-server log; the per-request lines are kept private.",
        "requests": len(tasks),
        "truncated_requests": truncated,
        "server": settings,
        "wall_time_s": round(_wall_seconds(last_stamp), 3) if last_stamp else None,
        "timings": timings,
    }


def summary_path(log: Path) -> Path:
    return log.with_name(f"{log.stem}.summary.json")


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    for arg in argv:
        log = Path(arg)
        out = summary_path(log)
        out.write_text(json.dumps(summarize(log), indent=2, ensure_ascii=False) + "\n")
        print(f"{log.name} -> {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
