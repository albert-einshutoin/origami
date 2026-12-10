"""Quiet-machine gate and background load monitor for timing runs.

``wait_until_quiet`` samples every process's CPU for a short window and refuses
to start while a heavy job is running (re-checking on an interval, then giving
up). ``python -m origami.quiet --out LOG --exclude PID`` runs as a separate
process during a benchmark and appends one JSON line per sample: load average,
total CPU %, and the busiest processes other than the benchmark's own.

Never kills anything. A process named like a known competitor (HEAVY_NAME) is
heavy at >= 10 % wherever its binary lives, system paths included; the >= 50 %
any-process rule skips binaries under the OS paths below (system daemons are
recorded but do not block a run: they are outside our control).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import psutil

# Workloads known to compete for CPU on this machine (by process name).
HEAVY_NAME = re.compile(r"servo-render|rendersift|ollama|mlx|llama|python|torch", re.I)
HEAVY_NAME_MIN_CPU = 10.0     # % of one core, averaged over the sample window
HEAVY_ANY_MIN_CPU = 50.0      # any non-system process at or above this is heavy
SYSTEM_PREFIXES = ("/System/", "/usr/libexec/", "/usr/sbin/", "/sbin/", "/usr/bin/", "/Library/Apple/")
TOP_N = 5


@dataclass(frozen=True)
class ProcLoad:
    pid: int
    name: str
    exe: str
    cpu: float

    @property
    def is_system(self) -> bool:
        return self.exe.startswith(SYSTEM_PREFIXES)

    def as_dict(self) -> dict:
        return {"pid": self.pid, "name": self.name, "cpu": round(self.cpu, 1), "system": self.is_system}


def _info(proc: psutil.Process) -> tuple[str, str]:
    try:
        return proc.name(), proc.exe() or ""
    except (psutil.Error, OSError):
        return "?", ""


class ProcSampler:
    """Per-process CPU % between consecutive calls to ``sample``."""

    def __init__(self, exclude: set[int]) -> None:
        self.exclude = exclude
        self._procs: dict[int, psutil.Process] = {}
        self.sample()

    def sample(self) -> list[ProcLoad]:
        loads = []
        seen = set()
        for proc in psutil.process_iter():
            pid = proc.pid
            seen.add(pid)
            if pid in self.exclude or pid == os.getpid():
                continue
            known = self._procs.setdefault(pid, proc)
            try:
                cpu = known.cpu_percent(None)
            except (psutil.Error, OSError):
                continue
            if cpu > 0:
                name, exe = _info(known)
                loads.append(ProcLoad(pid, name, exe, cpu))
        self._procs = {pid: p for pid, p in self._procs.items() if pid in seen}
        return sorted(loads, key=lambda p: p.cpu, reverse=True)


def heavy_jobs(loads: list[ProcLoad]) -> list[ProcLoad]:
    return [
        p for p in loads
        if (HEAVY_NAME.search(p.name) and p.cpu >= HEAVY_NAME_MIN_CPU)
        or (not p.is_system and p.cpu >= HEAVY_ANY_MIN_CPU)
    ]


def snapshot(window_s: float, exclude: set[int]) -> list[ProcLoad]:
    sampler = ProcSampler(exclude)
    time.sleep(window_s)
    return sampler.sample()


def wait_until_quiet(exclude: set[int], window_s: float, recheck_s: float, give_up_s: float, log) -> dict:
    """Blocks until no heavy job is seen; returns the check record or exits after give_up_s."""
    start = time.time()
    checks = []
    while True:
        loads = snapshot(window_s, exclude)
        heavy = heavy_jobs(loads)
        record = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "load_avg": os.getloadavg(),
            "heavy": [p.as_dict() for p in heavy],
            "top": [p.as_dict() for p in loads[:TOP_N]],
        }
        checks.append(record)
        log(f"[quiet-check] {record['time']} load {record['load_avg']} heavy={record['heavy']} top={record['top']}")
        if not heavy:
            return {"waited_s": time.time() - start, "checks": checks}
        if time.time() - start + recheck_s > give_up_s:
            sys.exit(f"machine not quiet after {give_up_s / 60:.0f} min; still running: {record['heavy']}")
        time.sleep(recheck_s)


def monitor(out: Path, exclude: set[int], interval_s: float) -> None:
    sampler = ProcSampler(exclude)
    psutil.cpu_percent(None)
    with open(out, "a", encoding="utf-8") as fh:
        while True:
            time.sleep(interval_s)
            loads = sampler.sample()
            fh.write(json.dumps({
                "t": time.time(),
                "load_avg": os.getloadavg(),
                "cpu_total": psutil.cpu_percent(None),
                "top": [p.as_dict() for p in loads[:TOP_N]],
                "heavy": [p.as_dict() for p in heavy_jobs(loads)],
            }) + "\n")
            fh.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude", type=int, action="append", default=[], help="PID to leave out (the benchmark)")
    parser.add_argument("--interval", type=float, default=5.0)
    args = parser.parse_args()
    monitor(args.out, set(args.exclude), args.interval)


if __name__ == "__main__":
    main()
