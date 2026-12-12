"""One baseline row (device, dtype) in a fresh process: load -> perf -> eval.

Running each row in its own process keeps load time, RSS and the kernel's
lifetime peak footprint attributable to that row alone.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from origami import memory
from origami.evals import runner
from origami.modeling import load, seed_all
from origami.perf import bench_case


def run_row(device: str, dtype: str, profile: dict) -> tuple[dict, list[dict]]:
    seed_all(profile["seed"])
    load_avg_start = os.getloadavg()
    before = memory.MemorySnapshot.now()
    loaded = load(device, dtype)
    after = memory.MemorySnapshot.now()
    cases = [
        bench_case(loaded, p, profile["output_tokens"], profile["warmup"], profile["repeats"])
        for p in profile["prompt_tokens"]
    ]
    row = {
        "device": device,
        "dtype": dtype,
        "load_s": loaded.load_seconds,
        "rss_before_load_bytes": before.rss,
        "rss_after_load_bytes": after.rss,
        "footprint_after_load_bytes": after.footprint,
        "perf": cases,
        # Kernel-tracked peaks over load + perf (read before eval starts).
        "peak_footprint_bytes": memory.lifetime_peak_footprint_bytes(),
        "peak_rss_bytes": memory.max_rss_bytes(),
        # Other processes share this machine; 1/5/15-min load averages give context for spread.
        "load_avg_start": load_avg_start,
        "load_avg_after_perf": os.getloadavg(),
    }
    seed_all(profile["seed"])
    summary, records = runner.run(loaded, limit=profile["eval_limit"] or None, eval_set=profile.get("eval_set", "eval"))
    row["eval"] = summary
    return row, records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True)
    parser.add_argument("--dtype", required=True)
    parser.add_argument("--profile-json", required=True, help="profile section as JSON")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    row, records = run_row(args.device, args.dtype, json.loads(args.profile_json))
    args.out.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(args.outputs, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
