"""Re-score saved eval outputs with the current scorer, without running the model.

Reads ``<results>/eval_outputs/*.jsonl`` (the per-item records written by a
baseline run), scores each ``output`` again, and compares with the score stored
in the record. Prints a before/after table per config and category plus every
item id whose score changed. ``--write`` also writes ``rescore.md``/``.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from origami.evals import prompts, runner
from origami.paths import RESULTS_DIR, rel

HEADLINE = {"conversation": "pass_rate", "extraction": "exact_rate", "tool_calling": "exact_rate"}


def _items() -> dict[str, dict]:
    return {item["id"]: item for c in prompts.CATEGORIES for item in prompts.load_split("eval", c)}


def rescore_file(path: Path, items: dict[str, dict]) -> dict:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_cat: dict[str, dict[str, list]] = {}
    changed = []
    for rec in records:
        cat = rec["category"]
        new = runner.score(cat, items[rec["id"]], rec["output"], rec["finished"])
        slot = by_cat.setdefault(cat, {"old": [], "new": []})
        slot["old"].append(rec["score"])
        slot["new"].append(new)
        if new != rec["score"]:
            changed.append({"id": rec["id"], "category": cat, "old": rec["score"], "new": new})
    summary = {}
    for cat, slot in by_cat.items():
        old, new = runner.aggregate(cat, slot["old"]), runner.aggregate(cat, slot["new"])
        summary[cat] = {"old": old, "new": new}
    return {"file": rel(path), "n": len(records), "categories": summary, "changed": changed}


def _fmt(x: object) -> str:
    return f"{100 * x:.1f}%" if isinstance(x, float) else str(x)


def render(results: dict[str, dict]) -> str:
    lines = ["| config | category | metric | before | after |", "|---|---|---|---:|---:|"]
    for config, res in results.items():
        for cat, s in res["categories"].items():
            for metric, old in s["old"].items():
                if metric in ("n", "check_rates"):
                    continue
                lines.append(f"| {config} | {cat} | {metric} | {_fmt(old)} | {_fmt(s['new'][metric])} |")
    lines.append("")
    for config, res in results.items():
        ids = ", ".join(c["id"] for c in res["changed"]) or "none"
        lines.append(f"* {config}: {res['n']} items re-scored; items whose score changed: {ids}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR, help="dir holding eval_outputs/")
    parser.add_argument("--write", action="store_true", help="also write rescore.md and rescore.json there")
    args = parser.parse_args()
    files = sorted((args.results / "eval_outputs").glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no eval outputs under {args.results / 'eval_outputs'}")
    items = _items()
    results = {f.stem: rescore_file(f, items) for f in files}
    text = render(results)
    print(text, end="")
    if args.write:
        (args.results / "rescore.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.results / "rescore.md").write_text("# Re-score of saved eval outputs\n\n" + text, encoding="utf-8")


if __name__ == "__main__":
    main()
