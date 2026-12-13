"""Arm I (Q4) and the 78-item own-eval counts shared with Q5: pure functions, no I/O beyond reading records.

Registered in ``docs/experiment-log.md`` ("Q4" arm I line and "Arm I pre-registration addendum"). The counting rules
reproduce the committed records: own = conversation ``pass`` + extraction ``exact`` + tool ``exact`` (arm A 35,
arm B 49, T 36, E01 33); tool calls on the call-expected items = ``decision_ok`` (exactly one call) on the tool items
whose expected call is not null (T 7, E01 6, original 16).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from origami.paths import EVALS_DIR

N_ITEMS = 78
N_CALL_EXPECTED = 24

# Registered thresholds (log 841); point values compared as written.
OWN_PASS = 41  # own >= 41/78
PPL_PASS = 18.62  # llama-perplexity <= 18.62
OWN_FAIL = 36  # own <= 36/78

PPL_RE = re.compile(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)")


def own_count(records: list[dict]) -> int:
    """Items right on the 78-item eval: conversation ``pass``, extraction and tool ``exact``."""
    if len(records) != N_ITEMS or len({r["id"] for r in records}) != N_ITEMS:
        raise ValueError(f"expected {N_ITEMS} distinct items, got {len(records)}")
    return sum(bool(r["score"]["pass" if r["category"] == "conversation" else "exact"]) for r in records)


def expected_calls(path: Path = EVALS_DIR / "eval" / "tool_calling.jsonl") -> dict[str, dict | None]:
    return {item["id"]: item["expected"] for item in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def tool_calls(records: list[dict], expected: dict[str, dict | None]) -> dict:
    """Calls made on the call-expected items (``decision_ok``: exactly one call) and the no-call items whose decision was wrong (a call made, or unparsable output)."""
    tools = [r for r in records if r["category"] == "tool_calling"]
    if sorted(r["id"] for r in tools) != sorted(expected):
        raise ValueError("tool records do not match the eval's tool items")
    call = [r for r in tools if expected[r["id"]] is not None]
    no_call = [r for r in tools if expected[r["id"]] is None]
    if len(call) != N_CALL_EXPECTED:
        raise ValueError(f"expected {N_CALL_EXPECTED} call-expected items, got {len(call)}")
    return {"call_expected_n": len(call), "calls_made_on_call_expected": sum(r["score"]["decision_ok"] for r in call),
            "no_call_n": len(no_call), "no_call_decision_wrong": sum(not r["score"]["decision_ok"] for r in no_call)}


def parse_ppl(output: str) -> tuple[float, float]:
    m = PPL_RE.search(output)
    if not m:
        raise ValueError("llama-perplexity printed no final estimate")
    return float(m.group(1)), float(m.group(2))


def verdict(own: int, ppl: float) -> str:
    """PASS: own >= 41 and PPL <= 18.62. FAIL: own <= 36. Anything else: INCONCLUSIVE (eval v2, descriptive)."""
    if own <= OWN_FAIL:
        return "FAIL"
    if own >= OWN_PASS and ppl <= PPL_PASS:
        return "PASS"
    return "INCONCLUSIVE"
