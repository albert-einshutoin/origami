"""Spread statistics and the pre-declared H2 decision rule (docs/experiment-log.md, H2b)."""

from __future__ import annotations

import statistics

CONFIRMED, REJECTED, INCONCLUSIVE = "confirmed", "rejected", "inconclusive"


def spread(values: list[float]) -> dict[str, float]:
    q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return {
        "n": len(values),
        "median": statistics.median(values),
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "min": min(values),
        "max": max(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def is_stable(values: list[float], tol: float) -> bool:
    """Median of the first half of the runs is within ``tol`` of the median of all runs."""
    first = statistics.median(values[: max(1, len(values) // 2)])
    full = statistics.median(values)
    return abs(first - full) <= tol * full


def verdict(fp32: list[float], bf16: list[float], min_ratio_change: float, stability_tol: float) -> dict:
    """H2 ("bf16 is slower than fp32 on CPU") for one prompt length, from end-to-end seconds.

    confirmed:    bf16 median > fp32 median by more than min_ratio_change AND bf16 Q1 > fp32 Q3
    rejected:     bf16 median < fp32 median by more than min_ratio_change AND bf16 Q3 < fp32 Q1
    inconclusive: anything else, or either cell fails the stability check
    """
    a, b = spread(fp32), spread(bf16)
    ratio = b["median"] / a["median"]
    stable = is_stable(fp32, stability_tol) and is_stable(bf16, stability_tol)
    if stable and ratio > 1 + min_ratio_change and b["q1"] > a["q3"]:
        result = CONFIRMED
    elif stable and ratio < 1 - min_ratio_change and b["q3"] < a["q1"]:
        result = REJECTED
    else:
        result = INCONCLUSIVE
    return {"verdict": result, "ratio_bf16_over_fp32": ratio, "stable": stable}


def overall(per_length: dict[int, str]) -> str:
    """Single H2 verdict: confirmed/rejected only if every length agrees."""
    values = set(per_length.values())
    if values == {CONFIRMED}:
        return CONFIRMED
    if values == {REJECTED}:
        return REJECTED
    if values == {INCONCLUSIVE}:
        return INCONCLUSIVE
    return "length-dependent (" + ", ".join(f"{k}: {v}" for k, v in sorted(per_length.items())) + ")"
