"""Q8 statistics (Q8 pre-registration, "R16 endpoints", "Reported only", "Step 0"): paired intervals and
verdicts, the wall-time ratio interval, conditional rates with n/a, server-time aggregates, the step 0 split.
"""

from __future__ import annotations

import hashlib
import math
import statistics
from fractions import Fraction
from pathlib import Path

from origami import paired
from origami.evals import scoring

MARGIN = Fraction(5, 100)
RATIO_BAR = 0.2
Z = 1.96  # the registered ratio interval uses 1.96
NA = "n/a (0/0)"


def rate(k: int, n: int) -> dict:
    """numerator / denominator; a zero denominator is "n/a (0/0)": no value, nothing imputed."""
    return {"k": k, "n": n, "value": k / n if n else NA}


def paired_endpoint(gen_ok: list[bool], pick_ok: list[bool], report_only: bool = False) -> dict:
    """d = rate(generation) - rate(pick), Newcombe 95 % and exact McNemar p; PASS: upper <= 5 pp,
    FAIL: lower > 5 pp, else INCONCLUSIVE."""
    t = paired.table(gen_ok, pick_ok)
    if t.n == 0:
        return {"generation": rate(0, 0), "pick": rate(0, 0), "d": NA, "verdict": NA, "report_only": report_only}
    lo, hi = paired.newcombe_paired(t)
    fail, passed = paired.newcombe_vs_margin(t, MARGIN)
    verdict = "FAIL" if fail else "PASS" if passed else "INCONCLUSIVE"
    return {"generation": rate(t.orig_k, t.n), "pick": rate(t.cand_k, t.n), "d": float(t.drop), "lo": lo, "hi": hi,
            "mcnemar_p": paired.mcnemar_exact(t), "table": [t.both, t.orig_only, t.cand_only, t.neither],
            "verdict": verdict, "report_only": report_only}


def ratio_endpoint(t_gen: dict[str, tuple[float, float]], t_pick: dict[str, tuple[float, float]]) -> dict:
    """Per item r = mean(pick times) / mean(generation times) over the two sessions; geometric-mean ratio with
    95 % interval exp(mean ln r +- 1.96 sd(ln r) / sqrt(n)), sd with ddof 1. PASS: upper <= 0.2; FAIL: lower > 0.2.
    """
    if set(t_gen) != set(t_pick):
        raise ValueError("timing items differ between methods")
    ln_r = [math.log(statistics.fmean(t_pick[i]) / statistics.fmean(t_gen[i])) for i in sorted(t_gen)]
    n = len(ln_r)
    m, sd = statistics.fmean(ln_r), statistics.stdev(ln_r)
    half = Z * sd / math.sqrt(n)
    lo, hi = math.exp(m - half), math.exp(m + half)
    verdict = "PASS" if hi <= RATIO_BAR else "FAIL" if lo > RATIO_BAR else "INCONCLUSIVE"
    return {"n": n, "geomean": math.exp(m), "lo": lo, "hi": hi, "sd_ln_r": sd, "verdict": verdict}


def arm_verdict(verdicts: list[str]) -> str:
    """PASS when all three endpoints PASS; FAIL when any FAILs; INCONCLUSIVE otherwise."""
    if any(v == "FAIL" for v in verdicts):
        return "FAIL"
    return "PASS" if verdicts and all(v == "PASS" for v in verdicts) else "INCONCLUSIVE"


def conditional_rates(gen: dict[str, dict], pick: dict[str, dict], expected: dict[str, dict | None]) -> dict:
    """Conditional rates on the call items; tool exact on all items. ``gen[id]`` is a generation record with ``output`` and ``score``; ``pick[id]`` a pick
    record with ``choice`` and ``score`` (from ``pick.pick_scores``)."""
    ids = sorted(expected)
    calls = [i for i in ids if expected[i] is not None]
    one_call = [i for i in calls if len(scoring.parse_tool_calls(gen[i]["output"]) or []) == 1]
    picked = [i for i in calls if pick[i]["choice"] is not None]
    gen_named = [i for i in calls if gen[i]["score"]["name_ok"]]
    pick_named = [i for i in calls if pick[i]["score"]["name_ok"]]
    return {
        "name_given_one_call": {"generation": rate(len(gen_named), len(one_call)),
                                "pick": rate(sum(pick[i]["choice"] == expected[i]["name"] for i in picked),
                                             len(picked))},
        "exact_given_right_name": {"generation": rate(sum(gen[i]["score"]["exact"] for i in gen_named), len(gen_named)),
                                   "pick": rate(sum(pick[i]["score"]["exact"] for i in pick_named), len(pick_named))},
        # all items: a no-call item is exact when it gets no call (generation) / the pick is "no call"
        "tool_exact": {"generation": rate(sum(gen[i]["score"]["exact"] for i in ids), len(ids)),
                       "pick": rate(sum(pick[i]["score"]["exact"] for i in ids), len(ids))},
    }


def server_time(gen_ms: dict[str, tuple[float, float]], pick_ms: dict[str, tuple[float, float]]) -> dict:
    """Per item the mean of the two sessions' ``prompt_ms + predicted_ms``; sum, median, ratio of sums
    (pick / generation), "n/a" when the generation sum is 0."""
    g = [statistics.fmean(v) for _, v in sorted(gen_ms.items())]
    p = [statistics.fmean(v) for _, v in sorted(pick_ms.items())]
    return {"generation": {"sum_ms": sum(g), "median_ms": statistics.median(g)},
            "pick": {"sum_ms": sum(p), "median_ms": statistics.median(p)},
            "ratio_of_sums": sum(p) / sum(g) if sum(g) else "n/a"}


def drift(ln_r_by: dict[tuple[int, int], list[float]], ln_r_session: dict[int, list[float]]) -> dict:
    """Descriptive: median ln r per (session, block) and the geometric-mean ratio per session."""
    return {"median_ln_r": {f"s{s}b{b}": statistics.median(v) for (s, b), v in sorted(ln_r_by.items())},
            "geomean_per_session": {f"s{s}": math.exp(statistics.fmean(v)) for s, v in sorted(ln_r_session.items())}}


def notation_summary(keys_by_item: dict[str, list[str]]) -> dict:
    ids = sorted(i for i, k in keys_by_item.items() if k)
    return {"arguments": sum(len(k) for k in keys_by_item.values()), "items": len(ids), "ids": ids}


def r08_summary(items: dict[str, dict], plain_peak: int | None, r08_peak: int | None) -> dict:
    """Without peaks (the /28 set runs without the sampler) the extra RAM is None."""
    repaired = sorted(i for i, r in items.items() if r["repaired"])
    first = [items[i]["first_score"]["exact"] for i in sorted(items)]
    final = [items[i]["final_score"]["exact"] for i in sorted(items)]
    change = paired_endpoint(first, final, report_only=True)  # d = first - final
    return {"repaired": {"count": len(repaired), "ids": repaired}, "retried": sum(r["retried"] for r in items.values()),
            "exact_change": change, "extra_ram_bytes": None if plain_peak is None or r08_peak is None else r08_peak - plain_peak}


# --- step 0 ---

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def step0_split(records: list[dict], expected: dict[str, dict | None]) -> dict:
    """Missed-call split from saved records: on call items, ``decision_ok`` false split into no call, more than
    one call and parse failure; name given a call; exact given the right name; no-call items right."""
    tools = {r["id"]: r for r in records if r["category"] == "tool_calling"}
    if sorted(tools) != sorted(expected):
        raise ValueError("tool records do not match the eval's tool items")
    calls = [i for i in sorted(expected) if expected[i] is not None]
    no_calls = [i for i in sorted(expected) if expected[i] is None]
    split = {"no_call": 0, "more_than_one": 0, "parse_failure": 0}
    for i in calls:
        if tools[i]["score"]["decision_ok"]:
            continue
        parsed = scoring.parse_tool_calls(tools[i]["output"])
        split["parse_failure" if parsed is None else "no_call" if not parsed else "more_than_one"] += 1
    made = [i for i in calls if tools[i]["score"]["decision_ok"]]
    named = [i for i in calls if tools[i]["score"]["name_ok"]]
    return {"call_items": len(calls), "missed": split,
            "name_given_call": rate(len(named), len(made)),
            "exact_given_name": rate(sum(tools[i]["score"]["exact"] for i in named), len(named)),
            "no_call_right": rate(sum(tools[i]["score"]["decision_ok"] for i in no_calls), len(no_calls))}
