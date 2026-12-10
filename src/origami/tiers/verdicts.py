"""Pre-registered verdicts for E01 per tier and E19 (pure functions over measured numbers)."""

from __future__ import annotations

from origami.ffn.report import wilson
from origami.tiers.plan import PRIMARY

PPL_RATIO_MAX = 1.05  # docs/success-criteria.md, Gate 2 WikiText-2 check


def loop_count(records: list[dict]) -> int:
    """Conversation items whose output fails the scorer's ``no_loop`` check."""
    return sum(not r["score"]["checks"]["no_loop"] for r in records)


def no_harm(arm_pass_rate: float, base_pass_rate: float, n: int) -> bool:
    """E19-3: the penalty arm's conversation pass rate is >= the no-penalty Wilson 95 % lower bound."""
    return arm_pass_rate >= wilson(base_pass_rate, n)[0]


def e19(base: dict, arms: dict[str, dict], min_loops: int, kill_removal: float) -> dict:
    """Loop removal per arm and the kill-test call.

    ``base`` and each arm: {"n", "pass_rate", "loops"}. The best arm is the one with the fewest loops among
    arms that pass no-harm (fewest loops overall when none does). Verdict "removed" when that arm passes
    no-harm and removes >= ``kill_removal`` of the baseline loops; "not_removed" otherwise; "not_testable"
    with fewer than ``min_loops`` baseline loops.
    """
    per_arm = {}
    for name, a in arms.items():
        removal = None if base["loops"] == 0 else 1 - a["loops"] / base["loops"]
        per_arm[name] = {**a, "removal": removal, "no_harm": no_harm(a["pass_rate"], base["pass_rate"], base["n"])}
    harmless = [k for k, v in per_arm.items() if v["no_harm"]]
    best = min(harmless or list(per_arm), key=lambda k: per_arm[k]["loops"])
    if base["loops"] < min_loops:
        verdict = "not_testable"
    elif per_arm[best]["no_harm"] and per_arm[best]["removal"] >= kill_removal:
        verdict = "removed"
    else:
        verdict = "not_removed"
    return {"base": base, "arms": per_arm, "best_arm": best, "verdict": verdict}


def better(lower: dict, higher: dict) -> int:
    """Number of own-eval categories where the lower tier's rate is below the higher tier's Wilson lower bound."""
    count = 0
    for cat, metric in PRIMARY.items():
        lo_bound = wilson(higher[cat][metric], higher[cat]["n"])[0]
        count += lower[cat][metric] < lo_bound
    return count


def scaling(picks: list[tuple[str, dict]]) -> dict:
    """E01-S: each higher tier's pick beats the previous distinct pick in >= 2 of 3 categories.

    ``picks``: [(model key, own-eval summary)] in tier order; repeated keys are compared once.
    """
    distinct: list[tuple[str, dict]] = []
    for key, summary in picks:
        if not distinct or distinct[-1][0] != key:
            distinct.append((key, summary))
    pairs = [{"lower": a, "higher": b, "categories_better": better(sa, sb)}
             for (a, sa), (b, sb) in zip(distinct, distinct[1:])]
    if not pairs:
        return {"pairs": [], "verdict": "not_testable"}
    return {"pairs": pairs, "verdict": "pass" if all(p["categories_better"] >= 2 for p in pairs) else "fail"}


def ppl_within(ratio: float) -> bool:
    return ratio <= PPL_RATIO_MAX
