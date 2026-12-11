"""E01 per tier + E19: budgets, picks, verdicts, server-output conversion, config (no model runs)."""

from __future__ import annotations

import json

import pytest

from origami.paths import EVALS_DIR
from origami.tiers import plan, report, serve, verdicts

GIB = plan.GIB


def _summary(conv: float, ext: float, tool: float, n: int = 200) -> dict:
    return {"conversation": {"pass_rate": conv, "n": n}, "extraction": {"exact_rate": ext, "n": n},
            "tool_calling": {"exact_rate": tool, "n": n}}


def test_budget_is_headroom_fraction_of_tier_ram():
    assert plan.budget_bytes(1, 0.6) == int(0.6 * GIB)
    assert plan.budget_bytes(8, 0.6) == int(4.8 * GIB)


@pytest.mark.parametrize("gib,frac", [(0, 0.6), (1, 0), (1, 1.5)])
def test_budget_rejects_bad_inputs(gib, frac):
    with pytest.raises(ValueError):
        plan.budget_bytes(gib, frac)


def test_fit_boundary_is_inclusive():
    b = plan.budget_bytes(2, 0.6)
    assert plan.fits(b, 2, 0.6)
    assert not plan.fits(b + 1, 2, 0.6)


def test_smallest_fit_orders_tiers_by_ram_not_by_name():
    tiers = {"T8": 8, "T1": 1, "T4": 4, "T2": 2}
    assert plan.smallest_fit(int(0.5 * GIB), tiers, 0.6) == "T1"
    assert plan.smallest_fit(int(1.0 * GIB), tiers, 0.6) == "T2"
    assert plan.smallest_fit(int(3.0 * GIB), tiers, 0.6) == "T8"
    assert plan.smallest_fit(int(5.0 * GIB), tiers, 0.6) is None


def test_pick_takes_best_own_mean_among_fitting_models_then_public():
    rows = {
        "small": {"max_rss_bytes": int(0.4 * GIB), "own_mean": 0.3, "public_avg": 0.5},
        "mid": {"max_rss_bytes": int(1.0 * GIB), "own_mean": 0.6, "public_avg": 0.5},
        "mid_tie": {"max_rss_bytes": int(1.1 * GIB), "own_mean": 0.6, "public_avg": 0.6},
        "big": {"max_rss_bytes": int(4.0 * GIB), "own_mean": 0.9, "public_avg": 0.9},
    }
    assert plan.pick(1, 0.6, rows) == "small"
    assert plan.pick(2, 0.6, rows) == "mid_tie"
    assert plan.pick(8, 0.6, rows) == "big"
    assert plan.pick(0.25, 0.6, rows) is None


def test_own_eval_mean_uses_the_three_primary_rates():
    assert plan.own_eval_mean(_summary(0.3, 0.6, 0.9)) == pytest.approx(0.6)


def test_ttft_is_prefill_plus_one_decode_step():
    assert plan.ttft_seconds(512, 1024.0, 50.0) == pytest.approx(0.5 + 0.02)
    with pytest.raises(ValueError):
        plan.ttft_seconds(512, 0.0, 50.0)


def test_config_full_and_quick_profiles():
    full = plan.load_config()
    keys = [c.key for c in full["candidates"]]
    assert len(keys) >= 3 and len({c.family for c in full["candidates"]}) >= 2
    assert all(len(c.revision) == 40 for c in full["candidates"])
    assert set(full["predicted_picks"]) == set(full["tiers"])
    assert set(full["predicted_picks"].values()) <= set(keys)
    assert set(full["predicted_ppl_within"]) <= set(keys)
    assert full["settings"]["eval_set"] == "eval_v2" and full["settings"]["eval_limit"] == 0
    assert full["settings"]["quant_type"] == "Q4_K_M"
    assert full["e19"]["dry"]["dry_penalty_last_n"] >= 0
    quick = plan.load_config(quick=True)
    assert [c.key for c in quick["candidates"]] == ["qwen3-0.6b"]
    assert quick["settings"]["eval_limit"] == 5 and quick["settings"]["ppl_windows"] == 2


def test_with_thinking_restores_only_non_empty_reasoning():
    assert serve.with_thinking("hi", None) == "hi"
    assert serve.with_thinking("hi", "  \n") == "hi"
    assert serve.with_thinking(None, "x") == "<think>x</think>"
    assert serve.with_thinking("hi", "plan") == "<think>plan</think>hi"


def test_tool_calls_become_scorer_format():
    calls = [{"function": {"name": "get_weather", "arguments": '{"city": "東京"}'}},
             {"function": {"name": "bad", "arguments": "{not json"}}]
    text = serve.tool_calls_to_text("", calls)
    blocks = [json.loads(b.split("</tool_call>")[0]) for b in text.split("<tool_call>")[1:]]
    assert blocks == [{"name": "get_weather", "arguments": {"city": "東京"}}, {"name": "bad", "arguments": "{not json"}]
    assert serve.tool_calls_to_text("plain", None) == "plain"


@pytest.mark.skipif(
    not (EVALS_DIR / "eval_v2" / "conversation.jsonl").is_file(),
    reason="evals/eval_v2 is private and not in the public repo (see evals/README.md)",
)
def test_request_body_applies_arm_over_greedy():
    item_cat = "conversation"
    from origami.evals import prompts
    item = prompts.load_split("eval_v2", item_cat)[0]
    body = serve.request_body(item_cat, item, "eval_v2", {"samplers": ["dry", "top_k"], "dry_multiplier": 0.8})
    assert body["top_k"] == 1 and body["seed"] == 0
    assert body["samplers"] == ["dry", "top_k"] and body["dry_multiplier"] == 0.8
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_no_harm_uses_base_wilson_lower_bound():
    lb = report.wilson(0.5, 200)[0]
    assert verdicts.no_harm(lb, 0.5, 200)
    assert not verdicts.no_harm(lb - 0.01, 0.5, 200)


def test_e19_removed_not_removed_not_testable():
    base = {"n": 200, "pass_rate": 0.5, "loops": 20}
    arms = {"repeat": {"n": 200, "pass_rate": 0.49, "loops": 2}, "dry": {"n": 200, "pass_rate": 0.2, "loops": 0}}
    r = verdicts.e19(base, arms, 5, 0.8)
    assert r["best_arm"] == "repeat" and r["verdict"] == "removed"  # dry removes more but harms
    assert r["arms"]["repeat"]["removal"] == pytest.approx(0.9)
    weak = {"repeat": {"n": 200, "pass_rate": 0.5, "loops": 10}}
    assert verdicts.e19(base, weak, 5, 0.8)["verdict"] == "not_removed"
    all_harm = {"dry": {"n": 200, "pass_rate": 0.1, "loops": 0}}
    assert verdicts.e19(base, all_harm, 5, 0.8)["verdict"] == "not_removed"
    few = {"n": 200, "pass_rate": 0.5, "loops": 4}
    assert verdicts.e19(few, arms, 5, 0.8)["verdict"] == "not_testable"
    zero = {"n": 200, "pass_rate": 0.5, "loops": 0}
    assert verdicts.e19(zero, arms, 5, 0.8)["arms"]["repeat"]["removal"] is None


def test_loop_count_reads_no_loop_check():
    recs = [{"score": {"checks": {"no_loop": ok}}} for ok in (True, False, False)]
    assert verdicts.loop_count(recs) == 2


def test_scaling_needs_two_of_three_categories_per_distinct_pair():
    lo, hi, top = _summary(0.2, 0.2, 0.2), _summary(0.5, 0.5, 0.2), _summary(0.5, 0.8, 0.8)
    assert verdicts.better(lo, hi) == 2
    r = verdicts.scaling([("a", lo), ("b", hi), ("b", hi), ("c", top)])
    assert [p["categories_better"] for p in r["pairs"]] == [2, 2] and r["verdict"] == "pass"
    assert verdicts.scaling([("a", lo), ("b", _summary(0.25, 0.2, 0.9))])["verdict"] == "fail"
    assert verdicts.scaling([("a", lo), ("a", lo)])["verdict"] == "not_testable"


def test_ppl_within_matches_gate_2_threshold():
    assert verdicts.ppl_within(1.05) and not verdicts.ppl_within(1.0501)


def test_conv_loops_from_no_loop_rate():
    s = {"conversation": {"n": 200, "pass_rate": 0.4, "check_rates": {"no_loop": 0.935}}}
    assert report._conv(s) == {"n": 200, "pass_rate": 0.4, "loops": 13}
