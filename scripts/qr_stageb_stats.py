"""A QR candidate: stage B paired statistics and the combined Gate 2 verdict against the original BF16.

Usage: ``python scripts/qr_stageb_stats.py CAND`` (reads results/qr/qwen3-0.6b/{bf16,CAND}/stageB and
CAND/own/own_stats.json from ``scripts/qr_stats.py``; writes CAND/stageB/stageB_stats.json). Rules as registered in
docs/experiment-log.md, "Stage B public set" and success-criteria.md "Prospective procedure":
- six-task mean drop (sum of per-task s^2/n over 36; ddof1 registered, ddof0 reported) against 1.0 pt;
- per-task rule only where the paired 95 % half-width is below 2.0 pts; elsewhere a lower bound above 2.0 is a flag;
- PPL: per-window mean token NLL over the 40 windows, paired over windows, against ln 1.05;
- inputs: each task must be the registered full task (doc_id 0..N-1) and the PPL windows the registered 40;
- own eval: the three category verdicts from own_stats.json.
A confirmed PASS needs every endpoint to PASS; any FAIL is a FAIL; otherwise INCONCLUSIVE. Public boundaries are
compared exactly (Fractions); PPL bounds are floats because the NLLs are.
"""
import json
import math
import sys
from fractions import Fraction

sys.path.insert(0, "src")
from origami import paired  # noqa: E402

OUT = "results/qr/qwen3-0.6b"
TASKS = ["arc_easy", "arc_challenge", "hellaswag", "piqa", "winogrande", "jmmlu"]
# The registered full tasks ("Stage B public set"): every item of the pinned test/validation split. lm-eval's doc_id
# is the 0-based index into that split, so the expected ID set is 0..N-1 (matches BF16's n_samples_total).
FULL_TASK_N = {"arc_easy": 2376, "arc_challenge": 1172, "hellaswag": 10042, "piqa": 1838, "winogrande": 1267,
               "jmmlu": 7536}
MEAN_MARGIN = Fraction(1, 100)  # 1.0 pt
TASK_MARGIN = Fraction(2, 100)  # 2.0 pts
PPL_MARGIN = math.log(1.05)
N_WINDOWS = 40
PPL_CONTEXT = PPL_STRIDE = 2048
# Q0's windows (origami.public.wikitext.windows, context 2,048, stride 2,048, first 40), no BOS: each window scores
# every token but its first, 2,047 tokens. As (begin, end, n).
PPL_WINDOW_SET = [(i * PPL_STRIDE, i * PPL_STRIDE + PPL_CONTEXT, PPL_CONTEXT - 1) for i in range(N_WINDOWS)]
OWN_CATEGORIES = ("conversation", "extraction", "tool_calling")
VERDICTS = {"PASS", "FAIL", "INCONCLUSIVE"}


def verdict(fail: bool, ok: bool) -> str:
    return "FAIL" if fail else ("PASS" if ok else "INCONCLUSIVE")


def combine(parts: dict) -> str:
    """Gate 2 combination over every registered part; an incomplete or malformed set gives no verdict."""
    need = {"mean", "ppl", *(f"own:{c}" for c in OWN_CATEGORIES)}
    missing = sorted(need - set(parts))
    bad = sorted(k for k, v in parts.items() if v not in VERDICTS)
    if missing or bad:
        raise SystemExit(f"stage B parts missing {missing} or malformed {bad}; no verdict written")
    verdicts = list(parts.values())
    return "FAIL" if "FAIL" in verdicts else ("PASS" if all(v == "PASS" for v in verdicts) else "INCONCLUSIVE")


def load_json(path: str) -> dict:
    try:
        data = json.load(open(path))
    except (OSError, ValueError) as e:
        raise SystemExit(f"{path}: missing or malformed ({e}); no verdict written")
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: malformed (not a JSON object); no verdict written")
    return data


def valid_acc(acc) -> bool:
    """A per-item score is 0 or 1 (JSON number or boolean); null, strings, NaN or other numbers are malformed."""
    return type(acc) in (bool, int, float) and acc in (0, 1)


def samples(model: str, task: str) -> dict:
    path = f"{OUT}/{model}/stageB/samples/{task}.jsonl"
    try:
        rows = [json.loads(line) for line in open(path) if line.strip()]
        out = {r["doc_id"]: r["acc"] == 1.0 for r in rows}
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(f"{path}: missing or malformed ({e!r}); no verdict written")
    bad = [r["doc_id"] for r in rows if not valid_acc(r["acc"])]
    if bad:
        raise SystemExit(f"{path}: acc must be 0 or 1 (or false/true) on every item; {len(bad)} malformed, first "
                         f"doc_id {bad[0]}; no verdict written")
    if len(out) != len(rows):
        raise SystemExit(f"{path}: duplicate doc_id; no verdict written")
    if sorted(out) != list(range(FULL_TASK_N[task])):
        raise SystemExit(f"{path}: not the registered full task ({len(out)} items, need doc_id "
                         f"0..{FULL_TASK_N[task] - 1}); no verdict written")
    return out


def task_stats(tb: paired.Table) -> dict:
    var = paired.exact_drop_variance(tb, 1)
    lo, hi = paired.mean_drop_interval(float(var), float(tb.drop))
    qualifies = paired.Z95_EXACT ** 2 * var < TASK_MARGIN ** 2  # half-width < 2.0 pts, exactly
    lo_above = paired.lower_bound_above(tb.drop, var, TASK_MARGIN)
    within = paired.upper_bound_within(tb.drop, var, TASK_MARGIN)
    return {"n": tb.n, "orig_k": tb.orig_k, "cand_k": tb.cand_k, "both": tb.both, "orig_only": tb.orig_only,
            "cand_only": tb.cand_only, "neither": tb.neither, "drop": str(tb.drop), "drop_pts": 100 * float(tb.drop),
            "lo_pts": 100 * lo, "hi_pts": 100 * hi, "half_width_pts": 100 * (hi - lo) / 2,
            "mcnemar_p": paired.mcnemar_exact(tb), "per_task_rule_applies": qualifies,
            "per_task_verdict": verdict(lo_above, within) if qualifies else None,
            "flag": (not qualifies) and lo_above}


def public() -> tuple[dict, dict]:
    tables = {}
    for t in TASKS:
        b, c = samples("bf16", t), samples(CAND, t)
        if sorted(b) != sorted(c) or not b:
            raise SystemExit(f"{t}: BF16 and {CAND} items differ ({len(b)} vs {len(c)})")
        ids = sorted(b)
        tables[t] = paired.table([b[i] for i in ids], [c[i] for i in ids])
    tasks = {t: task_stats(tb) for t, tb in tables.items()}
    mean = sum(tb.drop for tb in tables.values()) / len(TASKS)
    mean_out = {"exact_mean_drop": str(mean), "mean_drop_pts": 100 * float(mean)}
    for d in (1, 0):
        var = sum(paired.exact_drop_variance(tb, d) for tb in tables.values()) / 36
        lo, hi = paired.mean_drop_interval(float(var), float(mean))
        mean_out[f"ddof{d}"] = {"lo_pts": 100 * lo, "hi_pts": 100 * hi, "verdict": verdict(
            paired.lower_bound_above(mean, var, MEAN_MARGIN), paired.upper_bound_within(mean, var, MEAN_MARGIN))}
    endpoints = {"mean": mean_out["ddof1"]["verdict"],
                 **{f"task:{t}": s["per_task_verdict"] for t, s in tasks.items() if s["per_task_rule_applies"]}}
    return {"tasks": tasks, "mean": mean_out}, endpoints


def ppl() -> dict:
    b, c = (ppl_windows(m) for m in ("bf16", CAND))
    if [(w["begin"], w["end"], w["n"]) for w in b] != [(w["begin"], w["end"], w["n"]) for w in c]:
        raise SystemExit("PPL windows differ between BF16 and the candidate; no verdict written")
    iv = paired.window_interval([w["nll"] / w["n"] for w in b], [w["nll"] / w["n"] for w in c])
    pooled = (sum(w["nll"] for w in c) - sum(w["nll"] for w in b)) / sum(w["n"] for w in b)
    return {**iv, "margin_ln": PPL_MARGIN, "ratio_lo": math.exp(iv["lo"]), "ratio_hi": math.exp(iv["hi"]),
            "pooled_mean_diff": pooled, "pooled_ppl_ratio": math.exp(pooled),
            "verdict": verdict(iv["lo"] > PPL_MARGIN, iv["hi"] <= PPL_MARGIN)}


def ppl_windows(model: str) -> list:
    path = f"{OUT}/{model}/stageB/ppl.json"
    windows = load_json(path).get("windows")
    ok = isinstance(windows, list) and len(windows) == N_WINDOWS and all(
        isinstance(w, dict) and all(isinstance(w.get(k), (int, float)) for k in ("begin", "end", "n", "nll"))
        and w["n"] > 0 for w in windows)
    if not ok:
        raise SystemExit(f"{path}: PPL part malformed (need {N_WINDOWS} windows with begin, end, n > 0, nll); "
                         "no verdict written")
    if [(w["begin"], w["end"], w["n"]) for w in windows] != PPL_WINDOW_SET:
        raise SystemExit(f"{path}: PPL windows are not the registered set (40 distinct windows, begin 2048*i, "
                         f"end begin+{PPL_CONTEXT}, {PPL_CONTEXT - 1} scored tokens); no verdict written")
    return windows


def own() -> dict:
    path = f"{OUT}/{CAND}/own/own_stats.json"
    try:
        stats = json.load(open(path))
    except FileNotFoundError:
        raise SystemExit(f"{CAND}: own_stats.json missing; run scripts/qr_stats.py {CAND} after the own eval")
    except ValueError as e:
        raise SystemExit(f"{path}: malformed ({e}); no verdict written")
    if not isinstance(stats, dict):
        raise SystemExit(f"{path}: malformed (not a JSON object); no verdict written")
    bad = [c for c in OWN_CATEGORIES
           if not isinstance(stats.get(c), dict) or stats[c].get("verdict") not in VERDICTS]
    extra = sorted(set(stats) - set(OWN_CATEGORIES))
    if bad or extra:
        raise SystemExit(f"{path}: own-eval categories missing or malformed {bad}, unexpected {extra}; "
                         f"all of {list(OWN_CATEGORIES)} are required; no verdict written")
    return {c: stats[c]["verdict"] for c in OWN_CATEGORIES}


if __name__ == "__main__":
    CAND = sys.argv[1]
    pub, pub_endpoints = public()
    p, o = ppl(), own()
    parts = {**pub_endpoints, "ppl": p["verdict"], **{f"own:{c}": v for c, v in o.items()}}
    out = {**pub, "ppl": p, "own": o, "verdict": combine(parts)}
    json.dump(out, open(f"{OUT}/{CAND}/stageB/stageB_stats.json", "w"), indent=2)
    print(json.dumps(out, indent=1))
