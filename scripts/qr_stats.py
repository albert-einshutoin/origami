"""QR candidate T: stage A paired statistics and own-eval paired statistics against the original BF16.

Usage: ``python scripts/qr_stats.py`` (reads results/qr/qwen3-0.6b, writes T/stageA/stageA_stats.json and
T/own/own_stats.json). Rules: docs/success-criteria.md "Prospective procedure"; docs/experiment-log.md
"Own-eval procedure" and "Frozen own-eval floors".
"""
import json, math, sys
sys.path.insert(0, "src")
from origami import paired
OUT = "results/qr/qwen3-0.6b"
def load(p, key):
    return {json.loads(l)["doc_id"]: json.loads(l)[key] for l in open(p)}
tasks = {}
for t in ["arc_easy","arc_challenge","hellaswag","piqa","winogrande"]:
    b = load(f"{OUT}/bf16/stageA/samples/{t}.jsonl", "acc"); c = load(f"{OUT}/T/stageA/samples/{t}.jsonl", "acc")
    assert sorted(b) == sorted(c) == list(range(200))
    tasks[t] = paired.table([b[i] == 1.0 for i in sorted(b)], [c[i] == 1.0 for i in sorted(b)])
b = load("results/jb/qwen3-0.6b/jb_records.jsonl", "correct"); c = load(f"{OUT}/T/stageA/jmmlu_screen_records.jsonl", "correct")
assert sorted(b) == sorted(c) and len(b) == 200
tasks["jmmlu_screen"] = paired.table([b[i] for i in sorted(b)], [c[i] for i in sorted(b)])
res = {}
for ddof in (1, 0):
    vs = {t: paired.drop_variance(tb, ddof) for t, tb in tasks.items()}
    m = sum(float(tb.drop) for tb in tasks.values()) / 6
    v = sum(vs.values()) / 36
    lo, hi = paired.mean_drop_interval(v, m)
    res[f"ddof{ddof}"] = {"mean_drop_pts": 100*m, "se_pts": 100*math.sqrt(v), "lo_pts": 100*lo, "hi_pts": 100*hi}
out = {"tasks": {}, "mean": res}
for t, tb in tasks.items():
    v = paired.drop_variance(tb); lo, hi = paired.mean_drop_interval(v, float(tb.drop))
    out["tasks"][t] = {"n": tb.n, "orig_k": tb.orig_k, "cand_k": tb.cand_k, "both": tb.both, "orig_only": tb.orig_only,
        "cand_only": tb.cand_only, "neither": tb.neither, "drop": str(tb.drop), "drop_pts": 100*float(tb.drop),
        "lo_pts": 100*lo, "hi_pts": 100*hi, "half_width_pts": 100*(hi-lo)/2, "mcnemar_p": paired.mcnemar_exact(tb)}
mean_exact = sum(tb.drop for tb in tasks.values()) / 6
out["mean"]["exact_mean_drop"] = str(mean_exact)
out["stage_A_fail"] = {k: res[k]["lo_pts"] > 1.0 for k in ("ddof1", "ddof0")}
json.dump(out, open(f"{OUT}/T/stageA/stageA_stats.json", "w"), indent=2)
print(json.dumps(out, indent=1))

OUT = "results/qr/qwen3-0.6b"
def recs(p, cat, key):
    return {r["id"]: bool(r["score"][key]) for r in map(json.loads, open(p)) if r["category"] == cat}
cfg = {"conversation": ("results/e01_tiers/qwen3-0.6b/e19_bf16_none_records.jsonl", "pass", 30),
       "extraction": (f"{OUT}/bf16_own_records.jsonl", "exact", 60),
       "tool_calling": (f"{OUT}/bf16_own_records.jsonl", "exact", 35)}
out = {}
for cat, (bp, key, floor) in cfg.items():
    b = recs(bp, cat, key); c = recs(f"{OUT}/T/own/own_records.jsonl", cat, key)
    assert sorted(b) == sorted(c) and len(b) == 200
    ids = sorted(b); t = paired.table([b[i] for i in ids], [c[i] for i in ids])
    lo, hi = paired.newcombe_paired(t)
    floor_ok = t.cand_k * 100 >= floor * t.n
    verdict = "FAIL" if (not floor_ok or lo > 0.05) else ("PASS" if hi <= 0.05 else "INCONCLUSIVE")
    out[cat] = {"orig_k": t.orig_k, "cand_k": t.cand_k, "n": t.n, "both": t.both, "orig_only": t.orig_only,
                "cand_only": t.cand_only, "neither": t.neither, "drop": str(t.drop), "drop_pp": 100*float(t.drop),
                "newcombe95_pp": [100*lo, 100*hi], "mcnemar_p": paired.mcnemar_exact(t),
                "floor_pct": floor, "floor_met": floor_ok, "verdict": verdict}
json.dump(out, open(f"{OUT}/T/own/own_stats.json", "w"), indent=2)
print(json.dumps(out, indent=1))
