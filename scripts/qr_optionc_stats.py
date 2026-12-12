"""QR option C: one registered look at the conversation endpoint with 200 + 100 * K matched items.

Usage: ``python scripts/qr_optionc_stats.py CAND K`` (K = 1, 2 or 3; looks at n = 300 / 400 / 500 only).
Joins the original 200 conversation pairs (the same records qr_stats.py reads) with option C batches 1..K, each scored
on BF16 and CAND (``{OUT}/optionc/batch{k}/bf16_records.jsonl`` and ``.../{CAND}_records.jsonl``), and writes
``{OUT}/{CAND}/own/optionc_look{n}.json``. extraction and tool_calling are carried forward unchanged from the frozen
``own_stats.json``. Rules: docs/experiment-log.md "Owner decision on QR: option C" and the option C pre-registration.
"""
import json, sys
sys.path.insert(0, "src")
from origami import qr_own
OUT = "results/qr/qwen3-0.6b"
BASE_BF16 = "results/e01_tiers/qwen3-0.6b/e19_bf16_none_records.jsonl"
CAT, KEY, FLOOR = "conversation", "pass", 30
CAND, K = sys.argv[1], int(sys.argv[2])
if K not in (1, 2, 3):
    sys.exit(f"K = {K}: only batches 1..3 are registered (n = 300 / 400 / 500)")
def recs(p):
    rows = [r for r in map(json.loads, open(p)) if r["category"] == CAT]
    out = {r["id"]: bool(r["score"][KEY]) for r in rows}
    if len(out) != len(rows):
        raise qr_own.JoinError(f"{p}: duplicate item id")
    return out
frozen = json.load(open(f"{OUT}/{CAND}/own/own_stats.json"))
base = (recs(BASE_BF16), recs(f"{OUT}/{CAND}/own/own_records.jsonl"))
batches = [(recs(f"{OUT}/optionc/batch{k}/bf16_records.jsonl"), recs(f"{OUT}/optionc/batch{k}/{CAND}_records.jsonl"))
           for k in range(1, K + 1)]
orig, cand = qr_own.join(base, batches)
look = qr_own.endpoint(orig, cand, CAT, FLOOR)
out = {"look_n": look["n"], "batches": K, CAT: look, "base_200": frozen[CAT],
       **{c: frozen[c] for c in frozen if c != CAT}}
json.dump(out, open(f"{OUT}/{CAND}/own/optionc_look{look['n']}.json", "w"), indent=2)
print(json.dumps(out, indent=1))
