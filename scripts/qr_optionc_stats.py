"""QR option C: one registered look at the tied Q6_K conversation endpoint with 200 + 100 * K matched items.

Usage: ``python scripts/qr_optionc_stats.py tied-q6_k K`` (K = 1, 2 or 3; looks at n = 300 / 400 / 500 only).
Joins the original 200 conversation pairs (the same records qr_stats.py reads) with option C batches 1..K, each scored
on BF16 and tied Q6_K by scripts/qr_optionc_run.py (``{OUT}/optionc/batch{k}/bf16_records.jsonl`` and
``.../tied-q6_k_records.jsonl``), and writes ``{OUT}/tied-q6_k/own/optionc_look{n}.json``. extraction and tool_calling
are carried forward unchanged from the frozen ``own_stats.json``.

Gates (exit non-zero and write nothing otherwise): the candidate is tied-q6_k; each batch's record ids equal
``qr_own.BATCH_IDS[k]`` in order and carry the registered batch sha256 and the pinned GGUF sha256 of their model; for
K >= 2 the look at K - 1 exists, was written by this code, matches its recomputation and is INCONCLUSIVE.
Rules: docs/experiment-log.md "Owner decision on QR: option C" and the option C pre-registration (and its amendment).
"""
import json, os, sys
sys.path.insert(0, "src")
from origami import qr_own
OUT = "results/qr/qwen3-0.6b"
BASE_BF16 = "results/e01_tiers/qwen3-0.6b/e19_bf16_none_records.jsonl"
CAT, KEY, FLOOR = "conversation", "pass", 30


def base_recs(p):
    rows = [r for r in map(json.loads, open(p)) if r["category"] == CAT]
    out = {r["id"]: bool(r["score"][KEY]) for r in rows}
    if len(out) != len(rows):
        raise qr_own.JoinError(f"{p}: duplicate item id")
    return out


def batch_recs(k, model):
    return qr_own.check_batch_records(k, [json.loads(x) for x in open(f"{OUT}/optionc/batch{k}/{model}_records.jsonl")],
                                      model)


def look(base, k):
    batches = [(batch_recs(b, qr_own.REFERENCE), batch_recs(b, qr_own.CANDIDATE)) for b in range(1, k + 1)]
    return qr_own.endpoint(*qr_own.join(base, batches), CAT, FLOOR)


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: qr_optionc_stats.py tied-q6_k K")
    cand, k = sys.argv[1], int(sys.argv[2])
    if cand != qr_own.CANDIDATE:
        sys.exit(f"candidate {cand!r}: option C scores only {qr_own.CANDIDATE} (bf16 is the paired reference)")
    if k not in (1, 2, 3):
        sys.exit(f"K = {k}: only batches 1..3 are registered (n = 300 / 400 / 500)")
    own = f"{OUT}/{cand}/own"
    code_sha = qr_own.look_code_sha256()
    try:
        base = (base_recs(BASE_BF16), base_recs(f"{own}/own_records.jsonl"))
        if k > 1:
            prev_path = f"{own}/optionc_look{qr_own.BASE_N + qr_own.BATCH_N * (k - 1)}.json"
            prev = json.load(open(prev_path)) if os.path.exists(prev_path) else None
            qr_own.check_previous_look(k, prev, json.loads(json.dumps(look(base, k - 1))), code_sha)
        cur = look(base, k)
    except (qr_own.JoinError, FileNotFoundError, KeyError) as e:
        sys.exit(f"refused, nothing written: {e}")
    frozen = json.load(open(f"{own}/own_stats.json"))
    out = {"look_n": cur["n"], "batches": k, CAT: cur, "base_200": frozen[CAT],
           **{c: frozen[c] for c in frozen if c != CAT}, "code_sha256": code_sha}
    json.dump(out, open(f"{own}/optionc_look{cur['n']}.json", "w"), indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
