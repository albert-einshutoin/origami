"""QR noise check: BF16 vs BF16 conversation agreement, and where the Q6_K / Q8_0 intervals sit against it.

Registered in docs/experiment-log.md, "QR noise check pre-registration". Reference = the E19 plain arm
(``e19_bf16_none_records.jsonl``), re-run = ``noise/e19_bf16_none_rerun_records.jsonl`` (both local, ignored).
Writes aggregates only (no item text, no per-item record) to results/qr/noise_bf16_conversation.json.
Usage (repo root): python scripts/qr_noise_stats.py
"""
import json
import sys

sys.path.insert(0, "src")
from origami import paired  # noqa: E402

OUT = "results/qr/qwen3-0.6b"
REF = "results/e01_tiers/qwen3-0.6b/e19_bf16_none_records.jsonl"
RERUN = f"{OUT}/noise/e19_bf16_none_rerun_records.jsonl"
CANDS = {"tied-q6_k": f"{OUT}/tied-q6_k/own/own_stats.json", "tied-q8_0": f"{OUT}/tied-q8_0/own/own_stats.json"}
RESULT = "results/qr/noise_bf16_conversation.json"


def recs(path: str) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, open(path, encoding="utf-8")) if r["category"] == "conversation"}


def reading(noise: dict, cand: dict) -> str:
    if noise["orig_only"] == noise["cand_only"] == 0:
        return "a"
    (nlo, nhi), (clo, chi) = noise["newcombe95_pp"], cand["newcombe95_pp"]
    return "b" if nlo <= clo and nhi >= chi else "c"


def main() -> None:
    ref, rerun = recs(REF), recs(RERUN)
    if sorted(ref) != sorted(rerun) or len(ref) != 200:
        sys.exit("reference and re-run item ids differ or n != 200")
    ids = sorted(ref)
    t = paired.table([bool(ref[i]["score"]["pass"]) for i in ids], [bool(rerun[i]["score"]["pass"]) for i in ids])
    lo, hi = paired.newcombe_paired(t)
    noise = {"orig_k": t.orig_k, "rerun_k": t.cand_k, "n": t.n, "both": t.both, "orig_only": t.orig_only,
             "cand_only": t.cand_only, "neither": t.neither, "discordant": t.orig_only + t.cand_only,
             "drop": str(t.drop), "drop_pp": 100 * float(t.drop), "newcombe95_pp": [100 * lo, 100 * hi],
             "newcombe95_width_pp": 100 * (hi - lo), "mcnemar_p": paired.mcnemar_exact(t),
             "output_identical": sum(ref[i]["output"] == rerun[i]["output"] for i in ids),
             "rerun_errors": sum("error" in rerun[i] for i in ids)}
    cands = {}
    for key, path in CANDS.items():
        c = json.load(open(path, encoding="utf-8"))["conversation"]
        (clo, chi), (nlo, nhi) = c["newcombe95_pp"], noise["newcombe95_pp"]
        cands[key] = {"newcombe95_pp": c["newcombe95_pp"], "discordant": c["orig_only"] + c["cand_only"],
                      "verdict_as_recorded": c["verdict"], "lower_outside_noise": clo < nlo,
                      "upper_outside_noise": chi > nhi, "reading": reading(noise, c)}
    out = {"registered": "docs/experiment-log.md, QR noise check pre-registration",
           "orientation": "drop = rate(reference) - rate(re-run); orig = reference, cand = re-run",
           "noise_bf16_vs_bf16": noise, "candidates": cands,
           "verdicts_changed": False}
    with open(RESULT, "w", encoding="utf-8") as f:
        f.write(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
