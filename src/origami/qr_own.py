"""QR own-eval endpoints: the registered verdict for one category, and the option C conversation extension.

Rules: docs/experiment-log.md "Own-eval procedure", "Frozen own-eval floors" and "Owner decision on QR: option C".
Only the conversation endpoint may have more than 200 matched items: 200 + 100 per registered batch, looks at
300 / 400 / 500 only. Every other category stays at exactly 200.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction

from origami import paired

BASE_N = 200
BATCH_N = 100
LOOKS = (300, 400, 500)
EXTENDABLE = "conversation"
OWN_MARGIN = Fraction(5, 100)  # 5 pp
# Option C batches (private, evals/eval_v2/optionc/batch{k}.jsonl), frozen before any model ran on them.
BATCH_SHA256 = {
    1: "cc37f3d70d2e3e76548b904ce12c581e14c5fb6c38c7fb4b4bf1f0ef029b4cf7",
    2: "5fb5888e7b39488ba0723374ec708ca1cd10cae5c6d361cfa0723ce3980cc699",
    3: "49453837d43a77e2f05826d52b10eded7019f5e586a972ec738ee88c25734496",
}
BATCH_IDS = {k: [f"convc-{i:03d}" for i in range((k - 1) * BATCH_N + 1, k * BATCH_N + 1)] for k in BATCH_SHA256}


class JoinError(ValueError):
    pass


def allowed_n(category: str) -> tuple[int, ...]:
    return (BASE_N, *LOOKS) if category == EXTENDABLE else (BASE_N,)


def endpoint(orig: Mapping[str, bool], cand: Mapping[str, bool], category: str, floor_pct: int,
             margin: Fraction = OWN_MARGIN) -> dict:
    """The registered own-eval verdict on matched items: floor on the candidate rate, Newcombe paired 95 % vs margin."""
    if sorted(orig) != sorted(cand):
        raise JoinError(f"{category}: reference and candidate item ids differ")
    if len(orig) not in allowed_n(category):
        raise JoinError(f"{category}: n = {len(orig)}, allowed {allowed_n(category)}")
    ids = sorted(orig)
    t = paired.table([orig[i] for i in ids], [cand[i] for i in ids])
    lo, hi = paired.newcombe_paired(t)
    floor_ok = t.cand_k * 100 >= floor_pct * t.n
    lo_above, hi_within = paired.newcombe_vs_margin(t, margin)
    verdict = "FAIL" if (not floor_ok or lo_above) else ("PASS" if hi_within else "INCONCLUSIVE")
    return {"orig_k": t.orig_k, "cand_k": t.cand_k, "n": t.n, "both": t.both, "orig_only": t.orig_only,
            "cand_only": t.cand_only, "neither": t.neither, "drop": str(t.drop), "drop_pp": 100 * float(t.drop),
            "newcombe95_pp": [100 * lo, 100 * hi], "mcnemar_p": paired.mcnemar_exact(t),
            "floor_pct": floor_pct, "floor_met": floor_ok, "verdict": verdict}


def join(base: tuple[Mapping[str, bool], Mapping[str, bool]],
         batches: Sequence[tuple[Mapping[str, bool], Mapping[str, bool]]]) -> tuple[dict[str, bool], dict[str, bool]]:
    """Join the original 200 matched pairs with new batches (in registered order), each scored on both models.

    Each batch must have exactly 100 ids, the same ids for both models, and no id seen earlier (base or batch).
    """
    orig, cand = dict(base[0]), dict(base[1])
    if sorted(orig) != sorted(cand) or len(orig) != BASE_N:
        raise JoinError(f"base must be {BASE_N} matched items")
    if len(batches) > len(LOOKS):
        raise JoinError(f"at most {len(LOOKS)} batches (nothing past {LOOKS[-1]})")
    for k, (bo, bc) in enumerate(batches, start=1):
        if sorted(bo) != sorted(bc):
            raise JoinError(f"batch {k}: reference and candidate item ids differ")
        if len(bo) != BATCH_N:
            raise JoinError(f"batch {k}: {len(bo)} items, expected {BATCH_N}")
        dup = set(bo) & set(orig)
        if dup:
            raise JoinError(f"batch {k}: {len(dup)} item id(s) already used")
        orig.update(bo)
        cand.update(bc)
    return orig, cand
