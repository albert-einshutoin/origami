"""QR own-eval endpoints: the registered verdict for one category, and the option C conversation extension.

Rules: docs/experiment-log.md "Own-eval procedure", "Frozen own-eval floors" and "Owner decision on QR: option C".
Only the conversation endpoint may have more than 200 matched items: 200 + 100 per registered batch, looks at
300 / 400 / 500 only. Every other category stays at exactly 200.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path

from origami import paired

BASE_N = 200
BATCH_N = 100
LOOKS = (300, 400, 500)
EXTENDABLE = "conversation"
OWN_MARGIN = Fraction(5, 100)  # 5 pp
# Option C batches (private, evals/eval_v2/optionc/batch{k}.jsonl), frozen before any model ran on them.
# Re-frozen by amendment 1 (rubric-leniency rule, 14 items replaced in place), still before any scoring.
BATCH_SHA256 = {
    1: "af6a8a2522d23dcc20e8ef8b2d7c11efa322a9305852ee9318f1b99fca6788d6",
    2: "8c757a85f0e80b24da1963e83a14b5b993c1bd521bfd2beadeb774c9bbad0700",
    3: "68bf7907b0c2a4f4a4e25ec9d8c6bb4d150e74ff064938532b84fca934833aed",
}
# Only this candidate is scored under option C; BF16 is the paired reference. GGUF sha256 as in scripts/qr_run.py.
CANDIDATE, REFERENCE = "tied-q6_k", "bf16"
MODEL_SHA256 = {
    "bf16": "b3314af73afc08afe683ff7772c536df84aa2970ab4ed0202976652151cf6bac",
    "tied-q6_k": "3ef4b8335928452984f74a86855a8648e2d414c67f9b19361027627fc9fe2f22",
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


def look_code_sha256() -> str:
    """sha256 over the look code (this module, then scripts/qr_optionc_stats.py); stored in every look file."""
    h = hashlib.sha256()
    for p in (Path(__file__), Path(__file__).resolve().parents[2] / "scripts" / "qr_optionc_stats.py"):
        h.update(p.read_bytes())
    return h.hexdigest()


def check_batch_records(k: int, rows: Sequence[Mapping], model: str) -> dict[str, bool]:
    """Batch K's records for MODEL as written by scripts/qr_optionc_run.py, or JoinError.

    The ids must equal BATCH_IDS[k] in order, and every record must carry the registered batch sha256 and MODEL's
    pinned GGUF sha256.
    """
    if k not in BATCH_SHA256:
        raise JoinError(f"batch {k}: not registered (only {sorted(BATCH_SHA256)})")
    if model not in MODEL_SHA256:
        raise JoinError(f"model {model!r}: not pinned for option C")
    if [r.get("id") for r in rows] != BATCH_IDS[k]:
        raise JoinError(f"batch {k} / {model}: record ids differ from BATCH_IDS[{k}] (registered ids, in order)")
    for r in rows:
        if r.get("category") != EXTENDABLE:
            raise JoinError(f"batch {k} / {model}: {r['id']} category is {r.get('category')!r}")
        if r.get("batch_sha256") != BATCH_SHA256[k]:
            raise JoinError(f"batch {k} / {model}: {r['id']} batch_sha256 differs from BATCH_SHA256[{k}]")
        if r.get("model_sha256") != MODEL_SHA256[model]:
            raise JoinError(f"batch {k} / {model}: {r['id']} model_sha256 differs from the pinned {model} GGUF")
    return {r["id"]: bool(r["score"]["pass"]) for r in rows}


def check_previous_look(k: int, prev: Mapping | None, recomputed: Mapping, code_sha: str) -> None:
    """Stop rule in code: look K needs look K-1 written by this code, recomputable, and INCONCLUSIVE."""
    if k == 1:
        return
    n_prev = BASE_N + BATCH_N * (k - 1)
    if prev is None:
        raise JoinError(f"look {k}: the look at n = {n_prev} does not exist (looks run in order)")
    if prev.get("code_sha256") != code_sha:
        raise JoinError(f"look {k}: the look at n = {n_prev} was not written by this look code")
    if prev.get("look_n") != n_prev or prev.get("batches") != k - 1:
        raise JoinError(f"look {k}: the look at n = {n_prev} has look_n / batches that do not match")
    if dict(prev.get(EXTENDABLE, {})) != dict(recomputed):
        raise JoinError(f"look {k}: the stored look at n = {n_prev} differs from its recomputation from the records")
    if recomputed["verdict"] != "INCONCLUSIVE":
        raise JoinError(f"look {k}: the look at n = {n_prev} is {recomputed['verdict']}, not INCONCLUSIVE; "
                        "option C stopped there")
