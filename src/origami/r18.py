"""R18 kill test: own-eval items the original gets right and a reduced row gets wrong.

Registered in ``docs/experiment-log.md`` ("R18 kill test pre-registration"). Correctness per item is the 78-item
own-eval rule of ``armi.own_count``: conversation ``pass``, extraction and tool ``exact``. Run as
``python -m origami.r18`` to print the counts on the pinned Phase 1 records.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from origami.armi import N_ITEMS
from origami.paths import RESULTS_DIR

BAR = 0.15  # PASS when n / 78 >= 15 %

RECORDS = RESULTS_DIR / "ffn" / "eval_outputs"
PINS = {
    "orig": "a8d9170bcf7e1f1dd9edc39d90ab7b8fad7ecbdde48c430ff6f9c5d9c2f25030",
    "ffn-activation-ls-0.5": "d6bcfba850acd955410d4647bc0629d10de5a79c59acf52e5106380836ee7643",
    "ffn-activation-none-0.5": "bf9817827a802f9ac61002fb954cc899b98edb541b6e506bb4b742e33fdfa635",
}


def right(record: dict) -> bool:
    return bool(record["score"]["pass" if record["category"] == "conversation" else "exact"])


def by_id(records: list[dict]) -> dict[str, dict]:
    out = {r["id"]: r for r in records}
    if len(records) != N_ITEMS or len(out) != N_ITEMS:
        raise ValueError(f"expected {N_ITEMS} distinct items, got {len(records)} records / {len(out)} ids")
    return out


def paired(teacher: list[dict], student: list[dict]) -> list[tuple[str, bool, bool]]:
    """(id, teacher right, student right) for each item, sorted by id; the two files must hold the same items."""
    t, s = by_id(teacher), by_id(student)
    if set(t) != set(s):
        raise ValueError("teacher and student hold different item ids")
    if any(t[i]["category"] != s[i]["category"] for i in t):
        raise ValueError("an item id has different categories in the two files")
    return [(i, right(t[i]), right(s[i])) for i in sorted(t)]


def count(teacher: list[dict], student: list[dict]) -> dict:
    """The primary counts and verdict; see ``describe`` for the descriptive rows."""
    pairs = paired(teacher, student)
    lost = [i for i, tr, sr in pairs if tr and not sr]
    teacher_right = sum(tr for _, tr, _ in pairs)
    share_all, share_right = len(lost) / N_ITEMS, (len(lost) / teacher_right if teacher_right else 0.0)
    return {
        "n": len(lost), "ids": lost, "teacher_right": teacher_right,
        "student_right": sum(sr for _, _, sr in pairs),
        "reverse": sum(sr and not tr for _, tr, sr in pairs),
        "share_all": share_all, "share_teacher_right": share_right,
        "verdict": verdict(len(lost)),
        "descriptive_other_side": (share_right >= BAR) != (share_all >= BAR),
    }


def describe(teacher: list[dict], student: list[dict]) -> dict:
    """``count`` without a verdict: only which side of the bar the share falls on."""
    out = {k: v for k, v in count(teacher, student).items() if k not in ("verdict", "descriptive_other_side")}
    out["descriptive_threshold_side"] = ">= 15 %" if out["share_all"] >= BAR else "< 15 %"
    return out


def lost_on_either(teacher: list[dict], *students: list[dict]) -> list[str]:
    """Items the teacher gets right and at least one student gets wrong."""
    lost: set[str] = set()
    for student in students:
        lost |= {i for i, tr, sr in paired(teacher, student) if tr and not sr}
    return sorted(lost)


def verdict(n: int) -> str:
    return "PASS" if n / N_ITEMS >= BAR else "FAIL"


def load(name: str, root: Path = RECORDS) -> list[dict]:
    path = root / f"{name}.jsonl"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != PINS[name]:
        raise ValueError(f"{path.name}: sha256 does not match the pre-registered pin")
    return [json.loads(line) for line in data.decode("utf-8").splitlines()]


def main() -> None:
    orig, ls, none = (load(n) for n in ("orig", "ffn-activation-ls-0.5", "ffn-activation-none-0.5"))
    report = {
        "primary (student = keep-0.5 activation + LS)": count(orig, ls),
        "descriptive (student = keep-0.5 activation, no LS)": describe(orig, none),
        "descriptive (either keep-0.5 activation row wrong)": lost_on_either(orig, ls, none),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
