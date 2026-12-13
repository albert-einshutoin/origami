"""R18 kill test counting, on synthetic records only."""

from __future__ import annotations

import hashlib
import json

import pytest

from origami import r18

CATS = ["conversation"] * 26 + ["extraction"] * 26 + ["tool_calling"] * 26


def _records(right_ids: set[int]) -> list[dict]:
    out = []
    for i, cat in enumerate(CATS):
        key = "pass" if cat == "conversation" else "exact"
        out.append({"id": f"x-{i:03d}", "category": cat, "score": {key: i in right_ids, "other": True}})
    return out


def test_count_teacher_right_student_wrong():
    teacher = _records(set(range(40)))
    student = _records(set(range(5, 50)))  # loses 0..4, gains 40..49
    got = r18.count(teacher, student)
    assert got["n"] == 5 and got["ids"] == [f"x-{i:03d}" for i in range(5)]
    assert (got["teacher_right"], got["student_right"], got["reverse"]) == (40, 45, 10)
    assert got["share_all"] == pytest.approx(5 / 78)
    assert got["share_teacher_right"] == pytest.approx(5 / 40)
    assert got["verdict"] == "FAIL" and not got["descriptive_other_side"]


def test_uses_pass_for_conversation_and_exact_otherwise():
    teacher = _records(set(range(78)))
    student = _records(set(range(78)))
    student[0]["score"] = {"pass": True, "exact": False}  # conversation: pass decides -> right
    student[30]["score"] = {"pass": True, "exact": False}  # extraction: exact decides -> wrong
    assert r18.count(teacher, student)["ids"] == ["x-030"]


@pytest.mark.parametrize(("n", "want"), [(11, "FAIL"), (12, "PASS"), (0, "FAIL"), (78, "PASS")])
def test_verdict_boundary(n, want):
    assert r18.verdict(n) == want


def test_flags_descriptive_share_on_other_side():
    teacher = _records(set(range(40)))
    student = _records(set(range(6, 78)))  # loses 6: 6/78 = 7.7 %, 6/40 = 15 %
    got = r18.count(teacher, student)
    assert got["verdict"] == "FAIL" and got["descriptive_other_side"]


def test_pairs_by_id_not_order():
    teacher = _records({1})
    student = list(reversed(_records(set())))
    assert r18.count(teacher, student)["ids"] == ["x-001"]


def test_lost_on_either_is_union():
    teacher = _records({1, 2, 3})
    assert r18.lost_on_either(teacher, _records({2, 3}), _records({1, 3})) == ["x-001", "x-002"]


@pytest.mark.parametrize("mutate", [
    lambda s: s[:-1],
    lambda s: s[:-1] + s[:1],
    lambda s: s[:-1] + [{**s[-1], "id": "other"}],
    lambda s: s[:-1] + [{**s[-1], "category": "conversation"}],
])
def test_rejects_mismatched_items(mutate):
    with pytest.raises(ValueError):
        r18.count(_records(set()), mutate(_records(set())))


def test_load_checks_the_pin(tmp_path, monkeypatch):
    data = "\n".join(json.dumps(r) for r in _records({0})).encode()
    (tmp_path / "orig.jsonl").write_bytes(data)
    monkeypatch.setitem(r18.PINS, "orig", hashlib.sha256(data).hexdigest())
    assert len(r18.load("orig", tmp_path)) == 78
    monkeypatch.setitem(r18.PINS, "orig", "0" * 64)
    with pytest.raises(ValueError):
        r18.load("orig", tmp_path)


def test_describe_has_no_verdict():
    teacher = _records(set(range(40)))
    got = r18.describe(teacher, _records(set(range(16, 78))))
    assert "verdict" not in got and "descriptive_other_side" not in got
    assert (got["n"], got["descriptive_threshold_side"]) == (16, ">= 15 %")
    assert r18.describe(teacher, _records(set(range(6, 78))))["descriptive_threshold_side"] == "< 15 %"
