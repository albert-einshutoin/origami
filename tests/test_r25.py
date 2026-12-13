"""R25 step 0 counting, on synthetic records and schemas only."""

from __future__ import annotations

import hashlib
import json

import pytest

from origami import r25

# Synthetic schemas: only the tool and parameter names follow the validator's format table; the structure,
# types, enums, required sets and descriptions are made up for these tests.
LIBRARY = {
    "get_weather": {"type": "function", "function": {
        "name": "get_weather", "description": "Synthetic fixture tool.",
        "parameters": {"type": "object", "required": ["city"], "properties": {
            "city": {"type": "string", "description": "Synthetic label.", "maxLength": 40},
            "date": {"description": "Synthetic free-form field (untyped)."}}}}},
    "control_light": {"type": "function", "function": {
        "name": "control_light", "description": "Synthetic fixture tool.",
        "parameters": {"type": "object", "required": ["power"], "properties": {
            "room": {"description": "Synthetic free-form field (untyped)."},
            "power": {"type": "string", "description": "Synthetic level.", "enum": ["full", "half", "zero"]}}}}},
}
SCHEMA = {"name": "氏名", "age": "年齢（整数）", "date": "日付（YYYY-MM-DD）"}
ITEMS = {
    "syn-e1": {"id": "syn-e1", "schema": SCHEMA},
    "syn-e2": {"id": "syn-e2", "schema": SCHEMA},
    "syn-t1": {"id": "syn-t1", "tools": ["get_weather", "control_light"], "expected": {"name": "control_light"}},
    "syn-t2": {"id": "syn-t2", "tools": ["get_weather"], "expected": None},
}


def _call(name: str, **args: object) -> str:
    return f"<tool_call>{json.dumps({'name': name, 'arguments': args})}</tool_call>"


def _rec(i: str, output: str, exact: bool) -> dict:
    cat = "extraction" if i.startswith("syn-e") else "tool_calling"
    return {"id": i, "category": cat, "output": output, "score": {"exact": exact}}


@pytest.mark.parametrize(("output", "want"), [
    ('{"name": "a", "age": 3, "date": null}', []),
    ("no json here", ["X1"]),
    ('{"name": "a", "age": 3}', ["X2 date"]),
    ('{"name": "a", "age": 3, "date": null, "extra": 1}', ["X3 extra"]),
    ('{"name": ["a"], "age": true, "date": null}', ["X4 name", "X4 age"]),
    ('```json\n{"name": "a", "age": "3", "date": "4月1日"}\n```', []),
])
def test_extraction_primary(output, want):
    assert r25.check_extraction(output, SCHEMA) == want


def test_extraction_extended_uses_description_hints():
    out = '{"name": "a", "age": "3", "date": "4月1日"}'
    assert r25.check_extraction(out, SCHEMA, extended=True) == ["F age", "F date"]
    assert r25.check_extraction('{"name": "a", "age": null, "date": "2026-04-01"}', SCHEMA, extended=True) == []


@pytest.mark.parametrize(("output", "want"), [
    (_call("get_weather", city="大阪"), []),
    ("普通の返事", []),  # no call: passes, a missed call is not detectable
    ("<tool_call>{bad</tool_call>", ["V1"]),
    (_call("get_weather", city="a") + _call("get_weather", city="b"), ["V2"]),
    (_call("set_timer", minutes=3), ["V3"]),
    (_call("control_light", room="r", power="dim"), ["V7 power"]),
    (_call("get_weather", date="today"), ["V4 city"]),
])
def test_tool_primary_is_r08_validator(output, want):
    assert r25.check_tool(output, [LIBRARY["get_weather"], LIBRARY["control_light"]]) == want


def test_tool_extended_format():
    offered = [LIBRARY["get_weather"]]
    assert r25.check_tool(_call("get_weather", city="a", date="明日"), offered, extended=True) == ["F date"]
    assert r25.check_tool(_call("get_weather", city="a", date="tomorrow"), offered, extended=True) == []
    assert r25.check_tool(_call("get_weather", city="a", date="明日"), offered) == []


def test_count_buckets_and_false_flags():
    records = [
        _rec("syn-e1", "not json", exact=False),  # failed, detectable
        _rec("syn-e2", '{"name": "x", "age": 1, "date": null}', exact=False),  # failed, not detectable
        _rec("syn-t1", "no call", exact=False),  # failed, missed call
        _rec("syn-t2", "<tool_call>{bad</tool_call>", exact=True),  # right but flagged
        {"id": "syn-c1", "category": "conversation", "output": "", "score": {"pass": True}},
    ]
    got = r25.count(records, ITEMS, LIBRARY)
    assert (got["failed"], got["detectable"]) == (3, 1)
    assert got["detectable_ids"] == {"syn-e1": ["X1"]}
    assert got["undetectable_ids"] == ["syn-e2", "syn-t1"]
    assert got["missed_calls"] == ["syn-t1"]
    assert got["false_flags"] == {"syn-t2": ["V1"]}
    assert got["per_category"] == {"extraction": {"failed": 2, "detectable": 1},
                                   "tool_calling": {"failed": 1, "detectable": 0}}
    assert got["share"] == pytest.approx(1 / 3) and got["verdict"] == "PASS"


@pytest.mark.parametrize(("d", "f", "want"), [(4, 17, "PASS"), (3, 17, "FAIL"), (1, 5, "PASS"), (0, 0, "FAIL")])
def test_verdict_boundary_is_exact(d, f, want):
    assert r25.verdict(d, f) == want


@pytest.mark.parametrize("drop", ["syn-e1", "syn-t2"])
def test_rejects_mismatched_ids(drop):
    records = [_rec(i, "", exact=True) for i in ITEMS if i != drop]
    with pytest.raises(ValueError):
        r25.count(records, ITEMS, LIBRARY)


def test_rejects_duplicate_ids():
    records = [_rec(i, "", exact=True) for i in ITEMS] + [_rec("syn-e1", "", exact=True)]
    with pytest.raises(ValueError):
        r25.count(records, ITEMS, LIBRARY)


def test_load_checks_the_pin(tmp_path, monkeypatch):
    data = json.dumps(_rec("syn-e1", "", exact=True)).encode()
    (tmp_path / "cpu-fp32.jsonl").write_bytes(data)
    with pytest.raises(ValueError):
        r25.load("cpu-fp32", tmp_path)
    monkeypatch.setitem(r25.PINS, "cpu-fp32", hashlib.sha256(data).hexdigest())
    assert r25.load("cpu-fp32", tmp_path)[0]["id"] == "syn-e1"
