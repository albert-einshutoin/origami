"""R25 kill test, step 0: how many of the original's failed tool and extraction items an answer-free validator sees.

Registered in ``docs/experiment-log.md`` ("R25 step 0 pre-registration"). An item failed when ``score.exact`` is
false. The validator sees only the output and the item's schema: R08's V1–V7 for tool calls, X1–X4 for extraction;
the extended validator adds the format hints in the schema descriptions (descriptive only). Run as
``python -m origami.r25`` to print the counts on the pinned Phase 0 records.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from origami.evals import scoring
from origami.paths import EVALS_DIR, RESULTS_DIR
from origami.q8 import contract
from origami.q8.validate import validate as validate_tool

CATEGORIES = ("extraction", "tool_calling")
ROWS = ("cpu-fp32", "cpu-bf16", "mps-bf16")  # first is primary
RECORDS = RESULTS_DIR / "eval_outputs"
PINS = {
    "cpu-fp32": "a8d9170bcf7e1f1dd9edc39d90ab7b8fad7ecbdde48c430ff6f9c5d9c2f25030",
    "cpu-bf16": "e23d2afcc3b2d1d4c4d415ad8020b2fe14fc5356fc5a21c66f64ffefc591f701",
    "mps-bf16": "5e97c780cd141f6d7ae75b2b064c820fb3ac50560b7e71847a9b3d8d61d141df",
}
SCHEMA_PINS = {
    "eval/extraction.jsonl": "6f88cfb263bb1eefd247722f201205aa49edd2d1e5b7d993e534bdf4ee40797c",
    "eval/tool_calling.jsonl": "a8bdcba956b32f1bea02ee112aad8d4d323b579b9f817474f8bcc527317f07f0",
    "tools.json": "6e94c5fc8cc6fab2ff4834409339a39f525cbd5b219d71d1915a4957c2ace13f",
}

_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_TIME = re.compile(r"[0-9]{1,2}:[0-9]{2}")
_CURRENCY = re.compile(r"[A-Z]{3}")


def _matches(pattern: re.Pattern, value: object) -> bool:
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _weather_date(value: object) -> bool:
    return value in ("today", "tomorrow") or _matches(_DATE, value)


# Extended checks: description hint -> value test (null always allowed).
EXTRACTION_HINTS = (
    ("整数", contract.is_int),
    ("数値", contract.is_number),
    ("YYYY-MM-DD", lambda v: _matches(_DATE, v)),
    ("HH:MM", lambda v: _matches(_TIME, v)),
    ("文字列", lambda v: isinstance(v, str)),
)
TOOL_FORMATS = {
    ("get_weather", "date"): _weather_date,
    ("add_calendar_event", "date"): lambda v: _matches(_DATE, v),
    ("set_alarm", "time"): lambda v: _matches(_TIME, v),
    ("add_calendar_event", "time"): lambda v: _matches(_TIME, v),
    ("convert_currency", "from_currency"): lambda v: _matches(_CURRENCY, v),
    ("convert_currency", "to_currency"): lambda v: _matches(_CURRENCY, v),
}


def _scalar(value: object) -> bool:
    return value is None or isinstance(value, str) or contract.is_number(value)


def check_extraction(output: str, schema: dict[str, str], extended: bool = False) -> list[str]:
    """Failed checks X1–X4 (and ``F <key>`` for extended format hints). Empty means the output passes."""
    obj = scoring.parse_json_object(output)
    if obj is None:
        return ["X1"]
    fails = [f"X2 {k}" for k in schema if k not in obj]
    fails += [f"X3 {k}" for k in obj if k not in schema]
    fails += [f"X4 {k}" for k, v in obj.items() if k in schema and not _scalar(v)]
    if extended:
        fails += [f"F {k}" for k, v in obj.items() if k in schema and v is not None
                  and any(hint in schema[k] and not ok(v) for hint, ok in EXTRACTION_HINTS)]
    return fails


def check_tool(output: str, offered: list[dict], extended: bool = False) -> list[str]:
    """R08's V1–V7 (and ``F <key>`` for extended format hints on a single valid-name call)."""
    fails = validate_tool(output, offered)
    if not extended or fails:
        return fails
    calls = scoring.parse_tool_calls(output) or []
    if len(calls) != 1:
        return fails
    name, args = calls[0]["name"], calls[0]["arguments"]
    return [f"F {k}" for k, v in args.items() if (name, k) in TOOL_FORMATS and not TOOL_FORMATS[(name, k)](v)]


def check(record: dict, item: dict, library: dict[str, dict], extended: bool = False) -> list[str]:
    if record["category"] == "extraction":
        return check_extraction(record["output"], item["schema"], extended)
    return check_tool(record["output"], [library[n] for n in item["tools"]], extended)


def missed_call(record: dict, item: dict) -> bool:
    """Tool item: the output parses, has no call, and a call is expected."""
    calls = scoring.parse_tool_calls(record["output"])
    return item["expected"] is not None and calls == []


def count(records: list[dict], items: dict[str, dict], library: dict[str, dict], extended: bool = False) -> dict:
    """Failed items (``score.exact`` false) split by whether the validator flags them, plus false flags."""
    pool = [r for r in records if r["category"] in CATEGORIES]
    ids = [r["id"] for r in pool]
    if len(ids) != len(set(ids)) or set(ids) != set(items):
        raise ValueError("records and schema items hold different extraction/tool ids")
    by_id = {r["id"]: r for r in pool}
    detectable, undetectable, false_flags = {}, [], {}
    for i in sorted(by_id):
        fails = check(by_id[i], items[i], library, extended)
        if by_id[i]["score"]["exact"]:
            if fails:
                false_flags[i] = fails
        elif fails:
            detectable[i] = fails
        else:
            undetectable.append(i)
    f, d = len(detectable) + len(undetectable), len(detectable)
    per_category = {c: {"failed": sum(by_id[i]["category"] == c for i in [*detectable, *undetectable]),
                        "detectable": sum(by_id[i]["category"] == c for i in detectable)} for c in CATEGORIES}
    return {
        "failed": f, "detectable": d, "share": d / f if f else 0.0, "verdict": verdict(d, f),
        "detectable_ids": detectable, "undetectable_ids": undetectable, "false_flags": false_flags,
        "missed_calls": [i for i in undetectable
                         if by_id[i]["category"] == "tool_calling" and missed_call(by_id[i], items[i])],
        "per_category": per_category,
    }


def verdict(d: int, f: int) -> str:
    """Step 0 passes when d / f >= 20 %, compared exactly as 5 d >= f; no failures means nothing to filter."""
    return "PASS" if f and 5 * d >= f else "FAIL"


def _read(path: Path, pin: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin:
        raise ValueError(f"{path.name}: sha256 does not match the pre-registered pin")
    return data


def _jsonl(data: bytes) -> list[dict]:
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def load(name: str, root: Path = RECORDS) -> list[dict]:
    return _jsonl(_read(root / f"{name}.jsonl", PINS[name]))


def load_schemas(root: Path = EVALS_DIR) -> tuple[dict[str, dict], dict[str, dict]]:
    """(items by id for extraction + tool calling, tool library)."""
    items = {}
    for c in CATEGORIES:
        rel = f"eval/{c}.jsonl"
        items |= {i["id"]: i for i in _jsonl(_read(root / rel, SCHEMA_PINS[rel]))}
    return items, json.loads(_read(root / "tools.json", SCHEMA_PINS["tools.json"]))


def main() -> None:
    items, library = load_schemas()
    rows = {row: load(row) for row in ROWS}
    primary = count(rows[ROWS[0]], items, library)
    report = {
        f"primary ({ROWS[0]}, validator V1-V7 + X1-X4)": primary,
        f"descriptive ({ROWS[0]}, extended validator)": count(rows[ROWS[0]], items, library, extended=True),
        **{f"descriptive ({row}, primary validator)": count(rows[row], items, library) for row in ROWS[1:]},
    }
    for label, got in report.items():
        if label != next(iter(report)):
            got["other_side_of_20pct"] = got["verdict"] != primary["verdict"]
            got["verdict"] = None
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
