"""Deterministic, rule-based scoring. No model or network involved.

Value matching (extraction fields and tool arguments) after normalization
(Unicode NFKC, trimmed, case-folded, surrounding brackets/quotes stripped):

* literal       -> equal; numbers compare numerically (``"28"`` == ``28``)
* {"$any": [..]} -> equal to any listed literal
* {"$contains": s} -> normalized value contains normalized ``s``
* None          -> value is null, empty string, or the key is missing
"""

from __future__ import annotations

import json
import re
import unicodedata

_BRACKETS = "「」『』\"'“”‘’()（）【】[]"
_THINK = re.compile(r"</?think>")
_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_TOOL_TAG = re.compile(r"</?tool_call>")
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)
_KANA = re.compile(r"[぀-ヿ]")
_LATIN = re.compile(r"[A-Za-z]")
_CJK = re.compile(r"[一-鿿]")

MIN_KANA_RATIO = 0.2
MAX_LATIN_RATIO = 0.3
REPEAT_SPAN = 20
REPEAT_LIMIT = 3


def normalize(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value)).strip().casefold()
    return text.strip(_BRACKETS).strip()


def _as_number(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(normalize(value).replace(",", ""))
    except ValueError:
        return None


def _literal_match(actual: object, expected: object) -> bool:
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return _as_number(actual) == float(expected)
    return normalize(actual) == normalize(expected)


def value_match(actual: object, expected: object, present: bool = True) -> bool:
    if expected is None:
        return not present or actual is None or normalize(actual) == ""
    if not present or actual is None:
        return False
    if isinstance(expected, dict) and "$any" in expected:
        return any(_literal_match(actual, option) for option in expected["$any"])
    if isinstance(expected, dict) and "$contains" in expected:
        return normalize(expected["$contains"]) in normalize(actual)
    return _literal_match(actual, expected)


def parse_json_object(text: str) -> dict | None:
    """First JSON object in the text (code fences allowed)."""
    fenced = _FENCE.search(text)
    candidate = fenced.group(1) if fenced else text
    start = candidate.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(candidate[start:])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def score_extraction(output: str, expected: dict) -> dict:
    parsed = parse_json_object(output)
    fields = {
        key: parsed is not None and value_match(parsed.get(key), exp, key in parsed)
        for key, exp in expected.items()
    }
    correct = sum(fields.values())
    return {
        "json_ok": parsed is not None,
        "fields_correct": correct,
        "fields_total": len(fields),
        "exact": parsed is not None and correct == len(fields),
        "field_results": fields,
    }


def _tags_balanced(output: str) -> bool:
    """Tool tags strictly alternate open/close and every opened block is closed."""
    tags = _TOOL_TAG.findall(output)
    return len(tags) % 2 == 0 and all(tag == ("<tool_call>", "</tool_call>")[i % 2] for i, tag in enumerate(tags))


def parse_tool_calls(output: str) -> list[dict] | None:
    """Parsed <tool_call> blocks, or None if the output is malformed.

    Malformed means: unbalanced or unclosed tool tags, a block that is not valid
    JSON with a ``name``, or ``arguments`` that is not a JSON object (a missing
    ``arguments`` key counts as ``{}``).
    """
    if not _tags_balanced(output):
        return None
    calls = []
    for block in _TOOL_CALL.findall(output):
        try:
            call = json.loads(block)
        except json.JSONDecodeError:
            return None
        if not isinstance(call, dict) or "name" not in call:
            return None
        args = call.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return None
        if not isinstance(args, dict):
            return None
        calls.append({"name": call["name"], "arguments": args})
    return calls


def score_tool_call(output: str, expected: dict | None) -> dict:
    """Exactly one call expected (or none). Only expected argument keys are checked."""
    calls = parse_tool_calls(output)
    parse_ok = calls is not None
    calls = calls or []
    if expected is None:
        decision_ok = parse_ok and not calls
        return {"parse_ok": parse_ok, "decision_ok": decision_ok, "name_ok": decision_ok, "exact": decision_ok}
    decision_ok = parse_ok and len(calls) == 1
    call = calls[0] if decision_ok else None
    name_ok = call is not None and call["name"] == expected["name"]
    args_ok = name_ok and all(
        value_match(call["arguments"].get(key), exp, key in call["arguments"])
        for key, exp in expected["arguments"].items()
    )
    return {"parse_ok": parse_ok, "decision_ok": decision_ok, "name_ok": name_ok, "exact": args_ok}


def _has_loop(text: str) -> bool:
    for start in range(0, max(0, len(text) - REPEAT_SPAN), REPEAT_SPAN // 2):
        span = text[start : start + REPEAT_SPAN]
        if len(span) == REPEAT_SPAN and text.count(span) >= REPEAT_LIMIT:
            return True
    return False


def is_japanese(text: str) -> bool:
    kana, latin, cjk = len(_KANA.findall(text)), len(_LATIN.findall(text)), len(_CJK.findall(text))
    letters = kana + latin + cjk
    return letters > 0 and kana / letters >= MIN_KANA_RATIO and latin / letters <= MAX_LATIN_RATIO


def score_conversation(output: str, must_include_any: list[list[str]], finished: bool) -> dict:
    text = output.strip()
    norm = normalize(text)
    checks = {
        "non_empty": bool(text),
        "japanese": is_japanese(text),
        "finished": finished,
        "no_loop": not _has_loop(text),
        "no_think_tag": not _THINK.search(text),
        "on_topic": all(any(normalize(k) in norm for k in group) for group in must_include_any),
    }
    return {"checks": checks, "rubric": sum(checks.values()) / len(checks), "pass": all(checks.values())}
