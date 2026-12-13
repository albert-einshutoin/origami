"""R08 control (Q8 pre-registration, "R08, a control"): validator V1–V7, one retry with history, the grammar
gate on every R08 response, and the notation-only time count.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from origami.evals import scoring
from origami.q8 import contract

_TIME = re.compile(r"[0-9]{1,2}:[0-9]{2}")

Chat = Callable[[dict], dict]  # body -> raw response (raises Q8Stop on any failure)


def _type_ok(value: object, kind: str | None) -> bool:
    """V6: JSON type of ``value`` matches ``type``; ``integer`` excludes booleans and floats."""
    if kind is None:
        return True
    if kind == "string":
        return isinstance(value, str)
    if kind == "integer":
        return contract.is_int(value)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "object":
        return isinstance(value, dict)
    if kind == "array":
        return isinstance(value, list)
    if kind == "null":
        return value is None
    raise ValueError(f"unknown schema type {kind!r}")


def _in_enum(value: object, enum: list) -> bool:
    return any(type(value) is type(e) and value == e for e in enum)


def validate(output: str, offered: list[dict]) -> list[str]:
    """Failed checks, as ``V<k>`` or ``V<k> <key>``, in check order. Empty means the output passes.

    V1 the output parses; V2 at most one call; then, on a single call: V3 its name is an offered tool; V4 every
    ``required`` key present; V5 no key outside ``properties``; V6 each value's JSON type matches ``type``; V7 a
    value with ``enum`` is in it. A parsed no-call output passes (a missed call is not detected).
    """
    calls = scoring.parse_tool_calls(output)
    if calls is None:
        return ["V1"]
    if len(calls) > 1:
        return ["V2"]
    if not calls:
        return []
    call = calls[0]
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in offered}
    if call["name"] not in schemas:
        return ["V3"]
    params, args = schemas[call["name"]], call["arguments"]
    props = params.get("properties", {})
    fails = [f"V4 {k}" for k in params.get("required", []) if k not in args]
    fails += [f"V5 {k}" for k in args if k not in props]
    fails += [f"V6 {k}" for k, v in args.items() if k in props and not _type_ok(v, props[k].get("type"))]
    fails += [f"V7 {k}" for k, v in args.items()
              if k in props and "enum" in props[k] and not _in_enum(v, props[k]["enum"])]
    return fails


def retry_message(fails: list[str]) -> str:
    return (f"The previous reply failed these checks: {', '.join(fails)}. "
            "Reply again with at most one valid tool call.")


def retry_body(body: dict, first_output: str, fails: list[str]) -> dict:
    """The same request plus the first output as the assistant turn and one fixed user turn."""
    messages = [*body["messages"], {"role": "assistant", "content": first_output},
                {"role": "user", "content": retry_message(fails)}]
    return {**body, "messages": messages}


def verbose_request(chat: Chat, body: dict) -> tuple[dict, list]:
    """An R08 request: ``verbose`` on, contract + ``__verbose`` checked, the grammar match applied."""
    resp = chat({**body, "verbose": True})
    contract.check_verbose(resp)
    return resp, contract.grammar_match(resp["__verbose"])


def r08_item(chat: Chat, body: dict, offered: list[dict], expected: dict | None) -> dict:
    """First attempt, then at most one retry when a check fails; the retry output is final."""
    first, trig1 = verbose_request(chat, body)
    rec1 = contract.gen_record(first)
    fails = validate(rec1["output"], offered)
    out = {"first": rec1, "first_fails": fails, "first_score": scoring.score_tool_call(rec1["output"], expected),
           "retried": bool(fails), "triggers": [trig1]}
    final = rec1
    if fails:
        resp, trig2 = verbose_request(chat, retry_body(body, rec1["output"], fails))
        final = contract.gen_record(resp)
        out["retry"] = final
        out["triggers"].append(trig2)
    out["final_score"] = scoring.score_tool_call(final["output"], expected)
    out["repaired"] = not out["first_score"]["exact"] and out["final_score"]["exact"]
    return out


def plain_item(chat: Chat, body: dict, expected: dict | None) -> dict:
    """The plain extra-RAM pass: one generation with ``verbose`` on and the grammar match."""
    resp, trig = verbose_request(chat, body)
    rec = contract.gen_record(resp)
    return {"plain": rec, "score": scoring.score_tool_call(rec["output"], expected), "triggers": [trig]}


# --- notation-only time mismatch ---

def _pad(t: str) -> str:
    return "0" + t if len(t) == 4 else t  # H:MM -> HH:MM


def notation_only_keys(output: str, expected: dict | None) -> list[str]:
    """Top-level expected keys whose values differ only by a one-digit hour (whole-string H:MM vs HH:MM).

    Counted only on call items whose output has the expected tool name (``name_ok``). Both values must be
    strings that fail ``value_match`` and each must fully match ``[0-9]{1,2}:[0-9]{2}``. Strings inside lists or
    objects are not examined.
    """
    if expected is None or not scoring.score_tool_call(output, expected)["name_ok"]:
        return []
    args = scoring.parse_tool_calls(output)[0]["arguments"]
    keys = []
    for key, exp in expected["arguments"].items():
        act = args.get(key)
        if not (isinstance(exp, str) and isinstance(act, str)) or scoring.value_match(act, exp, key in args):
            continue
        if _TIME.fullmatch(exp) and _TIME.fullmatch(act) and _pad(exp) == _pad(act):
            keys.append(key)
    return keys
