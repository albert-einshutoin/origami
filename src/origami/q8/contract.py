"""Response contract, raw requests and the grammar match (Q8 pre-registration, "Failures stop the run").

Chat requests are sent raw, never through ``serve.generate``: the same path, body and timeout as
``serve.Server.chat``, but posted by ``post_json``, which checks the status code itself (``Server.chat`` does not
expose it). Any exception, a status other than 200 or a body that is not JSON stops the run, and the raw JSON is
checked here before ``with_thinking`` / ``tool_calls_to_text`` build the scored text. ``/apply-template`` and
``/tokenize`` go through the same ``post_json``.
"""

from __future__ import annotations

import json
import math
import urllib.request
from collections.abc import Callable

from origami.q8 import Q8Stop
from origami.tiers import serve


def is_int(x: object) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def is_number(x: object) -> bool:
    return (isinstance(x, (int, float)) and not isinstance(x, bool)) and math.isfinite(x)


def _need(cond: bool, what: str) -> None:
    if not cond:
        raise Q8Stop(f"response contract: {what}")


def _optional(obj: dict, key: str) -> object:
    """An optional field: absent and ``null`` both read as None."""
    return obj.get(key)


def check_chat(resp: object) -> dict:
    """The chat-completion contract. Returns ``choices[0]`` (checked)."""
    _need(isinstance(resp, dict), "body is not a JSON object")
    choices = resp.get("choices")
    _need(isinstance(choices, list) and len(choices) > 0, "choices is not a non-empty list")
    choice = choices[0]
    _need(isinstance(choice, dict), "choices[0] is not an object")
    msg = choice.get("message")
    _need(isinstance(msg, dict), "choices[0].message is not an object")
    _need(isinstance(choice.get("finish_reason"), str), "choices[0].finish_reason is not a string")
    _need("content" in msg and (msg["content"] is None or isinstance(msg["content"], str)),
          "message.content is not a string or null")
    reasoning = _optional(msg, "reasoning_content")
    _need(reasoning is None or isinstance(reasoning, str), "message.reasoning_content is not a string")
    calls = _optional(msg, "tool_calls")
    _need(calls is None or isinstance(calls, list), "message.tool_calls is not a list")
    for call in calls or []:
        _need(isinstance(call, dict), "a tool_calls element is not an object")
        fn = call.get("function")
        _need(isinstance(fn, dict), "tool_calls[].function is not an object")
        _need(isinstance(fn.get("name"), str), "tool_calls[].function.name is not a string")
        _need(isinstance(fn.get("arguments"), (str, dict)), "tool_calls[].function.arguments is not a string or object")
    usage = resp.get("usage")
    _need(isinstance(usage, dict), "usage is not an object")
    _need(is_int(usage.get("prompt_tokens")) and usage["prompt_tokens"] >= 1, "usage.prompt_tokens is not an integer >= 1")
    _need(is_int(usage.get("completion_tokens")) and usage["completion_tokens"] >= 0,
          "usage.completion_tokens is not an integer >= 0")
    timings = resp.get("timings")
    _need(isinstance(timings, dict), "timings is not an object")
    for key in ("prompt_ms", "predicted_ms"):
        _need(is_number(timings.get(key)) and timings[key] >= 0, f"timings.{key} is not a finite number >= 0")
    return choice


def check_verbose(resp: dict) -> dict:
    """``__verbose`` for the check run and R08. Returns it (checked)."""
    v = resp.get("__verbose")
    _need(isinstance(v, dict), "__verbose is not an object")
    _need(isinstance(v.get("prompt"), str), "__verbose.prompt is not a string")
    _need(is_int(v.get("tokens_evaluated")), "__verbose.tokens_evaluated is not an integer")
    _need(isinstance(v.get("generation_settings"), dict), "__verbose.generation_settings is not an object")
    return v


def grammar_match(verbose: dict) -> list:
    """The "Match" rule: lazy tool grammar on this request. Returns the trigger values (recorded)."""
    gs = verbose["generation_settings"]
    if not (isinstance(gs.get("grammar"), str) and gs["grammar"]):
        raise Q8Stop("grammar match: generation_settings.grammar is missing or empty")
    if gs.get("grammar_lazy") is not True:
        raise Q8Stop("grammar match: generation_settings.grammar_lazy is not true")
    if not (isinstance(gs.get("grammar_triggers"), list) and gs["grammar_triggers"]):
        raise Q8Stop("grammar match: generation_settings.grammar_triggers is missing or empty")
    return gs["grammar_triggers"]


CHAT_PATH = "/v1/chat/completions"


def chat(post: Callable[[str, dict], object], body: dict, verbose: bool = False) -> dict:
    """One raw chat request, sent as ``serve.Server.chat`` sends it (same path, body and timeout) but through
    ``post_json`` so that the status code itself is checked: anything but 200, any exception or a body that is
    not JSON stops the run. The reply must then meet the contract."""
    resp = post(CHAT_PATH, body)
    check_chat(resp)
    if verbose:
        check_verbose(resp)
    return resp


def scored_text(resp: dict) -> str:
    """The scored text of a contract-checked reply, built as serve.py builds it for tool items."""
    msg = resp["choices"][0]["message"]
    return serve.tool_calls_to_text(serve.with_thinking(msg.get("content"), msg.get("reasoning_content")),
                                    msg.get("tool_calls"))


def gen_record(resp: dict) -> dict:
    """The fields Q8 keeps from a contract-checked chat reply."""
    usage, timings = resp["usage"], resp["timings"]
    return {"output": scored_text(resp), "finish_reason": resp["choices"][0]["finish_reason"],
            "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
            "prompt_ms": timings["prompt_ms"], "predicted_ms": timings["predicted_ms"]}


def post_json(url: str, path: str, body: dict) -> object:
    """POST to the chat, ``/apply-template`` or ``/tokenize`` path; an exception or a status other than 200
    stops the run."""
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=serve.REQUEST_TIMEOUT_S) as r:
            status, raw = r.status, r.read()
    except Exception as e:
        raise Q8Stop(f"{path} request failed: {type(e).__name__}: {e}") from e
    if status != 200:
        raise Q8Stop(f"{path} returned HTTP {status}")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        raise Q8Stop(f"response contract: {path} body is not JSON") from e


def check_apply_template(resp: object) -> str:
    _need(isinstance(resp, dict) and isinstance(resp.get("prompt"), str), "/apply-template prompt is not a string")
    return resp["prompt"]


def check_tokenize(resp: object) -> list[int]:
    _need(isinstance(resp, dict) and isinstance(resp.get("tokens"), list)
          and all(is_int(t) for t in resp["tokens"]), "/tokenize tokens is not a list of integers")
    return resp["tokens"]
