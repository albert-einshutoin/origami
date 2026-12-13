"""Q8 pre-registered code, tested without a model: fake server replies, fake llama-score, fake processes.

Every stop rule of the Q8 pre-registration has at least one test that shows it raises ``Q8Stop``. No eval item
text is used here; tools and items are synthetic.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import sys
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer

import psutil
import pytest

from origami.evals import scoring
from origami.ffn.llamacpp import BIN
from origami.paths import PROJECT_ROOT
from origami.q8 import SEED, TOOL_CALL_ID, Q8Stop, contract, pick, report, rss, timing, validate

TIMER = {"type": "function", "function": {"name": "set_timer", "description": "t", "parameters": {
    "type": "object", "properties": {"minutes": {"type": "integer"}, "label": {"type": "string"}},
    "required": ["minutes"]}}}
ALARM = {"type": "function", "function": {"name": "set_alarm", "description": "a", "parameters": {
    "type": "object", "properties": {"time": {"type": "string"},
                                     "repeat": {"type": "string", "enum": ["none", "daily"]}},
    "required": ["time"]}}}


def chat_resp(content: str | None = "", tool_calls: list | None = None, verbose: dict | None = None, **over) -> dict:
    msg = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    resp = {"choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 7},
            "timings": {"prompt_ms": 12.5, "predicted_ms": 30.0}}
    if verbose is not None:
        resp["__verbose"] = verbose
    resp.update(over)
    return resp


def call(name: str, args: object) -> dict:
    return {"type": "function", "function": {"name": name, "arguments": args if isinstance(args, str)
                                             else json.dumps(args)}}


def good_verbose(prompt: str = "P", n: int = 3) -> dict:
    return {"prompt": prompt, "tokens_evaluated": n, "generation_settings": {
        "grammar": "root ::= x", "grammar_lazy": True, "grammar_triggers": [{"type": 1, "value": "<tool_call>"}]}}


class FakeServer:
    def __init__(self, replies: list):
        self.replies, self.bodies = list(replies), []

    def chat(self, body: dict) -> dict:
        self.bodies.append(copy.deepcopy(body))
        r = self.replies.pop(0)
        if isinstance(r, BaseException):
            raise r
        return r

    def post(self, path: str, body: dict) -> dict:
        assert path == contract.CHAT_PATH
        return self.chat(body)


# --- response contract (HTTP 200 with a bad body) ---

def test_contract_accepts_well_formed_replies():
    contract.check_chat(chat_resp("hi"))
    contract.check_chat(chat_resp(None, [call("set_timer", {"minutes": 3})]))
    contract.check_chat(chat_resp("", [call("set_timer", {"minutes": 3})] , reasoning_content=None))
    r = chat_resp("x")
    r["choices"][0]["message"]["reasoning_content"] = None  # optional: null allowed
    r["choices"][0]["message"]["tool_calls"] = None
    contract.check_chat(r)
    obj_args = chat_resp(None, [{"function": {"name": "set_timer", "arguments": {"minutes": 1}}}])
    contract.check_chat(obj_args)


def _breach(path: list, value: object):
    r = chat_resp("x", [call("set_timer", {"minutes": 3})])
    node = r
    for k in path[:-1]:
        node = node[k]
    if value is KeyError:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return r


@pytest.mark.parametrize(("path", "value"), [
    (["choices"], []), (["choices"], KeyError), (["choices"], {"a": 1}),
    (["choices", 0], "x"), (["choices", 0, "message"], KeyError), (["choices", 0, "message"], []),
    (["choices", 0, "finish_reason"], None), (["choices", 0, "finish_reason"], KeyError),
    (["choices", 0, "message", "content"], KeyError), (["choices", 0, "message", "content"], 3),
    (["choices", 0, "message", "reasoning_content"], 1),
    (["choices", 0, "message", "tool_calls"], {}), (["choices", 0, "message", "tool_calls", 0], "c"),
    (["choices", 0, "message", "tool_calls", 0, "function"], None),
    (["choices", 0, "message", "tool_calls", 0, "function", "name"], 5),
    (["choices", 0, "message", "tool_calls", 0, "function", "arguments"], 5),
    (["choices", 0, "message", "tool_calls", 0, "function", "arguments"], None),
    (["usage"], KeyError), (["usage", "prompt_tokens"], 0), (["usage", "prompt_tokens"], True),
    (["usage", "prompt_tokens"], 5.0), (["usage", "completion_tokens"], -1), (["usage", "completion_tokens"], None),
    (["timings"], KeyError), (["timings", "prompt_ms"], float("nan")), (["timings", "prompt_ms"], -0.1),
    (["timings", "predicted_ms"], float("inf")), (["timings", "predicted_ms"], "3"),
    (["timings", "predicted_ms"], True),
])
def test_contract_breach_stops(path, value):
    with pytest.raises(Q8Stop, match="response contract"):
        contract.check_chat(_breach(path, value))


def test_contract_body_not_object_stops():
    with pytest.raises(Q8Stop):
        contract.check_chat([1, 2])


@pytest.mark.parametrize("exc", [
    urllib.error.HTTPError("u", 503, "busy", {}, None), urllib.error.URLError("refused"), TimeoutError("t"),
    json.JSONDecodeError("bad", "x", 0), ConnectionResetError(),
])
def test_any_chat_exception_stops_without_error_record(exc, monkeypatch):
    def fail(*a, **k):
        raise exc
    monkeypatch.setattr(contract.urllib.request, "urlopen", fail)
    with pytest.raises(Q8Stop, match="chat/completions request failed"):
        contract.chat(lambda path, body: contract.post_json("http://x", path, body), {"messages": []})


def test_chat_checks_contract_before_scoring():
    with pytest.raises(Q8Stop):
        contract.chat(FakeServer([{"choices": []}]).post, {})


@pytest.mark.parametrize("verbose", [
    None, "x", {"tokens_evaluated": 3, "generation_settings": {}},
    {"prompt": "P", "tokens_evaluated": "3", "generation_settings": {}},
    {"prompt": "P", "tokens_evaluated": True, "generation_settings": {}},
    {"prompt": "P", "tokens_evaluated": 3},
])
def test_verbose_contract_stops(verbose):
    with pytest.raises(Q8Stop):
        contract.chat(FakeServer([chat_resp("x", verbose=verbose)]).post, {}, verbose=True)


@pytest.mark.parametrize(("key", "value"), [
    ("grammar", KeyError), ("grammar", ""), ("grammar", None), ("grammar_lazy", False), ("grammar_lazy", KeyError),
    ("grammar_lazy", 1), ("grammar_triggers", []), ("grammar_triggers", KeyError), ("grammar_triggers", "t"),
])
def test_grammar_match_stops(key, value):
    v = good_verbose()
    if value is KeyError:
        del v["generation_settings"][key]
    else:
        v["generation_settings"][key] = value
    with pytest.raises(Q8Stop, match="grammar match"):
        contract.grammar_match(v)


def test_grammar_match_returns_triggers():
    assert contract.grammar_match(good_verbose()) == [{"type": 1, "value": "<tool_call>"}]


def test_bad_arguments_are_a_model_outcome_not_a_stop():
    resp = chat_resp("", [call("set_timer", "{not json")], finish_reason="length")
    resp["choices"][0]["finish_reason"] = "length"
    rec = contract.gen_record(contract.chat(FakeServer([resp]).post, {}))
    assert "error" not in rec
    assert scoring.score_tool_call(rec["output"], {"name": "set_timer", "arguments": {"minutes": 3}})["exact"] is False


def test_unparsable_content_is_scored_wrong():
    rec = contract.gen_record(chat_resp("<tool_call>{oops"))
    assert scoring.score_tool_call(rec["output"], {"name": "x", "arguments": {}})["parse_ok"] is False


# --- /apply-template and /tokenize ---

@pytest.mark.parametrize("resp", [None, [], {"prompt": 3}, {}])
def test_apply_template_contract_stops(resp):
    with pytest.raises(Q8Stop):
        contract.check_apply_template(resp)


@pytest.mark.parametrize("resp", [{}, {"tokens": "1 2"}, {"tokens": [1, True]}, {"tokens": [1, 2.0]},
                                  {"tokens": [{"id": 1}]}])
def test_tokenize_contract_stops(resp):
    with pytest.raises(Q8Stop):
        contract.check_tokenize(resp)


class _Handler(BaseHTTPRequestHandler):
    status, body = 200, b"{}"

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(type(self).status)
        self.end_headers()
        self.wfile.write(type(self).body)

    def log_message(self, *args):
        pass


@pytest.fixture
def http():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.mark.parametrize(("status", "body", "match"), [
    (201, b'{"tokens": []}', "HTTP 201"), (500, b"{}", "request failed"), (200, b"not json", "not JSON"),
])
def test_post_json_stops(http, status, body, match):
    _Handler.status, _Handler.body = status, body
    with pytest.raises(Q8Stop, match=match):
        contract.post_json(http, "/tokenize", {"content": "x"})


def test_post_json_ok(http):
    _Handler.status, _Handler.body = 200, b'{"tokens": [1, 2]}'
    assert contract.check_tokenize(contract.post_json(http, "/tokenize", {"content": "x"})) == [1, 2]


def test_post_json_connection_failure_stops():
    with pytest.raises(Q8Stop):
        contract.post_json("http://127.0.0.1:9", "/tokenize", {})


# --- R16 pick ---

PROMPT, PIDS = "<prompt>", [10, 11, 12]


class FakeTok:
    """``/apply-template`` returns PROMPT; ``/tokenize`` maps texts to ids, with optional faults."""

    def __init__(self, faults: dict | None = None):
        self.faults, self.calls = faults or {}, []

    def __call__(self, path: str, body: dict):
        self.calls.append((path, body))
        if path == "/apply-template":
            return {"prompt": PROMPT}
        assert body["add_special"] is True and body["parse_special"] is True
        text = body["content"]
        if text in self.faults:
            return {"tokens": self.faults[text]}
        if text == PROMPT:
            return {"tokens": PIDS}
        if text == PROMPT + "<tool_call>":
            return {"tokens": PIDS + [TOOL_CALL_ID]}
        name = text[len(PROMPT + '<tool_call>\n{"name": "'):-2]
        return {"tokens": PIDS + [TOOL_CALL_ID, 198, 1000 + len(name), 7]}


class FakeScorer:
    def __init__(self, lps: list[float]):
        self.lps, self.calls = list(lps), []

    def score(self, ids, start):
        self.calls.append((ids, start))
        return self.lps.pop(0)


def test_candidate_suffix_format():
    assert pick.candidate_suffix("set_timer") == '<tool_call>\n{"name": "set_timer",'


def test_pick_scores_k_plus_one_passes_from_n():
    sc = FakeScorer([math.log(0.3), -2.0, -0.1])
    p = pick.pick(FakeTok(), sc, {"messages": []}, ["set_timer", "set_alarm"])
    assert p.choice == "set_alarm" and p.n_prompt == 3 and len(sc.calls) == 3
    assert sc.calls[0] == (PIDS + [TOOL_CALL_ID], 3)
    assert all(start == 3 and ids[:3] == PIDS and ids[3] == TOOL_CALL_ID for ids, start in sc.calls)
    assert [o for o, _ in p.scores] == [None, "set_timer", "set_alarm"]
    assert p.scores[0][1] == pytest.approx(math.log(0.7))


def test_pick_no_call_wins():
    p = pick.pick(FakeTok(), FakeScorer([math.log(0.01), -3.0, -4.0]), {}, ["set_timer", "set_alarm"])
    assert p.choice is None


@pytest.mark.parametrize(("options", "want"), [
    ([(None, -1.0), ("a", -1.0), ("b", -2.0)], None),  # tie: "no call" first
    ([(None, -5.0), ("a", -1.0), ("b", -1.0)], "a"),  # tie between tools: item order
    ([(None, -math.inf), ("a", -9.0), ("b", -8.0)], "b"),
    ([(None, -0.1), ("a", -0.2)], None),
])
def test_argmax_tie_order(options, want):
    assert pick.argmax(options) == want


def test_no_call_score_at_zero_is_minus_inf():
    assert pick.no_call_score(0.0) == -math.inf
    assert pick.no_call_score(math.log(0.25)) == pytest.approx(math.log(0.75))


@pytest.mark.parametrize(("joined", "no_call"), [
    ([10, 11, 99, TOOL_CALL_ID], False),  # prefix mismatch (merge across the join)
    ([10, 11, 12, 5, 6], False),  # next id is not <tool_call>
    ([10, 11, 12], False),  # nothing after the prompt
    ([1, 10, 11, 12, TOOL_CALL_ID], False),  # BOS added
    ([10, 11, 12, TOOL_CALL_ID, 5], True),  # no-call sequence longer than prompt + [151657]
    ([10, 11, 13, TOOL_CALL_ID], True),
])
def test_join_check_stops(joined, no_call):
    with pytest.raises(Q8Stop, match="join check"):
        pick.join_check(PIDS, joined, no_call)


def test_join_check_returns_continuation():
    assert pick.join_check(PIDS, PIDS + [TOOL_CALL_ID, 5, 6], False) == [TOOL_CALL_ID, 5, 6]
    assert pick.join_check(PIDS, PIDS + [TOOL_CALL_ID], True) == [TOOL_CALL_ID]


def test_pick_stops_on_join_failure():
    tok = FakeTok({PROMPT + pick.candidate_suffix("set_alarm"): [10, 11, 77, TOOL_CALL_ID, 5]})
    with pytest.raises(Q8Stop, match="join check"):
        pick.pick(tok, FakeScorer([-1.0, -1.0, -1.0]), {}, ["set_timer", "set_alarm"])


def test_prompt_check_i_stops():
    pick.check_prompt_count(3, 3)
    with pytest.raises(Q8Stop, match=r"prompt check \(i\)"):
        pick.check_prompt_count(3, 4)


def test_prompt_check_ii_stops():
    pick.check_prompt_verbose(good_verbose("P", 3), "P", 3)
    with pytest.raises(Q8Stop, match=r"prompt check \(ii\)"):
        pick.check_prompt_verbose(good_verbose("P", 4), "P", 3)
    with pytest.raises(Q8Stop, match=r"prompt check \(ii\)"):
        pick.check_prompt_verbose(good_verbose("<bos>P", 3), "P", 3)


@pytest.mark.parametrize(("line", "match"), [
    (None, "exited"), ("not json", "not JSON"), ('{"error": "boom"}', "error"), ('{"n": 2}', "lacks"),
    ('{"logprob": -1.0}', "lacks"), ('{"logprob": NaN, "n": 2}', "not finite"), ('{"logprob": 0.5, "n": 2}', "> 0"),
    ('{"logprob": "x", "n": 2}', "not finite"), ('{"logprob": -1.0, "n": 3}', "differs"),
    ('{"logprob": -1.0, "n": true}', "differs"), ("[1]", "not an object"),
])
def test_score_reply_stops(line, match):
    with pytest.raises(Q8Stop, match=match):
        pick.check_score_reply(line, 2)


def test_score_reply_ok_including_zero():
    assert pick.check_score_reply('{"logprob": -1.5, "n": 2, "greedy": false}', 2) == -1.5
    assert pick.check_score_reply('{"logprob": 0.0, "n": 1, "greedy": true}', 1) == 0.0


FAKE_SCORER = r"""
import json, sys, time
mode = sys.argv[1]
for line in sys.stdin:
    req = json.loads(line)
    if req["op"] == "info":
        print(json.dumps({"add_bos": False, "bos": 1, "eos": 2, "n_vocab": 9, "n_ctx": 4096}), flush=True)
    elif mode == "ok":
        print(json.dumps({"logprob": -1.0, "n": len(req["ids"]) - req["from"], "greedy": False}), flush=True)
    elif mode == "hang":
        time.sleep(30)
    elif mode == "exit":
        sys.exit(0)
"""


@pytest.mark.parametrize(("mode", "match"), [("hang", "no reply within"), ("exit", "exited")])
def test_score_client_deadline_and_exit_stop(mode, match):
    with pick.ScoreClient([sys.executable, "-c", FAKE_SCORER, mode], deadline_s=1.0) as sc:
        assert sc.info["n_ctx"] == 4096
        with pytest.raises(Q8Stop, match=match):
            sc.score([1, 2, TOOL_CALL_ID], 2)


def test_score_client_ok():
    with pick.ScoreClient([sys.executable, "-c", FAKE_SCORER, "ok"], deadline_s=5.0) as sc:
        assert sc.score([1, 2, 3, 4], 2) == -1.0


def test_argument_body_offers_only_the_picked_tool():
    body = {"messages": [], "tools": [TIMER, ALARM], "max_tokens": 128}
    out = pick.argument_body(body, ALARM)
    assert out["tools"] == [ALARM] and "tool_choice" not in out and body["tools"] == [TIMER, ALARM]


EXP = {"name": "set_alarm", "arguments": {"time": "06:30"}}
ARG_OK = {"parse_ok": True, "decision_ok": True, "name_ok": True, "exact": True}
ARG_NONE = {"parse_ok": True, "decision_ok": False, "name_ok": False, "exact": False}
ARG_BADV = {"parse_ok": True, "decision_ok": True, "name_ok": True, "exact": False}


@pytest.mark.parametrize(("choice", "expected", "arg", "want"), [
    ("set_alarm", EXP, ARG_OK, (True, True, True)),
    ("set_alarm", EXP, ARG_NONE, (True, True, False)),  # argument stage returned no call: tool exact wrong
    ("set_alarm", EXP, ARG_BADV, (True, True, False)),
    ("set_timer", EXP, ARG_OK, (True, False, False)),
    (None, EXP, None, (False, False, False)),
    (None, None, None, (True, True, True)),
    ("set_alarm", None, ARG_OK, (False, False, False)),  # no-call item, a tool picked: wrong whatever the args
])
def test_pick_tool_exact_composition(choice, expected, arg, want):
    s = pick.pick_scores(choice, expected, arg)
    assert (s["decision_ok"], s["name_ok"], s["exact"]) == want


# --- R08 validator and retry ---

def out_call(name: str, args: dict) -> str:
    return "<tool_call>" + json.dumps({"name": name, "arguments": args}) + "</tool_call>"


@pytest.mark.parametrize(("output", "want"), [
    ("plain answer", []),  # parsed no-call passes
    ("<tool_call>{bad", ["V1"]),
    (out_call("set_timer", {"minutes": 3}) + out_call("set_timer", {"minutes": 4}), ["V2"]),
    (out_call("set_volume", {"x": 1}), ["V3"]),
    (out_call("set_timer", {}), ["V4 minutes"]),
    (out_call("set_timer", {"minutes": 3, "color": "red"}), ["V5 color"]),
    (out_call("set_timer", {"minutes": "3"}), ["V6 minutes"]),
    (out_call("set_timer", {"minutes": True}), ["V6 minutes"]),
    (out_call("set_timer", {"minutes": 3.0}), ["V6 minutes"]),
    (out_call("set_alarm", {"time": "6:30", "repeat": "weekly"}), ["V7 repeat"]),
    (out_call("set_alarm", {"repeat": 1}), ["V4 time", "V6 repeat", "V7 repeat"]),
    (out_call("set_alarm", {"time": "6:30"}), []),  # schema-valid time notation: no retry
    (out_call("set_timer", {"minutes": 3, "label": "x"}), []),
])
def test_validator(output, want):
    assert validate.validate(output, [TIMER, ALARM]) == want


def test_retry_message_text():
    assert validate.retry_message(["V4 minutes", "V6 label"]) == (
        "The previous reply failed these checks: V4 minutes, V6 label. Reply again with at most one valid tool call.")


def test_r08_retry_once_with_history_and_verbose():
    first = chat_resp("", [call("set_timer", {"label": "x"})], verbose=good_verbose())
    second = chat_resp("", [call("set_timer", {"minutes": 3})], verbose=good_verbose())
    srv = FakeServer([first, second])
    body = {"messages": [{"role": "user", "content": "u"}], "tools": [TIMER]}
    out = validate.r08_item(lambda b: contract.chat(srv.post, b), body, [TIMER],
                            {"name": "set_timer", "arguments": {"minutes": 3}})
    assert out["retried"] and out["repaired"] and out["first_fails"] == ["V4 minutes"]
    assert all(b["verbose"] is True for b in srv.bodies) and len(srv.bodies) == 2
    hist = srv.bodies[1]["messages"]
    assert hist[0] == body["messages"][0] and hist[1]["role"] == "assistant"
    assert hist[1]["content"] == out["first"]["output"] and hist[2]["content"].startswith("The previous reply")
    assert "verbose" not in body


def test_r08_no_retry_when_valid_and_retry_output_is_final():
    srv = FakeServer([chat_resp("plain", verbose=good_verbose())])
    out = validate.r08_item(lambda b: contract.chat(srv.post, b), {"messages": []}, [TIMER], None)
    assert not out["retried"] and len(srv.bodies) == 1
    bad = chat_resp("", [call("nope", {})], verbose=good_verbose())
    srv = FakeServer([bad, copy.deepcopy(bad)])
    out = validate.r08_item(lambda b: contract.chat(srv.post, b), {"messages": []}, [TIMER], None)
    assert out["retried"] and len(srv.bodies) == 2 and not out["final_score"]["exact"]


@pytest.mark.parametrize("which", [0, 1])
def test_r08_grammar_gate_stops_on_first_or_retry(which):
    v_bad = good_verbose()
    v_bad["generation_settings"]["grammar_lazy"] = False
    replies = [chat_resp("", [call("set_timer", {})], verbose=good_verbose()),
               chat_resp("x", verbose=good_verbose())]
    replies[which]["__verbose"] = v_bad
    srv = FakeServer(replies)
    with pytest.raises(Q8Stop, match="grammar match"):
        validate.r08_item(lambda b: contract.chat(srv.post, b), {"messages": []}, [TIMER], None)


def test_r08_missing_verbose_stops():
    srv = FakeServer([chat_resp("x")])
    with pytest.raises(Q8Stop):
        validate.plain_item(lambda b: contract.chat(srv.post, b), {"messages": []}, None)


# --- notation-only count ---

@pytest.mark.parametrize(("actual", "expected_args", "want"), [
    ({"time": "6:30"}, {"time": "06:30"}, ["time"]),
    ({"time": "06:30"}, {"time": "6:30"}, ["time"]),
    ({"time": "06:30"}, {"time": "06:30"}, []),  # equal: not a mismatch
    ({"time": "6:30"}, {"time": "07:30"}, []),  # a real error
    ({"time": "at 6:30"}, {"time": "06:30"}, []),  # substring: not counted
    ({"time": "6:30 am"}, {"time": "06:30"}, []),
    ({"time": 630}, {"time": "06:30"}, []),  # not a string
    ({"time": ["6:30"]}, {"time": ["06:30"]}, []),  # composite: not examined
    ({"time": "6:30", "label": "x"}, {"time": "06:30", "label": "y"}, ["time"]),  # other errors don't exclude
])
def test_notation_only(actual, expected_args, want):
    out = out_call("set_alarm", actual)
    assert validate.notation_only_keys(out, {"name": "set_alarm", "arguments": expected_args}) == want


def test_notation_only_needs_name_ok():
    assert validate.notation_only_keys(out_call("set_timer", {"time": "6:30"}),
                                       {"name": "set_alarm", "arguments": {"time": "06:30"}}) == []
    assert validate.notation_only_keys("no call", None) == []


# --- schedule, timing, sessions ---

IDS = [f"it-{i:03d}" for i in range(200)]


def test_schedule_draws_in_registered_order():
    s = timing.schedule(1, IDS)
    rng = __import__("random").Random(SEED + 1)
    arms = ["E00", "E01"]
    rng.shuffle(arms)
    items = list(IDS)
    rng.shuffle(items)
    assert s.arm_order == tuple(arms) and s.blocks[0] == tuple(items[:20])
    assert len(s.blocks) == 10 and all(len(b) == 20 for b in s.blocks)
    assert sorted(i for b in s.blocks for i in b) == IDS
    assert all(sorted(o) == ["generation", "pick"] for o in s.method_orders)
    assert timing.schedule(1, IDS) == s and timing.schedule(2, IDS) != s


def test_schedule_rejects_bad_input():
    with pytest.raises(ValueError):
        timing.schedule(3, IDS)
    with pytest.raises(ValueError):
        timing.schedule(1, IDS[:199])


@pytest.mark.parametrize("t", [0, 0.0, -1.0, float("nan"), float("inf"), None, True, "1"])
def test_invalid_time_stops(t):
    with pytest.raises(Q8Stop, match="invalid time"):
        timing.check_time(t)


def test_timed_uses_one_span():
    ticks = iter([10.0, 10.25])
    out, t = timing.timed(lambda: "r", clock=lambda: next(ticks))
    assert (out, t) == ("r", 0.25)
    ticks = iter([1.0, 1.0])
    with pytest.raises(Q8Stop):
        timing.timed(lambda: "r", clock=lambda: next(ticks))


def _times(skip: tuple | None = None, bad: tuple | None = None) -> dict:
    d = {(s, a, m, i): 0.5 for s in (1, 2) for a in timing.ARMS for m in ("generation", "pick") for i in IDS[:3]}
    if skip:
        del d[skip]
    if bad:
        d[bad] = float("nan")
    return d


def test_complete_times():
    timing.check_complete_times(_times(), IDS[:3])
    with pytest.raises(Q8Stop, match="missing time"):
        timing.check_complete_times(_times(skip=(2, "E01", "pick", IDS[1])), IDS[:3])
    with pytest.raises(Q8Stop, match="invalid time"):
        timing.check_complete_times(_times(bad=(1, "E00", "generation", IDS[0])), IDS[:3])


def _srec(method: str, **kw) -> dict:
    base = {"method": method, "output": "o", "choice": "set_timer", "argument": {"output": "a"}}
    return {**base, **kw}


def test_session_match_passes_and_mismatch_stops():
    s1 = {("E00", "generation", "x"): _srec("generation"), ("E00", "pick", "x"): _srec("pick")}
    timing.check_sessions(s1, copy.deepcopy(s1))
    for change in [{("E00", "generation", "x"): _srec("generation", output="o ")},
                   {("E00", "pick", "x"): _srec("pick", choice=None, argument=None)},
                   {("E00", "pick", "x"): _srec("pick", argument={"output": "b"})}]:
        s2 = {**s1, **change}
        with pytest.raises(Q8Stop, match="session mismatch: 1 differences"):
            timing.check_sessions(s1, s2)
    with pytest.raises(Q8Stop, match="session mismatch"):
        timing.check_sessions(s1, {k: v for k, v in s1.items() if k[1] == "pick"})


def test_session_mismatch_reports_item_method_arm():
    s1 = {("E01", "generation", "x"): _srec("generation")}
    diffs = timing.session_mismatches(s1, {("E01", "generation", "x"): _srec("generation", output="z")})
    assert diffs == [{"arm": "E01", "method": "generation", "id": "x"}]


# --- statistics ---

def test_rate_zero_denominator_is_na():
    assert report.rate(0, 0) == {"k": 0, "n": 0, "value": "n/a (0/0)"}
    assert report.rate(1, 4)["value"] == 0.25


def test_conditional_rates_na_denominators():
    expected = {"a": {"name": "set_timer", "arguments": {"minutes": 3}}, "b": None}
    gen = {i: {"output": "no call", "score": scoring.score_tool_call("no call", expected[i])} for i in expected}
    pk = {i: {"choice": None, "score": pick.pick_scores(None, expected[i], None)} for i in expected}
    out = report.conditional_rates(gen, pk, expected)
    assert out["name_given_one_call"]["generation"]["value"] == report.NA
    assert out["name_given_one_call"]["pick"]["value"] == report.NA
    assert out["exact_given_right_name"]["pick"]["value"] == report.NA


def test_tool_exact_counts_every_item_including_no_call():
    """F3: tool exact per method is over all items as l.1432 defines it, the no-call items included."""
    e = {"name": "set_timer", "arguments": {"minutes": 3}}
    expected = {"a": e, "b": None, "c": None}
    outs = {"a": "x", "b": "no call", "c": out_call("set_timer", {"minutes": 3})}
    gen = {i: {"output": o, "score": scoring.score_tool_call(o, expected[i])} for i, o in outs.items()}
    pk = {"a": {"choice": "set_timer", "score": pick.pick_scores("set_timer", e, ARG_NONE)},
          "b": {"choice": None, "score": pick.pick_scores(None, None, None)},
          "c": {"choice": None, "score": pick.pick_scores(None, None, None)}}
    out = report.conditional_rates(gen, pk, expected)
    assert out["tool_exact"]["generation"] == {"k": 1, "n": 3, "value": 1 / 3}
    assert out["tool_exact"]["pick"] == {"k": 2, "n": 3, "value": 2 / 3}


def test_conditional_rates_denominators():
    e = {"name": "set_timer", "arguments": {"minutes": 3}}
    expected = {"a": e, "b": e, "c": e}
    outs = {"a": out_call("set_timer", {"minutes": 3}), "b": out_call("set_alarm", {"time": "1"}), "c": "x"}
    gen = {i: {"output": o, "score": scoring.score_tool_call(o, e)} for i, o in outs.items()}
    pk = {"a": {"choice": "set_timer", "score": pick.pick_scores("set_timer", e, ARG_NONE)},
          "b": {"choice": "set_alarm", "score": pick.pick_scores("set_alarm", e, ARG_OK)},
          "c": {"choice": None, "score": pick.pick_scores(None, e, None)}}
    out = report.conditional_rates(gen, pk, expected)
    assert out["name_given_one_call"]["generation"] == {"k": 1, "n": 2, "value": 0.5}
    assert out["name_given_one_call"]["pick"] == {"k": 1, "n": 2, "value": 0.5}
    assert out["exact_given_right_name"]["pick"] == {"k": 0, "n": 1, "value": 0.0}
    assert out["exact_given_right_name"]["generation"] == {"k": 1, "n": 1, "value": 1.0}


def test_server_time_ratio_na_when_generation_sum_zero():
    out = report.server_time({"a": (0.0, 0.0)}, {"a": (0.0, 0.0)})
    assert out["ratio_of_sums"] == "n/a"
    out = report.server_time({"a": (10.0, 30.0), "b": (2.0, 2.0)}, {"a": (0.0, 0.0), "b": (4.0, 6.0)})
    assert out["generation"]["sum_ms"] == 22.0 and out["pick"]["sum_ms"] == 5.0
    assert out["ratio_of_sums"] == pytest.approx(5 / 22)


def test_paired_endpoint_verdicts():
    n = 200
    same = [True] * 150 + [False] * 50
    assert report.paired_endpoint(same, same)["verdict"] == "PASS"
    worse = [True] * 150 + [False] * 50
    assert report.paired_endpoint([True] * n, worse)["verdict"] == "FAIL"
    mid = [True] * 192 + [False] * 8
    assert report.paired_endpoint([True] * n, mid)["verdict"] == "INCONCLUSIVE"
    r = report.paired_endpoint([True] * 30, [False] * 30, report_only=True)
    assert r["report_only"] and r["d"] == 1.0


def test_ratio_endpoint_interval_and_verdicts():
    gen = {f"i{k}": (1.0, 1.0) for k in range(200)}
    fast = {f"i{k}": (0.1 * (1 + 0.01 * (k % 3)), 0.1) for k in range(200)}
    r = report.ratio_endpoint(gen, fast)
    assert r["verdict"] == "PASS" and r["hi"] <= 0.2
    slow = {k: (0.5, 0.5 + 0.001 * int(k[1:])) for k in gen}
    assert report.ratio_endpoint(gen, slow)["verdict"] == "FAIL"
    lnr = [math.log(0.1 * (1 + 0.01 * (k % 3) + 1) / 2 / 1.0 * 2 / 2) for k in range(200)]
    m = sum(lnr) / 200
    assert r["geomean"] == pytest.approx(math.exp(m))
    around = {f"i{k}": (0.2 * (1.5 if k % 2 else 0.6), 0.2 * (1.5 if k % 2 else 0.6)) for k in range(200)}
    assert report.ratio_endpoint(gen, around)["verdict"] == "INCONCLUSIVE"


def test_ratio_interval_formula():
    gen = {"a": (2.0, 2.0), "b": (1.0, 1.0), "c": (1.0, 3.0)}
    pk = {"a": (1.0, 1.0), "b": (0.5, 0.5), "c": (0.2, 0.2)}
    ln = [math.log(0.5), math.log(0.5), math.log(0.1)]
    m = sum(ln) / 3
    sd = math.sqrt(sum((x - m) ** 2 for x in ln) / 2)
    r = report.ratio_endpoint(gen, pk)
    assert r["lo"] == pytest.approx(math.exp(m - 1.96 * sd / math.sqrt(3)))
    assert r["hi"] == pytest.approx(math.exp(m + 1.96 * sd / math.sqrt(3)))


@pytest.mark.parametrize(("vs", "want"), [
    (["PASS", "PASS", "PASS"], "PASS"), (["PASS", "INCONCLUSIVE", "PASS"], "INCONCLUSIVE"),
    (["PASS", "PASS", "FAIL"], "FAIL"), (["FAIL", "INCONCLUSIVE", "PASS"], "FAIL"),
])
def test_arm_verdict(vs, want):
    assert report.arm_verdict(vs) == want


def test_step0_split():
    e = {"name": "set_timer", "arguments": {"minutes": 3}}
    expected = {"a": e, "b": e, "c": e, "d": e, "e": None}
    outs = {"a": "no call", "b": out_call("set_timer", {"minutes": 3}) * 2, "c": "<tool_call>{x",
            "d": out_call("set_timer", {"minutes": 3}), "e": "fine"}
    recs = [{"id": i, "category": "tool_calling", "output": o, "score": scoring.score_tool_call(o, expected[i])}
            for i, o in outs.items()] + [{"id": "z", "category": "extraction"}]
    out = report.step0_split(recs, expected)
    assert out["missed"] == {"no_call": 1, "more_than_one": 1, "parse_failure": 1}
    assert out["name_given_call"] == {"k": 1, "n": 1, "value": 1.0}
    assert out["no_call_right"] == {"k": 1, "n": 1, "value": 1.0}
    with pytest.raises(ValueError):
        report.step0_split(recs[:-2], expected)


def test_r08_summary():
    items = {"a": {"repaired": True, "retried": True, "first_score": {"exact": False}, "final_score": {"exact": True}},
             "b": {"repaired": False, "retried": False, "first_score": {"exact": True}, "final_score": {"exact": True}}}
    out = report.r08_summary(items, plain_peak=1000, r08_peak=1300)
    assert out["repaired"] == {"count": 1, "ids": ["a"]} and out["extra_ram_bytes"] == 300


# --- same-tick RSS sampler ---

class FakeProc:
    def __init__(self, rss_seq: list, pid: int = 1, running: bool = True, status: str = "running"):
        self.seq, self.pid, self.running, self._status = list(rss_seq), pid, running, status

    def is_running(self):
        return self.running

    def status(self):
        return self._status

    def memory_info(self):
        v = self.seq.pop(0) if len(self.seq) > 1 else self.seq[0]
        if isinstance(v, BaseException):
            raise v
        return type("M", (), {"rss": v})()


def test_same_tick_max_is_max_of_sums():
    s = rss.SameTickSampler(FakeProc([10, 1, 4]), FakeProc([1, 10, 4]))
    for _ in range(3):
        s.tick()
    assert s.peak_sum == 11 and s.peak_client == 10 and s.peak_server == 10 and s.samples == 3


@pytest.mark.parametrize("server", [
    FakeProc([psutil.NoSuchProcess(1)]), FakeProc([psutil.AccessDenied(1)]), FakeProc([5], running=False),
    FakeProc([5], status=psutil.STATUS_ZOMBIE), FakeProc([RuntimeError("thread")]),
])
def test_sampler_failure_stops(server):
    with pytest.raises(Q8Stop, match="memory sampling"):
        with rss.SameTickSampler(FakeProc([5]), server, interval_s=0.001):
            pass


def test_sampler_zero_samples_stops():
    s = rss.SameTickSampler(FakeProc([5]), FakeProc([5]))
    with pytest.raises(Q8Stop, match="zero samples"):
        s.check()


def test_sampler_raise_if_failed_between_requests():
    s = rss.SameTickSampler(FakeProc([5]), FakeProc([psutil.NoSuchProcess(1)]), interval_s=0.001)
    s.__enter__()
    s._thread.join(timeout=5)
    with pytest.raises(Q8Stop):
        s.raise_if_failed()
    s._stop.set()


def test_sampler_real_processes():
    me = psutil.Process()
    with rss.SameTickSampler(me, me, interval_s=0.001) as s:
        __import__("time").sleep(0.05)
    assert s.samples > 0 and s.peak_sum >= 2 * min(s.peak_client, s.peak_server) > 0


# --- runner ---

def _runner():
    spec = importlib.util.spec_from_file_location("q8_run", PROJECT_ROOT / "scripts" / "q8_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_runner_stop_writes_reason_and_refuses_later_stages(tmp_path, monkeypatch):
    q8 = _runner()
    monkeypatch.setattr(q8, "OUT", tmp_path)

    def boom():
        raise Q8Stop("session mismatch: 1 differences")

    monkeypatch.setattr(q8, "stage_stats", boom)
    assert q8.main(["stats"]) == 3
    stopped = json.loads((tmp_path / "stopped.json").read_text())
    assert stopped["stage"] == "stats" and "session mismatch" in stopped["reason"]
    assert q8.main(["session", "1"]) == 3  # a stopped run is not continued
    assert json.loads((tmp_path / "stopped.json").read_text())["reason"] == stopped["reason"]


def test_runner_server_start_failure_stops(monkeypatch, tmp_path):
    q8 = _runner()

    class Dead:
        def __init__(self, *a):
            pass

        def __enter__(self):
            raise RuntimeError("llama-server exited with 1")

        def __exit__(self, *a):
            pass

    monkeypatch.setattr(q8.serve, "Server", Dead)
    with pytest.raises(Q8Stop, match="server load"):
        with q8.Arm("E00", tmp_path / "x.log"):
            pass


def test_runner_session_needs_passed_gate(tmp_path, monkeypatch):
    q8 = _runner()
    monkeypatch.setattr(q8, "OUT", tmp_path)
    monkeypatch.setattr(q8, "_check_pins", lambda: None)
    with pytest.raises(Q8Stop, match="grammar and prompt check"):
        q8.stage_session(1)


class FakeArm:
    arm = "E00"

    def __init__(self, replies):
        self.server = FakeServer(replies)
        self.tok = FakeTok()

    def post(self, path, body):
        if path == contract.CHAT_PATH:
            return self.server.post(path, body)
        return self.tok(path, body)

    def chat(self, body):
        return contract.chat(self.post, body)


def test_runner_argument_request_sent_on_no_call_item_when_tool_picked(monkeypatch):
    q8 = _runner()
    monkeypatch.setattr(q8, "_body", lambda item, s: {"messages": [], "tools": [TIMER, ALARM]})
    monkeypatch.setattr(q8, "_offered", lambda item, s: [TIMER, ALARM])
    arm = FakeArm([chat_resp("", [call("set_alarm", {"time": "6:30"})])])
    rec = q8.run_pick(arm, FakeScorer([math.log(0.9), -5.0, -0.01]), {"id": "x", "expected": None}, "eval")
    assert rec["choice"] == "set_alarm" and rec["argument"] is not None
    assert arm.server.bodies[0]["tools"] == [ALARM] and rec["server_ms"] == 42.5
    assert rec["score"] == {"decision_ok": False, "name_ok": False, "exact": False}
    rec = q8.run_pick(FakeArm([]), FakeScorer([math.log(0.01), -5.0, -6.0]), {"id": "y", "expected": None}, "eval")
    assert rec["choice"] is None and rec["argument"] is None and rec["server_ms"] == 0.0


def test_runner_prompt_check_i_stops():
    q8 = _runner()
    q8._prompt_check({"generation/x": {"prompt_tokens": 50}}, "x")  # pick not yet run: nothing to check
    with pytest.raises(Q8Stop, match=r"prompt check \(i\)"):
        q8._prompt_check({"generation/x": {"prompt_tokens": 50}, "pick/x": {"n_prompt": 49}}, "x")


def test_runner_gate_item(monkeypatch):
    q8 = _runner()
    monkeypatch.setattr(q8, "_body", lambda item, s: {"messages": [], "tools": [TIMER, ALARM]})
    monkeypatch.setattr(q8, "_offered", lambda item, s: [TIMER, ALARM])
    replies = [chat_resp("", verbose=good_verbose(PROMPT, 3)) for _ in range(3)]
    arm = FakeArm(replies)
    trig: set = set()
    q8._gate_item(arm, {"id": "x"}, "eval", trig)
    assert len(arm.server.bodies) == 3 and all(b["verbose"] and b["max_tokens"] == 1 for b in arm.server.bodies)
    assert [len(b["tools"]) for b in arm.server.bodies] == [2, 1, 1] and len(trig) == 1
    bad = [chat_resp("", verbose=good_verbose(PROMPT, 3)), chat_resp("", verbose={**good_verbose(), "prompt": "Q"})]
    bad[1]["__verbose"]["generation_settings"] = {"grammar": "", "grammar_lazy": True, "grammar_triggers": [1]}
    with pytest.raises(Q8Stop, match="grammar match"):
        q8._gate_item(FakeArm(bad), {"id": "x"}, "eval", set())
    with pytest.raises(Q8Stop, match=r"prompt check \(ii\)"):
        q8._gate_item(FakeArm([chat_resp("", verbose=good_verbose(PROMPT, 4))]), {"id": "x"}, "eval", set())


def test_runner_never_calls_serve_generate():
    src = (PROJECT_ROOT / "scripts" / "q8_run.py").read_text() + "".join(
        p.read_text() for p in (PROJECT_ROOT / "src" / "origami" / "q8").glob("*.py"))
    import re
    assert not re.search(r"\bgenerate\(", src)  # raw Server.chat only
    assert not re.search(r"[\"']error[\"']\s*:", src)  # no error records are written


@pytest.mark.skipif(not (BIN.parent.parent / ".git").exists(), reason="local llama.cpp build absent")
def test_runner_pin_mismatch_stops(tmp_path, monkeypatch):
    q8 = _runner()
    f = tmp_path / "m.gguf"
    f.write_bytes(b"x")
    monkeypatch.setattr(q8, "rel", lambda p: p.name)
    monkeypatch.setattr(q8, "PINS", {f: report.sha256(f)})
    q8._check_pins()
    monkeypatch.setattr(q8, "PINS", {f: "0" * 64})
    with pytest.raises(Q8Stop, match="pin mismatch"):
        q8._check_pins()


# --- codex verify of 98ca33b: F1-F3, N1-N5 ---

GATE_EXP = {"eval_v2": {"v1": ["<all tools>", "set_timer", "set_alarm"]}, "eval": {"c1": ["<all tools>", "set_timer"]}}


def _gate_record(**over) -> dict:
    rec = {arm: {"ok": True, "grammar_triggers": ["t"], "checked": copy.deepcopy(GATE_EXP)} for arm in timing.ARMS}
    rec.update(over)
    return rec


def test_check_gate_full_record_passes():
    q8 = _runner()
    assert q8.ALL_TOOLS == "<all tools>"
    q8.check_gate(_gate_record(), GATE_EXP)


@pytest.mark.parametrize("record", [
    {}, [], None, _gate_record(E01=None), {"E00": _gate_record()["E00"]},
    {**_gate_record(), "E02": _gate_record()["E00"]},
])
def test_check_gate_empty_or_missing_arm_stops(record):
    q8 = _runner()
    with pytest.raises(Q8Stop, match="grammar and prompt check"):
        q8.check_gate(record, GATE_EXP)


@pytest.mark.parametrize("mutate", [
    lambda c: c.pop("eval"),  # a whole set missing
    lambda c: c["eval_v2"].pop("v1"),  # an item missing
    lambda c: c["eval_v2"]["v1"].pop(),  # a single-tool body missing
    lambda c: c["eval"]["c1"].pop(0),  # the all-tools body missing
    lambda c: c["eval"].update(x=["<all tools>"]),  # an extra item is not the registered set either
])
def test_check_gate_missing_set_item_or_body_stops(mutate):
    q8 = _runner()
    rec = _gate_record()
    mutate(rec["E01"]["checked"])
    with pytest.raises(Q8Stop, match="does not cover"):
        q8.check_gate(rec, GATE_EXP)


@pytest.mark.parametrize("arm_rec", [
    {"ok": False, "grammar_triggers": ["t"], "checked": GATE_EXP}, {"ok": True, "grammar_triggers": [],
                                                                    "checked": GATE_EXP},
    {"grammar_triggers": ["t"], "checked": GATE_EXP}, {"ok": "true", "grammar_triggers": ["t"], "checked": GATE_EXP},
])
def test_check_gate_arm_not_passed_stops(arm_rec):
    q8 = _runner()
    with pytest.raises(Q8Stop, match="E00 did not pass"):
        q8.check_gate(_gate_record(E00=arm_rec), GATE_EXP)


@pytest.mark.parametrize(("text", "match"), [
    ("{}", "arms are not exactly"), ("not json", "not JSON"),
    (json.dumps({"E00": {"ok": True, "grammar_triggers": ["t"], "checked": GATE_EXP}}), "arms are not exactly"),
    (json.dumps(_gate_record(E00={"ok": True, "grammar_triggers": ["t"], "checked": {"eval_v2": {}, "eval": {}}})),
     "does not cover"),
])
def test_runner_session_stops_on_empty_or_partial_gate_file(tmp_path, monkeypatch, text, match):
    q8 = _runner()
    monkeypatch.setattr(q8, "OUT", tmp_path)
    monkeypatch.setattr(q8, "_check_pins", lambda: None)
    monkeypatch.setattr(q8, "_gate_expected", lambda: GATE_EXP)
    monkeypatch.setattr(q8, "Arm", None)  # never reached: no server starts
    (tmp_path / "grammar_check.json").write_text(text)
    with pytest.raises(Q8Stop, match=match):
        q8.stage_session(1)


def test_runner_gate_item_returns_the_bodies_checked(monkeypatch):
    q8 = _runner()
    monkeypatch.setattr(q8, "_body", lambda item, s: {"messages": [], "tools": [TIMER, ALARM]})
    monkeypatch.setattr(q8, "_offered", lambda item, s: [TIMER, ALARM])
    arm = FakeArm([chat_resp("", verbose=good_verbose(PROMPT, 3)) for _ in range(3)])
    assert q8._gate_item(arm, {"id": "x"}, "eval", set()) == ["<all tools>", "set_timer", "set_alarm"]


@pytest.mark.parametrize("status", [201, 204, 202])
def test_chat_stops_on_non_200_success_status(http, status):
    """F2: the raw chat path checks the status code itself."""
    _Handler.status, _Handler.body = status, json.dumps(chat_resp("x")).encode()
    with pytest.raises(Q8Stop, match=f"chat/completions returned HTTP {status}"):
        contract.chat(lambda path, body: contract.post_json(http, path, body), {"messages": []})


def test_chat_200_passes_through_post_json(http):
    _Handler.status, _Handler.body = 200, json.dumps(chat_resp("x")).encode()
    assert contract.chat(lambda path, body: contract.post_json(http, path, body), {})["choices"][0]["index"] == 0


def test_runner_arm_chat_goes_through_post_json(monkeypatch):
    q8 = _runner()
    seen = []
    monkeypatch.setattr(q8.contract, "post_json", lambda url, path, body: seen.append((url, path)) or chat_resp("x"))
    arm = q8.Arm.__new__(q8.Arm)
    arm.server = type("S", (), {"url": "http://u"})()
    arm.chat({})
    assert seen == [("http://u", contract.CHAT_PATH)]


def test_runner_pins_cover_every_input_and_the_runtime():
    """N1: the /28 tools, the calibration file, the scorer source and both binaries are pinned."""
    q8 = _runner()
    pinned = {q8.rel(p) for p in q8.PINS}
    for want in ("evals/tools.json", "evals/calibration/tool_calling.jsonl", "native/llama_score.cpp",
                 "evals/eval/tool_calling.jsonl", "evals/tools_v2.json", "evals/eval_v2/tool_calling.jsonl"):
        assert want in pinned
    assert {p.name for p in q8.PINS} >= {"llama-server", "llama-score"}
    assert all(len(h) == 64 for h in q8.PINS.values())


def test_runner_pin_missing_file_or_wrong_commit_stops(tmp_path, monkeypatch):
    q8 = _runner()
    f = tmp_path / "m.gguf"
    f.write_bytes(b"x")
    monkeypatch.setattr(q8, "rel", lambda p: p.name)
    monkeypatch.setattr(q8, "PINS", {f: report.sha256(f)})
    monkeypatch.setattr(q8, "_git_head", lambda repo: q8.LLAMA_COMMIT)
    q8._check_pins()
    monkeypatch.setattr(q8, "_git_head", lambda repo: "0" * 40)
    with pytest.raises(Q8Stop, match="llama.cpp is not at"):
        q8._check_pins()
    monkeypatch.setattr(q8, "PINS", {tmp_path / "gone.gguf": "0" * 64})
    with pytest.raises(Q8Stop, match="pin mismatch: gone.gguf"):
        q8._check_pins()


class FailAfter:
    """A sampler whose failure shows up after ``n`` checks."""

    def __init__(self, n: int):
        self.n, self.checks = n, 0

    def raise_if_failed(self):
        self.checks += 1
        if self.checks > self.n:
            raise Q8Stop("memory sampling: server process gone")


def test_guarded_chat_checks_sampler_before_every_request_including_retry():
    """N2: a sampler failure after the first request stops before the validator retry is sent."""
    q8 = _runner()
    srv = FakeServer([chat_resp("", [call("set_timer", {"label": "x"})], verbose=good_verbose()),
                      chat_resp("", [call("set_timer", {"minutes": 3})], verbose=good_verbose())])
    send = q8.guarded_chat(lambda b: contract.chat(srv.post, b, verbose=b.get("verbose", False)), FailAfter(1))
    with pytest.raises(Q8Stop, match="memory sampling"):
        validate.r08_item(send, {"messages": [], "tools": [TIMER]}, [TIMER], None)
    assert len(srv.bodies) == 1


def test_guarded_chat_stops_before_first_request():
    q8 = _runner()
    srv = FakeServer([chat_resp("x")])
    with pytest.raises(Q8Stop):
        q8.guarded_chat(lambda b: contract.chat(srv.post, b), FailAfter(0))({})
    assert srv.bodies == []


def test_slash28_stats():
    """N3: the /28 file is aggregated: both methods, the conditional rates, the R08 control and plain exact."""
    q8 = _runner()
    e = {"name": "set_timer", "arguments": {"minutes": 3}}
    expected = {"a": e, "b": None}
    outs = {"a": out_call("set_timer", {"minutes": 3}), "b": "no call"}
    gen = {i: {"output": o, "score": scoring.score_tool_call(o, expected[i])} for i, o in outs.items()}
    pk = {"a": {"choice": "set_alarm", "score": pick.pick_scores("set_alarm", e, ARG_OK)},
          "b": {"choice": "set_timer", "score": pick.pick_scores("set_timer", None, ARG_OK)}}
    r08 = {"a": {"repaired": False, "retried": False, "first_score": {"exact": True}, "final_score": {"exact": True}},
           "b": {"repaired": True, "retried": True, "first_score": {"exact": False}, "final_score": {"exact": True}}}
    plain = {"a": {"score": {"exact": True}}, "b": {"score": {"exact": False}}}
    out = q8.slash28_stats({"generation": gen, "pick": pk, "r08": r08, "plain": plain}, expected)
    assert out["n"] == 2 and out["calls"] == 1
    assert out["name"]["generation"] == {"k": 1, "n": 1, "value": 1.0}
    assert out["name"]["pick"] == {"k": 0, "n": 1, "value": 0.0}
    assert out["decision"]["generation"]["k"] == 2 and out["decision"]["pick"]["k"] == 1
    assert out["conditional"]["tool_exact"]["generation"] == {"k": 2, "n": 2, "value": 1.0}
    assert out["r08"]["repaired"] == {"count": 1, "ids": ["b"]} and out["r08"]["extra_ram_bytes"] is None
    assert out["plain_exact"] == {"k": 1, "n": 2, "value": 0.5}


def test_runner_stats_reads_the_slash28_file():
    q8 = _runner()
    import inspect
    assert "slash28_" in inspect.getsource(q8.stage_stats) and "slash28_stats" in inspect.getsource(q8.stage_stats)


STALL_SCORER = 'import sys, time; sys.stdin.readline(); print("{}", flush=True); time.sleep(60)'
SILENT_SCORER = "import time; time.sleep(60)"  # never reads stdin, never answers info


def _bounded(fn, limit_s: float) -> dict:
    """Run ``fn`` on a thread; fail if it has not returned within ``limit_s`` (a hang must not hang pytest)."""
    box: dict = {}

    def run():
        try:
            box["out"] = fn()
        except BaseException as e:  # noqa: BLE001 - handed back to the test
            box["exc"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(limit_s)
    assert not t.is_alive(), f"did not return within {limit_s} s"
    return box


def _children_with(marker: str) -> list:
    return [c for c in psutil.Process().children(recursive=True) if marker in " ".join(c.cmdline())]


def test_score_client_real_pipe_blocked_write_kills_child_and_exits():
    """N4: a real pipe to a child that stops reading after info. score() stops at the deadline, the context manager
    exits (the writer's stdin lock is released by killing the child first), and the child is gone."""
    pid: list[int] = []

    def run():
        with pick.ScoreClient([sys.executable, "-u", "-c", STALL_SCORER], deadline_s=0.5) as sc:
            pid.append(sc.proc.pid)
            sc.score([TOOL_CALL_ID] * 50_000, 1)  # ~400 KB: far past any pipe buffer

    box = _bounded(run, 20)
    assert isinstance(box.get("exc"), Q8Stop) and "write blocked" in str(box["exc"])
    assert pid and not psutil.pid_exists(pid[0])


def test_score_client_info_timeout_kills_child_and_exits():
    """N4: the info call at __enter__ misses the deadline; the child is killed and nothing is left running."""
    marker = "q8-silent-scorer-test"

    def run():
        with pick.ScoreClient([sys.executable, "-c", SILENT_SCORER, marker], deadline_s=0.5):
            pass

    box = _bounded(run, 20)
    assert isinstance(box.get("exc"), Q8Stop) and "no reply within" in str(box["exc"])
    assert _children_with(marker) == []


def test_runner_blocked_scorer_reaches_the_stop_marker(tmp_path, monkeypatch):
    """N5 via N4: a stage whose llama-score pipe blocks still returns 3 and writes the stop marker."""
    q8 = _runner()
    monkeypatch.setattr(q8, "OUT", tmp_path)

    def stage():
        with pick.ScoreClient([sys.executable, "-u", "-c", STALL_SCORER], deadline_s=0.5) as sc:
            sc.score([TOOL_CALL_ID] * 50_000, 1)

    monkeypatch.setattr(q8, "stage_stats", stage)
    box = _bounded(lambda: q8.main(["stats"]), 20)
    assert box.get("out") == 3
    assert "write blocked" in json.loads((tmp_path / "stopped.json").read_text())["reason"]


def test_runner_output_dir_failure_is_a_stop_not_a_crash(tmp_path, monkeypatch):
    """N5: creating the output directory is inside the guarded block; when it cannot be created the marker cannot be
    written either, so the stop is logged and the exit code is 3."""
    q8 = _runner()
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setattr(q8, "OUT", blocker / "q8")
    monkeypatch.setattr(q8, "stage_stats", lambda: pytest.fail("the stage must not run"))
    assert q8.main(["stats"]) == 3
    assert not (blocker / "q8").exists()


def test_score_client_deadline_is_for_the_whole_call(monkeypatch):
    """N4: the time spent writing counts against the same 900 s-style deadline as the wait for the reply."""
    import time as _t
    with pick.ScoreClient([sys.executable, "-c", FAKE_SCORER, "hang"], deadline_s=1.0) as sc:
        real = sc._write
        monkeypatch.setattr(sc, "_write", lambda stdin, line, errors: (_t.sleep(0.7), real(stdin, line, errors)))
        t0 = _t.monotonic()
        with pytest.raises(Q8Stop, match="no reply within"):
            sc.score([1, 2, 3], 2)
        assert _t.monotonic() - t0 < 1.5  # 0.7 s write + 1.0 s wait would be 1.7 s
    assert pick.SCORE_DEADLINE_S == 900.0


def test_score_client_start_failure_stops():
    with pytest.raises(Q8Stop, match="process did not start"):
        with pick.ScoreClient(["/nonexistent/llama-score"]):
            pass


@pytest.mark.parametrize("exc", [OSError("disk"), FileNotFoundError("slash28_E00.json"), KeyError("x")])
def test_runner_any_exception_writes_the_stop_marker(tmp_path, monkeypatch, exc):
    """N5: startup and I/O exceptions go through the same marker as Q8Stop."""
    q8 = _runner()
    monkeypatch.setattr(q8, "OUT", tmp_path)

    def boom():
        raise exc

    monkeypatch.setattr(q8, "stage_stats", boom)
    assert q8.main(["stats"]) == 3
    stopped = json.loads((tmp_path / "stopped.json").read_text())
    assert stopped["stage"] == "stats" and stopped["reason"].startswith(type(exc).__name__ + ":")


def test_runner_server_oserror_at_start_stops(monkeypatch, tmp_path):
    q8 = _runner()
    exited = []

    class Missing:
        def __init__(self, *a):
            pass

        def __enter__(self):
            raise OSError("llama-server: no such file")

        def __exit__(self, *a):
            exited.append(True)

    monkeypatch.setattr(q8.serve, "Server", Missing)
    with pytest.raises(Q8Stop, match="server load: OSError"):
        with q8.Arm("E00", tmp_path / "x.log"):
            pass
    assert exited == [True]
