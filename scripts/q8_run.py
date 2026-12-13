"""Q8 (R08 / R16 tool calling), run exactly as registered in ``docs/experiment-log.md`` ("Q8 pre-registration").

Usage:
  python scripts/q8_run.py step0           # missed-call split from the saved records (no model run)
  python scripts/q8_run.py grammar-check   # untimed, unscored check run, both arms (before session 1)
  python scripts/q8_run.py session 1       # timed blocks, then R08 and the /28 set (session 1 only)
  python scripts/q8_run.py session 2       # timed blocks; any mismatch with session 1 stops the run
  python scripts/q8_run.py stats           # endpoints, verdicts per arm, report-only figures

Every registered failure raises ``Q8Stop``: the stage writes ``results/q8/stopped.json`` and exits 3. No
retry, no dropped item, no error record. Records go to ``results/q8/``.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from origami import memory
from origami.evals import prompts, scoring
from origami.ffn.llamacpp import BIN
from origami.paths import ARTIFACTS_DIR, EVALS_DIR, PROJECT_ROOT, RESULTS_DIR, rel
from origami.q8 import METHODS, Q8Stop, contract, pick, report, rss, timing, validate
from origami.tiers import serve

OUT = RESULTS_DIR / "q8"
CTX, THREADS = 4096, 4
CATEGORY = "tool_calling"
MODELS = {"E00": ARTIFACTS_DIR / "e01" / "qwen3-0.6b-bf16.gguf",
          "E01": ARTIFACTS_DIR / "e01" / "qwen3-0.6b-q4_k_m.gguf"}
PINS = {
    MODELS["E00"]: "b3314af73afc08afe683ff7772c536df84aa2970ab4ed0202976652151cf6bac",
    MODELS["E01"]: "5a66c1be5dc3196aa33dc1bed397aaee85042362d46298bc56ec7c2c4c1e3f75",
    EVALS_DIR / "eval_v2" / "tool_calling.jsonl": "390323b52c818ba45a57d00745c224a49801fa2e3ac638f7a43dec45e1fb2c7e",
    EVALS_DIR / "tools_v2.json": "d3bb3f6e9ab2a67d4ef1e3f804720988b301b4f0802e60651ee55afab8259032",
    EVALS_DIR / "eval" / "tool_calling.jsonl": "a8bdcba956b32f1bea02ee112aad8d4d323b579b9f817474f8bcc527317f07f0",
    EVALS_DIR / "tools.json": "6e94c5fc8cc6fab2ff4834409339a39f525cbd5b219d71d1915a4957c2ace13f",
    EVALS_DIR / "calibration" / "tool_calling.jsonl": "8febab490d59d0d34b44462e19d509a67349f2827031ed040e9c66e4277fea7c",
    PROJECT_ROOT / "native" / "llama_score.cpp": "47b3ad03969b1af62df96244a12738a2cdd69f8cf9842cba3b6a9cb19c5c7a29",
    # the b13151 build in use (writer pick: binaries pinned as built, so a rebuild stops at entry)
    BIN / "llama-server": "21666bf25837de71d86d8603940d702fa7b141211af974747d8a55a3b2b9deb9",
    BIN / "llama-score": "0cac637668a052467f58a3af17812f1b4e2e626647d1e19f7167470522bf79d5",
}
LLAMA_DIR, LLAMA_COMMIT = BIN.parent.parent, "f7c9e791ea1695e3c3ae5912e387d707d37284d3"
STEP0_FILES = {
    "eval_v2": {"E00": RESULTS_DIR / "qr" / "qwen3-0.6b" / "bf16_own_records.jsonl",
                "E01": RESULTS_DIR / "e01_tiers" / "qwen3-0.6b" / "own_records.jsonl"},
    "eval": {"E00": RESULTS_DIR / "ffn" / "eval_outputs" / "orig.jsonl",
             "E01": RESULTS_DIR / "ffn" / "eval_outputs" / "gguf-qwen3-0.6b-q4_k_m.jsonl"},
}


def _log(msg: str) -> None:
    print(f"[q8 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _git_head(repo: Path) -> str:
    out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return out.stdout.strip() if out.returncode == 0 else ""


def _check_pins() -> None:
    """Every input, model, the scorer source, the runtime binaries and the llama.cpp commit, at stage entry."""
    for path, want in PINS.items():
        if not path.is_file() or report.sha256(path) != want:
            raise Q8Stop(f"pin mismatch: {rel(path)}")
    if _git_head(LLAMA_DIR) != LLAMA_COMMIT:
        raise Q8Stop(f"pin mismatch: llama.cpp is not at {LLAMA_COMMIT}")


def _items(eval_set: str) -> list[dict]:
    return prompts.load_split(eval_set, CATEGORY)


def _expected(eval_set: str) -> dict[str, dict | None]:
    return {it["id"]: it["expected"] for it in _items(eval_set)}


def _body(item: dict, eval_set: str) -> dict:
    return serve.request_body(CATEGORY, item, eval_set, {})


def _offered(item: dict, eval_set: str) -> list[dict]:
    return prompts.build_messages(CATEGORY, item, eval_set)[1]


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


class Arm:
    """One arm's ``llama-server`` (serve.py settings); a server that does not start stops the run."""

    def __init__(self, arm: str, log: Path):
        self.arm, self.server = arm, serve.Server(MODELS[arm], CTX, THREADS, log)

    def __enter__(self) -> Arm:
        try:
            self.server.__enter__()
        except Exception as e:  # RuntimeError (exit, /health timeout) or OSError (binary, log file)
            self.server.__exit__()
            raise Q8Stop(f"server load: {type(e).__name__}: {e}") from e
        return self

    def __exit__(self, *exc: object) -> None:
        self.server.__exit__()

    def post(self, path: str, body: dict) -> object:
        return contract.post_json(self.server.url, path, body)

    def chat(self, body: dict) -> dict:
        return contract.chat(self.post, body)


# --- one item per method ---

def run_generation(arm: Arm, item: dict, eval_set: str) -> dict:
    rec = contract.gen_record(arm.chat(_body(item, eval_set)))
    rec["score"] = scoring.score_tool_call(rec["output"], item.get("expected"))
    rec["server_ms"] = rec["prompt_ms"] + rec["predicted_ms"]
    return rec


def run_pick(arm: Arm, scorer: pick.ScoreClient, item: dict, eval_set: str) -> dict:
    body, tools = _body(item, eval_set), _offered(item, eval_set)
    p = pick.pick(arm.post, scorer, body, [pick.tool_name(t) for t in tools])
    argument, arg_score, server_ms = None, None, 0.0
    if p.choice is not None:  # sent whenever the pick chooses a tool, whatever the expected label
        tool = next(t for t in tools if pick.tool_name(t) == p.choice)
        argument = contract.gen_record(arm.chat(pick.argument_body(body, tool)))
        arg_score = scoring.score_tool_call(argument["output"], item.get("expected"))
        server_ms = argument["prompt_ms"] + argument["predicted_ms"]
    return {"choice": p.choice, "scores": [[o, s] for o, s in p.scores], "n_prompt": p.n_prompt,
            "argument": argument, "arg_score": arg_score, "server_ms": server_ms,
            "score": pick.pick_scores(p.choice, item.get("expected"), arg_score)}


def run_method(method: str, arm: Arm, scorer: pick.ScoreClient, item: dict, eval_set: str) -> dict:
    if method == "generation":
        return run_generation(arm, item, eval_set)
    return run_pick(arm, scorer, item, eval_set)


def _prompt_check(recs: dict[str, dict], item_id: str) -> None:
    """Prompt check (i), as soon as both methods have run on the item."""
    gen, pk = recs.get(f"generation/{item_id}"), recs.get(f"pick/{item_id}")
    if gen is not None and pk is not None:
        pick.check_prompt_count(pk["n_prompt"], gen["prompt_tokens"])


# --- stages ---

def stage_step0() -> dict:
    out = {}
    for eval_set, files in STEP0_FILES.items():
        expected = _expected(eval_set)
        for arm, path in files.items():
            out[f"{eval_set}/{arm}"] = {"file": rel(path), "sha256": report.sha256(path),
                                        **report.step0_split(_read_jsonl(path), expected)}
    (OUT / "step0.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


GATE_SETS = ("eval_v2", "eval")
ALL_TOOLS = "<all tools>"  # the baseline body; the R16 argument bodies are named by their one tool


def _gate_item(arm: Arm, item: dict, eval_set: str, triggers: set[str]) -> list[str]:
    """The baseline body and each single-tool body; returns the bodies checked, in order."""
    gate = {"verbose": True, "max_tokens": 1}
    body = _body(item, eval_set)
    resp = contract.chat(arm.post, {**body, **gate}, verbose=True)
    triggers.add(json.dumps(contract.grammar_match(resp["__verbose"]), sort_keys=True))
    prompt = pick.render_prompt(arm.post, body)
    pick.check_prompt_verbose(resp["__verbose"], prompt, len(pick.tokenize(arm.post, prompt)))
    checked = [ALL_TOOLS]
    for tool in _offered(item, eval_set):
        resp = contract.chat(arm.post, {**pick.argument_body(body, tool), **gate}, verbose=True)
        triggers.add(json.dumps(contract.grammar_match(resp["__verbose"]), sort_keys=True))
        checked.append(pick.tool_name(tool))
    return checked


def _gate_expected() -> dict[str, dict[str, list[str]]]:
    """The full set the check must cover, per eval set: every item, the baseline body and each single tool."""
    return {s: {it["id"]: [ALL_TOOLS, *(pick.tool_name(t) for t in _offered(it, s))] for it in _items(s)}
            for s in GATE_SETS}


def check_gate(record: object, expected: dict[str, dict[str, list[str]]]) -> None:
    """Session start: the check file must cover both arms, both sets, every item and every body, all passed."""
    if not isinstance(record, dict) or set(record) != set(timing.ARMS):
        raise Q8Stop(f"grammar and prompt check: arms are not exactly {list(timing.ARMS)}")
    for arm in timing.ARMS:
        rec = record[arm]
        if not isinstance(rec, dict) or rec.get("ok") is not True or not rec.get("grammar_triggers"):
            raise Q8Stop(f"grammar and prompt check: {arm} did not pass")
        if rec.get("checked") != expected:
            raise Q8Stop(f"grammar and prompt check: {arm} does not cover every set, item and body")


def stage_grammar_check() -> dict:
    _check_pins()
    out = {}
    for arm_name in timing.ARMS:
        triggers: set[str] = set()
        checked: dict[str, dict[str, list[str]]] = {}
        with Arm(arm_name, OUT / "logs" / f"grammar_check_{arm_name}.log") as arm:
            for eval_set in GATE_SETS:
                checked[eval_set] = {item["id"]: _gate_item(arm, item, eval_set, triggers)
                                     for item in _items(eval_set)}
        out[arm_name] = {"ok": True, "grammar_triggers": sorted(triggers), "checked": checked}
        _log(f"grammar check {arm_name}: {sum(map(len, checked.values()))} items passed")
    check_gate(out, _gate_expected())
    (OUT / "grammar_check.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def _warm_up(arm: Arm, scorer: pick.ScoreClient) -> None:
    """Untimed, unscored: one request per method on the first calibration item (tools.json)."""
    item = {k: v for k, v in prompts.load_split("calibration", CATEGORY)[0].items() if k != "reference"}
    run_generation(arm, item, "eval")
    run_pick(arm, scorer, item, "eval")


def _blocks(arm: Arm, sched: timing.Schedule, items: dict[str, dict], session: int) -> tuple[list[dict], list[dict]]:
    recs: dict[str, dict] = {}
    rows, loads = [], []
    with pick.ScoreClient.for_model(MODELS[arm.arm]) as scorer:
        _warm_up(arm, scorer)
        for b, (block, order) in enumerate(zip(sched.blocks, sched.method_orders)):
            loads.append({"block": b, "load_average": timing.load_average(), "methods": list(order)})
            for method in order:
                for item_id in block:
                    rec, t = timing.timed(lambda: run_method(method, arm, scorer, items[item_id], "eval_v2"))
                    rec = {"session": session, "arm": arm.arm, "method": method, "id": item_id, "block": b,
                           **rec, "time_s": t}
                    recs[f"{method}/{item_id}"] = rec
                    rows.append(rec)
                    _prompt_check(recs, item_id)
    return rows, loads


Chat = Callable[[dict], dict]


def guarded_chat(chat: Chat, sampler: rss.SameTickSampler) -> Chat:
    """A sampler failure stops the run before the next request, including a validator retry."""
    def send(body: dict) -> dict:
        sampler.raise_if_failed()
        return chat(body)
    return send


def _r08_pass(arm: Arm, eval_set: str, fn: Callable[[Chat, dict], dict], sample: bool) -> tuple[dict, dict | None]:
    items = sorted(_items(eval_set), key=lambda it: it["id"])
    if not sample:
        return {it["id"]: fn(arm.chat, it) for it in items}, None
    sampler = rss.SameTickSampler.for_server(arm.server.proc.pid)
    send = guarded_chat(arm.chat, sampler)
    with memory.PeakSampler() as own, sampler:
        out = {it["id"]: fn(send, it) for it in items}
    return out, {**sampler.result(), "client_peak_sampler_rss": own.peak_rss, "client_max_rss": memory.max_rss_bytes()}


def _r08(arm: Arm, eval_set: str, sample: bool) -> dict:
    """Plain pass, then validator + retry, items in ID order, ``llama-score`` stopped."""
    plain, mem_plain = _r08_pass(arm, eval_set, lambda chat, it: validate.plain_item(
        chat, _body(it, eval_set), it["expected"]), sample)
    r08, mem_r08 = _r08_pass(arm, eval_set, lambda chat, it: validate.r08_item(
        chat, _body(it, eval_set), _offered(it, eval_set), it["expected"]), sample)
    out = {"plain": plain, "r08": r08}
    if sample:
        out["memory"] = {"plain": mem_plain, "r08": mem_r08}
    return out


def _slash28(arm: Arm) -> dict:
    """The /28 set: session 1 only, after R08, both methods and the R08 control, in ID order (untimed)."""
    items = sorted(_items("eval"), key=lambda it: it["id"])
    gen = {it["id"]: run_generation(arm, it, "eval") for it in items}
    with pick.ScoreClient.for_model(MODELS[arm.arm]) as scorer:
        pk = {it["id"]: run_pick(arm, scorer, it, "eval") for it in items}
    for it in items:
        pick.check_prompt_count(pk[it["id"]]["n_prompt"], gen[it["id"]]["prompt_tokens"])
    return {"generation": gen, "pick": pk, **_r08(arm, "eval", sample=False)}


def stage_session(session: int) -> None:
    _check_pins()
    gate = OUT / "grammar_check.json"
    if not gate.exists():
        raise Q8Stop("grammar and prompt check: results/q8/grammar_check.json is missing")
    try:
        record = json.loads(gate.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise Q8Stop("grammar and prompt check: the file is not JSON") from e
    check_gate(record, _gate_expected())
    items = {it["id"]: it for it in _items("eval_v2")}
    sched = timing.schedule(session, sorted(items))
    meta = {"session": session, "arm_order": list(sched.arm_order), "blocks": {}}
    for arm_name in sched.arm_order:
        with Arm(arm_name, OUT / "logs" / f"session{session}_{arm_name}.log") as arm:
            rows, loads = _blocks(arm, sched, items, session)
            _jsonl(OUT / f"session{session}_{arm_name}.jsonl", rows)
            meta["blocks"][arm_name] = loads
            if session == 1:
                (OUT / f"r08_{arm_name}.json").write_text(json.dumps(_r08(arm, "eval_v2", sample=True),
                                                                     ensure_ascii=False) + "\n", encoding="utf-8")
                (OUT / f"slash28_{arm_name}.json").write_text(json.dumps(_slash28(arm), ensure_ascii=False) + "\n",
                                                              encoding="utf-8")
    (OUT / f"session{session}_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if session == 2:
        timing.check_sessions(*(_keyed(s) for s in (1, 2)))


def _keyed(session: int) -> dict[tuple[str, str, str], dict]:
    out = {}
    for arm in timing.ARMS:
        for r in _read_jsonl(OUT / f"session{session}_{arm}.jsonl"):
            out[(r["arm"], r["method"], r["id"])] = r
    return out


def _arm_stats(arm: str, s1: dict, s2: dict, expected: dict[str, dict | None]) -> dict:
    ids = sorted(expected)
    gen = {i: s1[(arm, "generation", i)] for i in ids}
    pk = {i: s1[(arm, "pick", i)] for i in ids}
    calls = [i for i in ids if expected[i] is not None]
    no_calls = [i for i in ids if expected[i] is None]
    both = {m: {i: (s1[(arm, m, i)], s2[(arm, m, i)]) for i in ids} for m in METHODS}
    t = {m: {i: (a["time_s"], b["time_s"]) for i, (a, b) in both[m].items()} for m in METHODS}
    ms = {m: {i: (a["server_ms"], b["server_ms"]) for i, (a, b) in both[m].items()} for m in METHODS}
    ends = {"name": report.paired_endpoint([gen[i]["score"]["name_ok"] for i in calls],
                                           [pk[i]["score"]["name_ok"] for i in calls]),
            "decision": report.paired_endpoint([gen[i]["score"]["decision_ok"] for i in ids],
                                               [pk[i]["score"]["decision_ok"] for i in ids]),
            "wall_time": report.ratio_endpoint(t["generation"], t["pick"])}
    by_block, by_session = defaultdict(list), defaultdict(list)
    for s, recs in ((1, s1), (2, s2)):
        for i in ids:
            lr = math.log(recs[(arm, "pick", i)]["time_s"] / recs[(arm, "generation", i)]["time_s"])
            by_block[(s, recs[(arm, "pick", i)]["block"])].append(lr)
            by_session[s].append(lr)
    notation = {"generation": {i: validate.notation_only_keys(gen[i]["output"], expected[i]) for i in calls},
                "pick_argument": {i: validate.notation_only_keys(pk[i]["argument"]["output"], expected[i])
                                  for i in calls if pk[i]["argument"] is not None}}
    return {"endpoints": ends, "verdict": report.arm_verdict([e["verdict"] for e in ends.values()]),
            "no_call_report_only": report.paired_endpoint([gen[i]["score"]["decision_ok"] for i in no_calls],
                                                          [pk[i]["score"]["decision_ok"] for i in no_calls],
                                                          report_only=True),
            "conditional": report.conditional_rates(gen, pk, expected),
            "server_time": report.server_time(ms["generation"], ms["pick"]),
            "drift": report.drift(by_block, by_session),
            "notation_only": {k: report.notation_summary(v) for k, v in notation.items()}}


def _r08_stats(arm: str, expected: dict[str, dict | None]) -> dict:
    r = json.loads((OUT / f"r08_{arm}.json").read_text(encoding="utf-8"))
    mem = r["memory"]
    out = report.r08_summary(r["r08"], mem["plain"]["peak_rss_sum"], mem["r08"]["peak_rss_sum"])
    out["memory"] = mem
    out["notation_only"] = report.notation_summary(
        {i: validate.notation_only_keys((v.get("retry") or v["first"])["output"], expected[i])
         for i, v in r["r08"].items() if expected[i] is not None})
    return out


def slash28_stats(r: dict, expected: dict[str, dict | None]) -> dict:
    """The /28 set, reported beside eval v2 with no verdict: both methods, the conditional rates, R08 control."""
    ids = sorted(expected)
    gen, pk = r["generation"], r["pick"]
    calls = [i for i in ids if expected[i] is not None]
    return {"n": len(ids), "calls": len(calls),
            "name": {m: report.rate(sum(recs[i]["score"]["name_ok"] for i in calls), len(calls))
                     for m, recs in (("generation", gen), ("pick", pk))},
            "decision": {m: report.rate(sum(recs[i]["score"]["decision_ok"] for i in ids), len(ids))
                         for m, recs in (("generation", gen), ("pick", pk))},
            "conditional": report.conditional_rates(gen, pk, expected),
            "r08": report.r08_summary(r["r08"], None, None),
            "plain_exact": report.rate(sum(r["plain"][i]["score"]["exact"] for i in ids), len(ids))}


def stage_stats() -> dict:
    s1, s2 = _keyed(1), _keyed(2)
    timing.check_sessions(s1, s2)
    expected = _expected("eval_v2")
    ids = sorted(expected)
    timing.check_complete_times({(s, *key): rec["time_s"] for s, recs in ((1, s1), (2, s2))
                                 for key, rec in recs.items()}, ids)
    exp28 = _expected("eval")
    out = {arm: {"r16": _arm_stats(arm, s1, s2, expected), "r08": _r08_stats(arm, expected),
                 "slash28": slash28_stats(json.loads((OUT / f"slash28_{arm}.json").read_text(encoding="utf-8")),
                                          exp28)}
           for arm in timing.ARMS}
    (OUT / "stats.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def _write_stop_marker(stage: str, reason: str) -> None:
    """results/q8/stopped.json; if even that cannot be written (the directory cannot be created, the disk is full),
    the stop is still logged and the exit code is still 3, so no later stage treats the run as clean."""
    try:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "stopped.json").write_text(json.dumps({"stage": stage, "reason": reason, "at": time.time()},
                                                     indent=2) + "\n", encoding="utf-8")
    except OSError as e:
        _log(f"STOPPED ({stage}): the stop marker could not be written: {type(e).__name__}: {e}")


def main(argv: list[str]) -> int:
    stage = " ".join(argv)
    if argv != ["step0"] and (OUT / "stopped.json").exists():
        _log("STOPPED earlier (results/q8/stopped.json): results are not used; a re-run needs a new pre-registration")
        return 3
    try:
        OUT.mkdir(parents=True, exist_ok=True)
        if argv == ["step0"]:
            stage_step0()
        elif argv == ["grammar-check"]:
            stage_grammar_check()
        elif len(argv) == 2 and argv[0] == "session" and argv[1] in ("1", "2"):
            stage_session(int(argv[1]))
        elif argv == ["stats"]:
            stage_stats()
        else:
            print(__doc__, file=sys.stderr)
            return 2
    except Exception as e:  # Q8Stop and anything else (startup, I/O, a missing file): the same marker
        reason = str(e) if isinstance(e, Q8Stop) else f"{type(e).__name__}: {e}"
        _write_stop_marker(stage, reason)
        _log(f"STOPPED ({stage}): {reason}")
        return 3
    _log(f"{stage}: done")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
