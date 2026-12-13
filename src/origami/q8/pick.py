"""R16 picker (Q8 pre-registration, "R16 pick"): prompt render and token checks, candidate ids, ``llama-score``
passes, the fixed argmax, and the argument stage with the pick tool-exact composition.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import queue
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from origami.evals import scoring
from origami.q8 import TOOL_CALL_ID, Q8Stop, contract
from origami.tiers.scorer import SCORE_BIN

SCORE_CTX, SCORE_NGL, SCORE_THREADS = 4096, 99, 4
SCORE_DEADLINE_S = 900.0  # wall-clock deadline per llama-score call, set by the Q8 client
CLOSE_WAIT_S = 60.0  # a clean shutdown: stdin closed, the process frees the model and exits
KILL_WAIT_S = 10.0  # bound on each wait while a stopped llama-score is killed and its threads joined
NO_CALL = None  # the "no call" option

Post = Callable[[str, dict], object]  # (path, body) -> parsed JSON


def candidate_suffix(tool: str) -> str:
    """C_X: ``<tool_call>`` + ``\\n{"name": "X",``, the name followed by the merged quote+comma the model emits
    (id 497 on b13151; fourth amendment, owner decision 2026-12-13)."""
    return '<tool_call>\n{"name": "' + tool + '",'


# --- llama-score with a per-call wall deadline ---

def check_score_reply(line: str | None, n_cont: int) -> float:
    """A ``score`` reply: JSON, no ``error``, ``logprob`` finite and <= 0, ``n`` equal to the continuation length."""
    if line is None:
        raise Q8Stop("llama-score: process exited")
    try:
        out = json.loads(line)
    except json.JSONDecodeError as e:
        raise Q8Stop("llama-score: reply is not JSON") from e
    if not isinstance(out, dict):
        raise Q8Stop("llama-score: reply is not an object")
    if "error" in out:
        raise Q8Stop(f"llama-score: error {out['error']!r}")
    if "logprob" not in out or "n" not in out:
        raise Q8Stop("llama-score: reply lacks logprob or n")
    lp, n = out["logprob"], out["n"]
    if not contract.is_number(lp) or lp > 0:
        raise Q8Stop(f"llama-score: logprob {lp!r} is not finite or is > 0")
    if not contract.is_int(n) or n != n_cont:
        raise Q8Stop(f"llama-score: n {n!r} differs from the continuation length {n_cont}")
    return float(lp)


class ScoreClient:
    """A persistent ``llama-score`` process; each call must answer within ``deadline_s`` of wall time."""

    def __init__(self, args: list[str], deadline_s: float = SCORE_DEADLINE_S):
        self.args, self.deadline_s = args, deadline_s
        self.proc: subprocess.Popen | None = None
        self._lines: queue.Queue = queue.Queue()
        self._reader: threading.Thread | None = None
        self._writer: threading.Thread | None = None
        self.info: dict = {}

    @classmethod
    def for_model(cls, model: Path) -> ScoreClient:
        return cls([str(SCORE_BIN), str(model), str(SCORE_CTX), str(SCORE_NGL), str(SCORE_THREADS)])

    def _read(self) -> None:
        for line in self.proc.stdout:
            self._lines.put(line)
        self._lines.put(None)  # EOF: the process exited

    def __enter__(self) -> ScoreClient:
        try:
            # its own process group, so a stop can kill it (and anything it started) and release the pipes
            self.proc = subprocess.Popen(self.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                                         start_new_session=True)
        except OSError as e:
            raise Q8Stop(f"llama-score: process did not start: {e}") from e
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        try:
            line = self._call_line({"op": "info"})
            if line is None:
                raise Q8Stop("llama-score: process exited")
            try:
                self.info = json.loads(line)
            except json.JSONDecodeError as e:
                raise Q8Stop("llama-score: info reply is not JSON") from e
        except BaseException:
            self._kill()  # ``with`` does not call __exit__ when __enter__ raises
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        if self.proc is None:
            return
        if exc[0] is not None or (self._writer is not None and self._writer.is_alive()):
            self._kill()  # the run is stopping: no clean shutdown, and a blocked writer holds the stdin lock
            return
        proc = self.proc
        try:
            proc.stdin.close()
            proc.wait(timeout=CLOSE_WAIT_S)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            self._kill()
            return
        self.proc = None
        proc.stdout.close()

    def _kill(self) -> None:
        """Kill the process group first, so a writer blocked on a full pipe gets EPIPE and lets go of the stdin
        lock; then join the threads and close the pipes. Every wait is bounded."""
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:  # the group is already gone or not ours: kill the child itself
            with contextlib.suppress(OSError):
                proc.kill()
        for t in (self._writer, self._reader):
            if t is not None:
                t.join(timeout=KILL_WAIT_S)
        if self._writer is None or not self._writer.is_alive():  # closing under a live writer would block
            with contextlib.suppress(OSError, ValueError):
                proc.stdin.close()
        if self._reader is None or not self._reader.is_alive():
            with contextlib.suppress(OSError, ValueError):
                proc.stdout.close()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=KILL_WAIT_S)

    @staticmethod
    def _write(stdin: IO[str], line: str, errors: list[BaseException]) -> None:
        try:
            stdin.write(line)
            stdin.flush()
        except (OSError, ValueError) as e:
            errors.append(e)

    def _call_line(self, req: dict) -> str | None:
        """One request and its reply line. The deadline covers the whole call: the write (on its own thread, so a
        blocked pipe cannot hang the client) and the wait for the reply. On a missed deadline the process is
        killed before the stop is raised, so the client's cleanup cannot block."""
        if self.proc is None or self.proc.poll() is not None:
            raise Q8Stop("llama-score: process exited")
        end = time.monotonic() + self.deadline_s
        errors: list[BaseException] = []
        self._writer = threading.Thread(target=self._write, args=(self.proc.stdin, json.dumps(req) + "\n", errors), daemon=True)
        self._writer.start()
        self._writer.join(timeout=max(0.0, end - time.monotonic()))
        if self._writer.is_alive():
            self._kill()
            raise Q8Stop(f"llama-score: no reply within {self.deadline_s} s (write blocked)")
        if errors:
            raise Q8Stop("llama-score: process exited") from errors[0]
        try:
            return self._lines.get(timeout=max(0.0, end - time.monotonic()))
        except queue.Empty as e:
            self._kill()
            raise Q8Stop(f"llama-score: no reply within {self.deadline_s} s") from e

    def score(self, ids: list[int], start: int) -> float:
        """Sum of log p(ids[i] | ids[:i]) for i >= start, checked."""
        return check_score_reply(self._call_line({"op": "score", "ids": ids, "from": start}), len(ids) - start)


# --- prompt and candidate ids ---

def render_prompt(post: Post, body: dict) -> str:
    """P: the text the server prefills for this chat body (``/apply-template``)."""
    return contract.check_apply_template(post("/apply-template", body))


def tokenize(post: Post, text: str) -> list[int]:
    """``/tokenize`` with the chat path's flags for a rendered prompt: ``add_special`` and ``parse_special`` true."""
    return contract.check_tokenize(post("/tokenize", {"content": text, "add_special": True, "parse_special": True}))


def join_check(prompt_ids: list[int], joined: list[int], no_call: bool) -> list[int]:
    """The join check; returns the continuation ids (from position n). A failure stops the run."""
    n = len(prompt_ids)
    if no_call:
        if joined != prompt_ids + [TOOL_CALL_ID]:
            raise Q8Stop("join check: the no-call sequence is not the prompt ids + [<tool_call>]")
    elif joined[:n] != prompt_ids or len(joined) <= n or joined[n] != TOOL_CALL_ID:
        raise Q8Stop("join check: the joined ids do not start with the prompt ids then <tool_call>")
    return joined[n:]


def check_prompt_count(n: int, prompt_tokens: int) -> None:
    """Prompt check (i): the pick's prompt id count equals the generation record's ``prompt_tokens``."""
    if n != prompt_tokens:
        raise Q8Stop(f"prompt check (i): {n} prompt ids vs prompt_tokens {prompt_tokens}")


def check_prompt_verbose(verbose: dict, prompt: str, n: int) -> None:
    """Prompt check (ii): ``tokens_evaluated`` equals n and ``__verbose.prompt`` equals P byte for byte."""
    if verbose["tokens_evaluated"] != n:
        raise Q8Stop(f"prompt check (ii): tokens_evaluated {verbose['tokens_evaluated']} vs {n} prompt ids")
    if verbose["prompt"].encode("utf-8") != prompt.encode("utf-8"):
        raise Q8Stop("prompt check (ii): __verbose.prompt differs from the /apply-template text")


# --- scores and the argmax ---

def no_call_score(logprob: float) -> float:
    """log(1 - p) with log p = ``logprob``; -inf when ``logprob`` is exactly 0 (a valid score)."""
    q = -math.expm1(logprob)
    return math.log(q) if q > 0 else -math.inf


def argmax(options: list[tuple[str | None, float]]) -> str | None:
    """The first option with the largest score: an exact tie goes to the earlier option in list order."""
    best, best_score = options[0]
    for opt, s in options[1:]:
        if s > best_score:
            best, best_score = opt, s
    return best


@dataclass(frozen=True)
class Pick:
    choice: str | None  # tool name, or None for "no call"
    scores: tuple[tuple[str | None, float], ...]  # [no call, offered tools in item order]
    n_prompt: int
    prompt: str


def pick(post: Post, scorer: ScoreClient, body: dict, offered: list[str]) -> Pick:
    """K + 1 passes: "no call" first, then each offered tool in item order; argmax over the K + 1 scores."""
    prompt = render_prompt(post, body)
    prompt_ids = tokenize(post, prompt)
    n = len(prompt_ids)
    cont = join_check(prompt_ids, tokenize(post, prompt + "<tool_call>"), no_call=True)
    options = [(NO_CALL, no_call_score(scorer.score(prompt_ids + cont, n)))]
    for tool in offered:
        cont = join_check(prompt_ids, tokenize(post, prompt + candidate_suffix(tool)), no_call=False)
        options.append((tool, scorer.score(prompt_ids + cont, n)))
    return Pick(argmax(options), tuple(options), n, prompt)


# --- argument stage and composition ---

def argument_body(body: dict, tool: dict) -> dict:
    """The serve.py request with ``tools`` = [the picked tool only]; ``tool_choice`` left at auto."""
    return {**body, "tools": [tool]}


def tool_name(tool: dict) -> str:
    return tool["function"]["name"]


def pick_scores(choice: str | None, expected: dict | None, arg_score: dict | None) -> dict:
    """The pick's per-item outcomes.

    ``name_ok`` (endpoint 1, call items): the picked option is the expected tool. ``decision_ok`` (endpoint 2):
    a call item picked any tool, a no-call item picked "no call". ``exact`` (pick tool exact): on a call item the
    right tool AND exactly one call with ``name_ok`` AND ``exact`` in the argument output; on a no-call item the
    pick is "no call". ``arg_score`` is ``score_tool_call`` on the argument output, None when none was sent.
    """
    if expected is None:
        ok = choice is NO_CALL
        return {"decision_ok": ok, "name_ok": ok, "exact": ok}
    right = choice == expected["name"]
    exact = right and arg_score is not None and arg_score["decision_ok"] and arg_score["name_ok"] and arg_score["exact"]
    return {"decision_ok": choice is not NO_CALL, "name_ok": right, "exact": bool(exact)}


def score_generation(output: str, expected: dict | None) -> dict:
    return scoring.score_tool_call(output, expected)
