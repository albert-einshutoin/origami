"""Own eval (eval_v2) through ``llama-server`` with greedy decoding, with and without E19 penalties.

The server applies the GGUF's own chat template (``--jinja``) and parses each model's native
tool-call format into ``tool_calls``; those are written back as ``<tool_call>{json}</tool_call>``
text so the existing scorer judges every model the same way. Thinking is off
(``enable_thinking: false``). ``--reasoning-format deepseek`` moves think text out of the
content (``none`` would also echo the template's empty prefilled think block); any non-empty
thinking is put back as ``<think>...</think>`` so the conversation check ``no_think_tag`` sees it,
as it does in the transformers runner.
"""

from __future__ import annotations

import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from origami.evals import prompts, runner
from origami.ffn.llamacpp import BIN

GREEDY = {"samplers": ["top_k"], "top_k": 1, "seed": 0, "cache_prompt": False}
FINISHED = ("stop", "tool_calls")
STARTUP_TIMEOUT_S = 600
REQUEST_TIMEOUT_S = 900


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def with_thinking(content: str | None, reasoning: str | None) -> str:
    """Content with any non-empty extracted thinking restored in front as a think block."""
    content = content or ""
    if reasoning and reasoning.strip():
        return f"<think>{reasoning}</think>{content}"
    return content


def tool_calls_to_text(content: str | None, tool_calls: list[dict] | None) -> str:
    """Assistant text plus one ``<tool_call>`` block per parsed call, in the scorer's format.

    Arguments that are not valid JSON are kept as the raw string, which the scorer rejects.
    """
    parts = [content or ""]
    for call in tool_calls or []:
        fn = call.get("function", {})
        raw = fn.get("arguments", "{}")
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            args = raw
        parts.append("<tool_call>" + json.dumps({"name": fn.get("name"), "arguments": args}, ensure_ascii=False)
                     + "</tool_call>")
    return "\n".join(p for p in parts if p)


class Server:
    """``llama-server`` on a free local port; use as a context manager."""

    def __init__(self, model: Path, ctx: int, threads: int, log: Path):
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.cmd = [str(BIN / "llama-server"), "-m", str(model), "-c", str(ctx), "-ngl", "99", "-t", str(threads),
                    "-np", "1", "--jinja", "--reasoning-format", "deepseek", "--host", "127.0.0.1",
                    "--port", str(self.port)]
        self.log = log
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> Server:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.log, "w", encoding="utf-8")
        self.proc = subprocess.Popen(self.cmd, stdout=fh, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + STARTUP_TIMEOUT_S
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self.proc.returncode}; see {self.log}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as r:
                    if r.status == 200:
                        return self
            except (urllib.error.URLError, ConnectionError):
                pass
            time.sleep(1)
        self.__exit__()
        raise RuntimeError(f"llama-server not healthy after {STARTUP_TIMEOUT_S} s; see {self.log}")

    def __exit__(self, *exc) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            self.proc = None

    def chat(self, body: dict) -> dict:
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as r:
            return json.loads(r.read())


def request_body(category: str, item: dict, eval_set: str, arm: dict) -> dict:
    messages, tools = prompts.build_messages(category, item, eval_set)
    body = {"messages": messages, "max_tokens": runner.MAX_NEW_TOKENS[category],
            "chat_template_kwargs": {"enable_thinking": prompts.ENABLE_THINKING}, **GREEDY, **arm}
    if tools:
        body["tools"] = tools
    return body


def generate(server: Server, category: str, item: dict, eval_set: str, arm: dict) -> dict:
    """One greedy generation. A server error is recorded on the item (scored as a failure), not hidden."""
    try:
        resp = server.chat(request_body(category, item, eval_set, arm))
    except urllib.error.HTTPError as e:
        return {"output": "", "finished": False, "new_tokens": 0, "error": f"HTTP {e.code}: {e.read()[:300]!r}"}
    choice = resp["choices"][0]
    msg = choice["message"]
    content = with_thinking(msg.get("content"), msg.get("reasoning_content"))
    text = tool_calls_to_text(content, msg.get("tool_calls")) if category == "tool_calling" else content
    usage, timings = resp.get("usage", {}), resp.get("timings", {})
    return {"output": text, "finished": choice.get("finish_reason") in FINISHED,
            "finish_reason": choice.get("finish_reason"), "new_tokens": usage.get("completion_tokens"),
            "prompt_tokens": usage.get("prompt_tokens"), "prompt_ms": timings.get("prompt_ms"),
            "predicted_ms": timings.get("predicted_ms")}


def run_category(server: Server, category: str, eval_set: str, limit: int, arm: dict) -> tuple[dict, list[dict]]:
    items = prompts.load_split(eval_set, category)[: limit or None]
    start = time.perf_counter()
    records, scores = [], []
    for item in items:
        gen = generate(server, category, item, eval_set, arm)
        item_score = runner.score(category, item, gen["output"], gen["finished"])
        scores.append(item_score)
        records.append({"id": item["id"], "category": category, **gen, "score": item_score})
    errors = sum("error" in r for r in records)
    if records and errors == len(records):
        raise RuntimeError(f"every {category} request failed; first: {records[0]['error']}")
    summary = {**runner.aggregate(category, scores), "seconds": time.perf_counter() - start, "errors": errors}
    return summary, records
