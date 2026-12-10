"""Fixed prompt builders shared by the eval set and the calibration set.

Thinking mode is OFF everywhere (``enable_thinking=False``); see docs/decisions.md.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

from origami.paths import EVALS_DIR

CATEGORIES = ("conversation", "extraction", "tool_calling")
# Eval set -> tool library file (the calibration split always uses tools.json).
TOOLS_FILES = {"eval": "tools.json", "eval_v2": "tools_v2.json"}
ENABLE_THINKING = False

EXTRACTION_SYSTEM = (
    "あなたは情報抽出アシスタントです。指定されたキーだけを持つJSONオブジェクトを1つだけ出力してください。"
    "説明文は書かないでください。本文に情報がない値は null にしてください。"
)
TOOL_SYSTEM = (
    "あなたは日本語で応答するアシスタントです。今日は2026年4月1日（水）です。"
    "ツールで対応できる依頼にはツールを呼び出してください。ツールが不要な質問には普通に答えてください。"
)


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_split(split: str, category: str) -> list[dict]:
    """split is 'eval', 'eval_v2' or 'calibration'."""
    return load_jsonl(EVALS_DIR / split / f"{category}.jsonl")


@cache
def tool_library(tools_file: str = "tools.json") -> dict[str, dict]:
    return json.loads((EVALS_DIR / tools_file).read_text(encoding="utf-8"))


def extraction_user(schema: dict[str, str], text: str) -> str:
    keys = "\n".join(f"- {key}: {desc}" for key, desc in schema.items())
    return f"次の文章から以下のキーを抽出し、JSONで出力してください。\nキー:\n{keys}\n\n文章:\n{text}"


def build_messages(category: str, item: dict, eval_set: str = "eval") -> tuple[list[dict], list[dict] | None]:
    """(messages, tools) for the prompt part of an item (no assistant turn)."""
    if category == "conversation":
        return [{"role": "user", "content": item["user"]}], None
    if category == "extraction":
        return [
            {"role": "system", "content": EXTRACTION_SYSTEM},
            {"role": "user", "content": extraction_user(item["schema"], item["text"])},
        ], None
    if category == "tool_calling":
        library = tool_library(TOOLS_FILES[eval_set])
        tools = [library[name] for name in item["tools"]]
        return [{"role": "system", "content": TOOL_SYSTEM}, {"role": "user", "content": item["user"]}], tools
    raise ValueError(f"unknown category: {category}")


def reference_message(category: str, item: dict) -> dict:
    """Assistant turn built from a calibration item's reference answer."""
    ref = item["reference"]
    if category == "conversation":
        return {"role": "assistant", "content": ref}
    if category == "extraction":
        return {"role": "assistant", "content": json.dumps(ref, ensure_ascii=False)}
    if ref is None:
        return {"role": "assistant", "content": item["reference_text"]}
    call = {"type": "function", "function": {"name": ref["name"], "arguments": ref["arguments"]}}
    return {"role": "assistant", "content": "", "tool_calls": [call]}
