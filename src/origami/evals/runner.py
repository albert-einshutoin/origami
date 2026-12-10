"""Run the eval set on a loaded model with greedy decoding (batch size 1)."""

from __future__ import annotations

import time

import torch

from origami.evals import prompts, scoring
from origami.modeling import Loaded, greedy_kwargs

MAX_NEW_TOKENS = {"conversation": 512, "extraction": 192, "tool_calling": 128}


def render(tokenizer, messages: list[dict], tools: list[dict] | None, add_generation_prompt: bool) -> dict:
    return tokenizer.apply_chat_template(
        messages,
        tools=tools,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=prompts.ENABLE_THINKING,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )


def _generate(loaded: Loaded, category: str, item: dict, eval_set: str) -> tuple[str, bool, int]:
    messages, tools = prompts.build_messages(category, item, eval_set)
    enc = render(loaded.tokenizer, messages, tools, add_generation_prompt=True)
    ids = enc["input_ids"].to(loaded.device)
    with torch.inference_mode():
        out = loaded.model.generate(
            input_ids=ids,
            attention_mask=enc["attention_mask"].to(loaded.device),
            max_new_tokens=MAX_NEW_TOKENS[category],
            **greedy_kwargs(loaded.tokenizer),
        )
    new = out[0, ids.shape[1] :].tolist()
    eos = loaded.model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    finished = bool(new) and new[-1] in eos_ids
    return loaded.tokenizer.decode(new, skip_special_tokens=True), finished, len(new)


def score(category: str, item: dict, text: str, finished: bool) -> dict:
    if category == "conversation":
        return scoring.score_conversation(text, item["must_include_any"], finished)
    if category == "extraction":
        return scoring.score_extraction(text, item["expected"])
    return scoring.score_tool_call(text, item["expected"])


def aggregate(category: str, scores: list[dict]) -> dict:
    n = len(scores)
    if category == "conversation":
        return {
            "n": n,
            "pass_rate": sum(s["pass"] for s in scores) / n,
            "rubric_mean": sum(s["rubric"] for s in scores) / n,
            "check_rates": {k: sum(s["checks"][k] for s in scores) / n for k in scores[0]["checks"]},
        }
    if category == "extraction":
        return {
            "n": n,
            "exact_rate": sum(s["exact"] for s in scores) / n,
            "field_accuracy": sum(s["fields_correct"] for s in scores) / sum(s["fields_total"] for s in scores),
            "json_rate": sum(s["json_ok"] for s in scores) / n,
        }
    return {
        "n": n,
        "exact_rate": sum(s["exact"] for s in scores) / n,
        "name_accuracy": sum(s["name_ok"] for s in scores) / n,
        "decision_accuracy": sum(s["decision_ok"] for s in scores) / n,
        "parse_rate": sum(s["parse_ok"] for s in scores) / n,
    }


def run(loaded: Loaded, limit: int | None = None, eval_set: str = "eval") -> tuple[dict, list[dict]]:
    """Returns (summary per category, per-item records). eval_set: "eval" (default) or "eval_v2"."""
    summary, records = {}, []
    for category in prompts.CATEGORIES:
        items = prompts.load_split(eval_set, category)[:limit]
        start = time.perf_counter()
        scores = []
        for item in items:
            text, finished, n_tokens = _generate(loaded, category, item, eval_set)
            item_score = score(category, item, text, finished)
            scores.append(item_score)
            records.append({"id": item["id"], "category": category, "output": text,
                            "finished": finished, "new_tokens": n_tokens, "score": item_score})
        summary[category] = {**aggregate(category, scores), "seconds": time.perf_counter() - start}
    return summary, records
