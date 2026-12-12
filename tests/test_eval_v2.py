"""Structure, leakage and scorer-consistency checks for evals/eval_v2 (no model, no network)."""

import json
import re
import unicodedata
from functools import cache

import pytest

from origami.evals import prompts, scoring
from origami.paths import EVALS_DIR

CATEGORIES = prompts.CATEGORIES
V2 = EVALS_DIR / "eval_v2"
N_ITEMS = 200
N_NO_CALL = 30
ID_PREFIX = {"conversation": "conv2", "extraction": "ext2", "tool_calling": "tool2"}
TEXT_FIELD = {"conversation": "user", "extraction": "text", "tool_calling": "user"}
NEAR_DUP_JACCARD = 0.5  # char-bigram Jaccard on normalized text (templated requests that differ only in a slot value sit near 0.5)
_STRIP = re.compile(r"[\s\W_]+")

needs_eval_v2 = pytest.mark.skipif(
    not all((V2 / f"{c}.jsonl").is_file() for c in CATEGORIES),
    reason="evals/eval_v2 is private and not in the public repo (see evals/README.md)",
)


@cache
def items(split: str, category: str) -> tuple[dict, ...]:
    return tuple(prompts.load_split(split, category))


def norm(text: str) -> str:
    return _STRIP.sub("", unicodedata.normalize("NFKC", text).casefold())


def bigrams(text: str) -> set[str]:
    return {text[i : i + 2] for i in range(len(text) - 1)} or {text}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b)


def texts(split: str) -> list[str]:
    return [item[TEXT_FIELD[c]] for c in CATEGORIES for item in items(split, c)]


@cache
def tools_v2() -> dict:
    return json.loads((EVALS_DIR / "tools_v2.json").read_text(encoding="utf-8"))


def concrete(expected):
    """A literal value that satisfies an expectation (None, $any, $contains or literal)."""
    if isinstance(expected, dict) and "$any" in expected:
        return concrete(expected["$any"][0])
    if isinstance(expected, dict) and "$contains" in expected:
        return f"{expected['$contains']}です"
    return expected


@needs_eval_v2
@pytest.mark.parametrize("category", CATEGORIES)
def test_size_and_ids(category):
    rows = items("eval_v2", category)
    assert len(rows) == N_ITEMS
    expected_ids = [f"{ID_PREFIX[category]}-{i:03d}" for i in range(1, N_ITEMS + 1)]
    assert [r["id"] for r in rows] == expected_ids


@needs_eval_v2
def test_conversation_schema():
    for item in items("eval_v2", "conversation"):
        assert set(item) == {"id", "user", "must_include_any"}
        assert item["user"].strip()
        assert item["must_include_any"]
        for group in item["must_include_any"]:
            assert group and all(isinstance(k, str) and k.strip() for k in group), item["id"]


@needs_eval_v2
def test_extraction_expected_keys_equal_schema_keys():
    for item in items("eval_v2", "extraction"):
        assert set(item) == {"id", "schema", "text", "expected"}
        assert list(item["expected"]) == list(item["schema"]), item["id"]
        assert 1 <= len(item["schema"]) <= 5
        assert all(isinstance(d, str) and d for d in item["schema"].values())
        assert item["text"].strip()


@pytest.mark.skipif(not all((EVALS_DIR / f).is_file() for f in ("tools.json", "tools_v2.json")),
                    reason="tools.json / tools_v2.json are kept private in the public tree")
def test_tools_v2_is_superset_of_tools_v1_and_v1_untouched():
    v1 = json.loads((EVALS_DIR / "tools.json").read_text(encoding="utf-8"))
    v2 = tools_v2()
    assert set(v1) < set(v2)
    assert all(v2[name] == spec for name, spec in v1.items())
    for name, spec in v2.items():
        assert spec["type"] == "function" and spec["function"]["name"] == name


def _check_value(value, schema: dict, where: str):
    kind = schema["type"]
    if value is None:
        return
    if isinstance(value, dict):
        assert len(value) == 1 and next(iter(value)) in ("$any", "$contains"), where
        if "$any" in value:
            assert value["$any"], where
            for option in value["$any"]:
                _check_value(option, schema, where)
        else:
            assert kind == "string" and isinstance(value["$contains"], str) and value["$contains"], where
        return
    if kind == "integer":
        assert isinstance(value, int) and not isinstance(value, bool), where
    elif kind == "number":
        assert isinstance(value, (int, float)) and not isinstance(value, bool), where
    else:
        assert kind == "string" and isinstance(value, str) and value, where
    if "enum" in schema:
        assert value in schema["enum"], where


@needs_eval_v2
def test_tool_calling_items_match_tool_schema():
    rows, lib = items("eval_v2", "tool_calling"), tools_v2()
    no_call = [r for r in rows if r["expected"] is None]
    assert len(no_call) == N_NO_CALL
    assert len(rows) - len(no_call) == N_ITEMS - N_NO_CALL
    for item in rows:
        assert set(item) == {"id", "tools", "user", "expected"}
        assert item["user"].strip() and 2 <= len(item["tools"]) <= 3
        assert len(set(item["tools"])) == len(item["tools"]) and set(item["tools"]) <= set(lib), item["id"]
        expected = item["expected"]
        if expected is None:
            continue
        assert expected["name"] in item["tools"], item["id"]
        params = lib[expected["name"]]["function"]["parameters"]
        args = expected["arguments"]
        assert set(args) <= set(params["properties"]), item["id"]
        assert set(params["required"]) <= set(args), item["id"]
        for key, value in args.items():
            assert value is not None, item["id"]
            _check_value(value, params["properties"][key], f"{item['id']}.{key}")


@needs_eval_v2
def test_every_tool_is_exercised():
    used = {r["expected"]["name"] for r in items("eval_v2", "tool_calling") if r["expected"]}
    assert used == set(tools_v2())


@needs_eval_v2
@pytest.mark.parametrize("category", CATEGORIES)
def test_no_duplicates_inside_v2(category):
    normalized = [norm(item[TEXT_FIELD[category]]) for item in items("eval_v2", category)]
    assert len(set(normalized)) == len(normalized)


@needs_eval_v2
@pytest.mark.parametrize("other", ["eval", "calibration"])
def test_no_exact_or_near_duplicate_overlap_with_v1_and_calibration(other):
    theirs = [(norm(t), bigrams(norm(t))) for t in texts(other)]
    exact = {n for n, _ in theirs}
    worst = 0.0
    for text in texts("eval_v2"):
        n = norm(text)
        assert n not in exact, text
        grams = bigrams(n)
        worst = max([worst, *(jaccard(grams, g) for _, g in theirs)])
    assert worst < NEAR_DUP_JACCARD, worst


@needs_eval_v2
def test_scorer_gives_full_marks_to_perfect_extraction_answers():
    for item in items("eval_v2", "extraction"):
        answer = json.dumps({k: concrete(v) for k, v in item["expected"].items()}, ensure_ascii=False)
        result = scoring.score_extraction(answer, item["expected"])
        assert result["exact"], (item["id"], result["field_results"])


@needs_eval_v2
def test_scorer_gives_full_marks_to_perfect_tool_calling_answers():
    for item in items("eval_v2", "tool_calling"):
        expected = item["expected"]
        if expected is None:
            output = "ご質問ありがとうございます。普通にお答えします。"
        else:
            call = {"name": expected["name"], "arguments": {k: concrete(v) for k, v in expected["arguments"].items()}}
            output = f"<tool_call>\n{json.dumps(call, ensure_ascii=False)}\n</tool_call>"
        result = scoring.score_tool_call(output, expected)
        assert result["exact"] and result["decision_ok"] and result["name_ok"] and result["parse_ok"], item["id"]


@needs_eval_v2
def test_scorer_rejects_wrong_tool_and_spurious_call():
    call_item = next(r for r in items("eval_v2", "tool_calling") if r["expected"])
    wrong = '<tool_call>{"name": "no_such_tool", "arguments": {}}</tool_call>'
    assert not scoring.score_tool_call(wrong, call_item["expected"])["exact"]
    assert not scoring.score_tool_call(wrong, None)["exact"]


@needs_eval_v2
def test_scorer_gives_full_marks_to_perfect_conversation_answers():
    for item in items("eval_v2", "conversation"):
        keywords = "、".join(group[0] for group in item["must_include_any"])
        answer = f"はい、{keywords}がポイントです。ぜひ、ゆっくり試してみてくださいね。無理のない範囲で大丈夫ですよ。"
        result = scoring.score_conversation(answer, item["must_include_any"], finished=True)
        assert result["pass"], (item["id"], result["checks"])


@needs_eval_v2
def test_eval_set_wiring_keeps_default_behaviour():
    item = next(r for r in items("eval_v2", "tool_calling") if r["expected"] and r["expected"]["name"] == "navigate_to")
    _, tools = prompts.build_messages("tool_calling", item, "eval_v2")
    assert [t["function"]["name"] for t in tools] == item["tools"]
    v1_item = items("eval", "tool_calling")[0]
    default = prompts.build_messages("tool_calling", v1_item)
    assert default == prompts.build_messages("tool_calling", v1_item, "eval")
    assert [t["function"]["name"] for t in default[1]] == v1_item["tools"]
    assert prompts.load_split("eval_v2", "conversation")[0]["id"] == f"{ID_PREFIX['conversation']}-001"
