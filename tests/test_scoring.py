from origami.evals.scoring import (
    is_japanese,
    parse_json_object,
    score_conversation,
    score_extraction,
    score_tool_call,
    value_match,
)


def test_value_match_literal_normalizes_width_and_numbers():
    assert value_match("２８", 28)
    assert value_match("第３会議室", "第3会議室")
    assert value_match("『星降る港町』", "星降る港町")
    assert not value_match("27", 28)


def test_value_match_any_contains_and_null():
    assert value_match("大阪市", {"$any": ["大阪", "大阪市"]})
    assert value_match("明るい日陰に置く", {"$contains": "日陰"})
    assert value_match(None, None)
    assert value_match("", None)
    assert value_match("x", None, present=False)
    assert not value_match("不明な人", None)
    assert not value_match(None, "x")


def test_parse_json_object_handles_fences_and_garbage():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('結果: {"a": "b"} 以上') == {"a": "b"}
    assert parse_json_object("no json") is None
    assert parse_json_object("{broken") is None


def test_score_extraction_counts_fields():
    result = score_extraction('{"name": "山本美咲", "age": "28", "city": "東京"}', {"name": "山本美咲", "age": 28, "city": "横浜市"})
    assert result["json_ok"] and result["fields_correct"] == 2 and not result["exact"]
    assert not score_extraction("わかりません", {"a": 1})["json_ok"]


def test_score_tool_call_exact_and_wrong_args():
    out = '<tool_call>\n{"name": "set_timer", "arguments": {"minutes": 3}}\n</tool_call>'
    assert score_tool_call(out, {"name": "set_timer", "arguments": {"minutes": 3}})["exact"]
    wrong = score_tool_call(out, {"name": "set_timer", "arguments": {"minutes": 5}})
    assert wrong["name_ok"] and not wrong["exact"]
    assert not score_tool_call(out, {"name": "set_alarm", "arguments": {}})["name_ok"]


def test_score_tool_call_no_call_expected():
    assert score_tool_call("こんにちは！元気です。", None)["exact"]
    assert not score_tool_call('<tool_call>{"name": "get_weather", "arguments": {}}</tool_call>', None)["exact"]


def test_score_tool_call_rejects_invalid_json_and_multiple_calls():
    assert not score_tool_call("<tool_call>{oops}</tool_call>", {"name": "x", "arguments": {}})["parse_ok"]
    two = '<tool_call>{"name": "x", "arguments": {}}</tool_call><tool_call>{"name": "x", "arguments": {}}</tool_call>'
    assert not score_tool_call(two, {"name": "x", "arguments": {}})["decision_ok"]


def test_is_japanese_rejects_english_and_chinese():
    assert is_japanese("今日は晴れています。散歩に行きましょう。")
    assert not is_japanese("This is an English answer.")
    assert not is_japanese("东京天气很好")


def test_score_conversation_rubric():
    ok = score_conversation("よく眠るには、寝る前にスマホを見ないことです。", [["眠", "寝"], ["スマホ"]], finished=True)
    assert ok["pass"] and ok["rubric"] == 1.0
    loop = score_conversation("同じ文を繰り返します。同じ文を繰り返します。" * 5, [], finished=False)
    assert not loop["checks"]["no_loop"] and not loop["checks"]["finished"] and not loop["pass"]
