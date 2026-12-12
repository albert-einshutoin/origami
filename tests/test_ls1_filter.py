"""LS-1 mix: the disjointness filter, the unit makers, dedup and the every-5th hold-out sampler (no model, no network)."""

import pytest

from origami import ls1
from origami.evals import prompts
from origami.paths import EVALS_DIR, PROJECT_ROOT

CATEGORIES = prompts.CATEGORIES


def index_of(items_by_set):
    return ls1.EvalIndex.build(items_by_set)


CONV = {"id": "conv-x", "user": "最近よく眠れないんだけど、何かいい方法はある？",
        "must_include_any": [["寝", "睡眠"], ["スマホ", "同じ時間"]]}
TOOL = {"id": "tool-x", "tools": ["get_weather"], "user": "大阪の天気を教えて。",
        "expected": {"name": "get_weather", "arguments": {"city": "大阪"}}}
EXT = {"id": "ext-x", "schema": {"name": "氏名"}, "text": "短い文。",
       "expected": {"name": "あいうえおかきくけこさしすせそたちつてとなにぬねの"}}
SMALL = index_of({"eval": [("conversation", CONV), ("tool_calling", TOOL), ("extraction", EXT)]})


def test_norm_matches_eval_v2_helper():
    from test_eval_v2 import norm as v2_norm
    for text in ["ＡＢＣ　def！", "大阪の天気を教えて。", " a_b-c ", "Ⅻ ｶﾞ"]:
        assert ls1.norm(text) == v2_norm(text)


def test_item_strings_split_own_texts_from_other_strings():
    own, other = ls1.item_strings(TOOL, "tool_calling", "eval")
    assert own == ["大阪の天気を教えて。"]
    assert "conv-x" not in other and "get_weather" in other and "大阪" in other
    cal = {"id": "c", "user": "u", "reference": "参照の文", "reference_text": "rt", "tools": ["t"]}
    own, _ = ls1.item_strings(cal, "tool_calling", "calibration")
    assert sorted(own) == ["rt", "u", "参照の文"]
    own, other = ls1.item_strings({"id": "c", "text": "t", "reference": {"name": "x"}}, "extraction", "calibration")
    assert own == ["t"] and other == ["x"]


def test_exact_containment_drops_either_direction():
    assert SMALL.matches("ニュース本文。大阪の天気を、教えて！ 以上。") == {"eval"}
    assert SMALL.matches("天気を教え") == {"eval"}  # unit contained in an item text


def test_short_keywords_alone_do_not_drop():
    assert SMALL.matches("昨夜はよく寝た。スマホは見なかった。毎日同じ時間に起きる習慣がある。") == set()
    assert SMALL.matches("The weather in Osaka today.") == set()


def test_near_duplicate_threshold():
    a = "京都の天気を教えて"  # differs from the item text in a slot value
    grams = ls1.bigrams(ls1.norm(a))
    item = ls1.bigrams(ls1.norm(TOOL["user"]))
    j = len(grams & item) / len(grams | item)
    assert (SMALL.matches(a) == {"eval"}) == (j >= ls1.NEAR_DUP_JACCARD)
    assert j >= ls1.NEAR_DUP_JACCARD
    assert SMALL.matches("東京で明日傘はいる？") == set()


def test_near_duplicate_checked_per_line_of_a_long_unit():
    filler = "\n".join(f"段落{i}はニュースの本文で、地域の出来事を報告している。" for i in range(40))
    assert SMALL.matches(filler) == set()
    assert SMALL.matches(filler + "\n京都の天気を教えて") == {"eval"}


def test_shared_span_of_twenty_normalized_chars():
    span20 = "あいうえおかきくけこさしすせそたちつてと"  # from a non-own string (an expected value)
    assert len(span20) == ls1.SPAN
    assert SMALL.matches("前置き" + span20 + "後書き") == {"eval"}
    assert SMALL.matches("前置き" + span20[:19] + "後書き") == set()
    long_own = index_of({"eval_v2": [("extraction", {"id": "e", "text": "x" * 5 + span20 * 2, "expected": {}})]})
    assert long_own.matches("ほかの文" + span20 + "ほかの文") == {"eval_v2"}


def test_drop_is_attributed_to_every_matching_set():
    both = index_of({"eval": [("tool_calling", TOOL)], "calibration": [("tool_calling", TOOL)]})
    assert both.matches("大阪の天気を教えて") == {"eval", "calibration"}


@pytest.mark.parametrize("split", ["eval", "calibration"])
def test_every_committed_eval_text_is_dropped_by_the_real_index(split):
    missing = [c for c in CATEGORIES if not (EVALS_DIR / split / f"{c}.jsonl").is_file()]
    if missing:
        pytest.skip(f"{split}: {missing} kept private in the public tree")
    idx = index_of({split: [(c, it) for c in CATEGORIES for it in prompts.load_split(split, c)]})
    for c in CATEGORIES:
        for item in prompts.load_split(split, c):
            for text in ls1.item_strings(item, c, split)[0]:
                assert split in idx.matches(text)


@pytest.mark.skipif(not (EVALS_DIR / "eval_v2" / "conversation.jsonl").is_file(), reason="eval_v2 is private")
def test_every_eval_v2_text_is_dropped_by_the_real_index():
    idx = index_of({"eval_v2": [(c, it) for c in CATEGORIES for it in prompts.load_split("eval_v2", c)]})
    misses = sum("eval_v2" not in idx.matches(t) for c in CATEGORIES for it in prompts.load_split("eval_v2", c)
                 for t in ls1.item_strings(it, c, "eval_v2")[0])
    assert misses == 0


def test_wikitext_articles_split_at_level_one_headings_only():
    rows = ["", " = A = \n", "", " a text . \n", " = = Sub = = \n", " more \n", " = B = \n", " b \n"]
    assert ls1.wikitext_articles(rows) == [" = A = \n a text . \n = = Sub = = \n more ", " = B = \n b "]


def test_strip_wikitext_rules():
    raw = ("{{date|2020}}'''東京'''で[[大雨|豪雨]]があった。<ref>出典</ref>\n"
           "== 関連記事 ==\n[[ファイル:x.jpg|thumb|説明[[リンク]]]]\n{|\n| 表 |}\n"
           "[https://example.org 外部] [[w:ja:大阪|大阪]] [[en:Rain]]\n[[カテゴリ:天気]]\n<!-- c -->__NOTOC__")
    assert ls1.strip_wikitext(raw) == "東京で豪雨があった。\n関連記事\n外部 大阪"


def test_oasst_text_joins_turns_without_roles():
    row = {"conversations": [{"role": "user", "content": "質問"}, {"role": "assistant", "content": "答え"}]}
    assert ls1.oasst_text(row) == "質問\n答え"


def test_draw_puts_every_fifth_unit_in_holdout_and_draws_on_to_a_multiple_of_five():
    tokens = [10] * 100
    kept = [i % 7 != 0 for i in range(100)]
    d = ls1.draw(100, kept.__getitem__, tokens.__getitem__, fit_quota=200)
    order = [i for i in ls1.seed_order(100) if kept[i]]
    drawn = order[:25]  # the 20th fit unit (200 tokens) is position 24; one more reaches 25, a multiple of 5
    assert d.fit == tuple(i for p, i in enumerate(drawn, 1) if p % 5) and len(d.fit) == 20
    assert d.holdout == tuple(drawn[4::5]) and len(d.holdout) == 5
    assert (d.holdout_tokens, d.fit_tokens, d.duplicates) == (50, 200, 0)
    assert not set(d.holdout) & set(d.fit) and all(kept[i] for i in d.holdout + d.fit)
    assert d == ls1.draw(100, kept.__getitem__, tokens.__getitem__, fit_quota=200)


@pytest.mark.parametrize("fit_quota", [1, 7, 35, 40, 41, 123, 160, 333])
def test_holdout_is_exactly_twenty_percent_of_drawn_units(fit_quota):
    sizes = [1 + (i * 37) % 11 for i in range(400)]
    d = ls1.draw(400, lambda i: i % 9 != 0, sizes.__getitem__, fit_quota=fit_quota)
    drawn = len(d.fit) + len(d.holdout)
    assert drawn % 5 == 0 and len(d.holdout) * 5 == drawn and len(d.holdout) / drawn == 0.2
    assert d.fit_tokens >= fit_quota
    assert sum(sizes[i] for i in d.fit[:-4]) < fit_quota  # the previous multiple of 5 had not reached the quota


def test_draw_extends_past_the_quota_by_at_most_four_units():
    d = ls1.draw(20, lambda i: True, lambda i: 10, fit_quota=35)  # fit reaches 40 at position 4; position 5 closes
    assert len(d.fit) == 4 and len(d.holdout) == 1 and d.fit_tokens == 40


def test_draw_raises_when_units_run_out_before_a_multiple_of_five():
    with pytest.raises(ls1.QuotaNotMet):
        ls1.draw(4, lambda i: True, lambda i: 10, fit_quota=10)


def test_dedup_keeps_the_first_occurrence_in_seed_order_and_counts_drops():
    texts = ["a", "A ", "b", "c", "b", "x"]
    kept = [True, True, True, True, True, False]
    order = ls1.seed_order(6)
    unique, dropped = ls1.dedup(order, kept.__getitem__, lambda i: ls1.norm(texts[i]))
    first = {}
    for i in order:
        if kept[i]:
            first.setdefault(ls1.norm(texts[i]), i)
    assert unique == tuple(i for i in order if kept[i] and first[ls1.norm(texts[i])] == i)
    assert dropped == 2 and len(unique) == 3


def test_draw_never_puts_one_normalized_string_in_both_parts():
    texts = [f"t{i % 13}" for i in range(400)]
    d = ls1.draw(400, lambda i: True, lambda i: 1, fit_quota=8, key=lambda i: ls1.norm(texts[i]))
    assert d.duplicates == 400 - 13
    assert not {texts[i] for i in d.fit} & {texts[i] for i in d.holdout}


def test_draw_raises_when_a_source_runs_out():
    with pytest.raises(ls1.QuotaNotMet):
        ls1.draw(10, lambda i: True, lambda i: 10, fit_quota=100)


def _ls1_mix():
    import sys

    scripts = str(PROJECT_ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import ls1_mix

    return ls1_mix


def test_wikitext_train_is_pinned_and_another_file_is_rejected(tmp_path):
    mix = _ls1_mix()
    _, sha, size = mix.FILES["wikitext2_train"]
    assert sha == "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7" and size == 6_357_543
    other = tmp_path / "validation-00000-of-00001.parquet"
    other.write_bytes(b"not the train split")
    with pytest.raises(SystemExit, match="sha256"):
        mix.check(other, sha, size)


def test_real_wikitext_validation_parquet_is_rejected():
    mix = _ls1_mix()
    _, sha, size = mix.FILES["wikitext2_train"]
    hub = PROJECT_ROOT / ".cache" / "hf" / "hub" / "datasets--Salesforce--wikitext" / "snapshots"
    found = sorted(hub.glob("*/wikitext-2-raw-v1/validation-00000-of-00001.parquet"))
    if not found:
        pytest.skip("cached WikiText-2 validation parquet not present")
    with pytest.raises(SystemExit):
        mix.check(found[0], sha, size)
