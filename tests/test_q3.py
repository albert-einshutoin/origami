import math

import pytest

from origami import q3
from origami.public.wikitext import Window


def test_title_key_matches_the_registered_example():
    assert q3.title_key(" Ise @-@ class battleship ") == q3.title_key("Ise-class battleship") == "ise-classbattleship"
    assert q3.title_key("Ａ　Ｂ") == "ab"  # NFKC first, then whitespace removed


def test_wikitext_titles_take_single_equals_headings_only():
    lines = [" = Valkyria Chronicles III = \n", " = = Gameplay = = \n", " text \n", " = Nero = "]
    assert q3.wikitext_titles(lines) == ["Valkyria Chronicles III", "Nero"]


def test_articles_containing_is_whole_article_substring():
    keys = ["abcde", "xyz", "cdxx", "ゼロ番"]
    hay, starts = q3.haystack(keys)
    assert q3.articles_containing(hay, starts, "cd") == {0, 2}
    assert q3.articles_containing(hay, starts, "dexy") == set()  # never across two articles
    assert q3.articles_containing(hay, starts, "ロ番") == {3}
    with pytest.raises(ValueError):
        q3.articles_containing(hay, starts, "")


def test_en_order_is_the_seeded_shuffle():
    import random

    ref = list(range(10))
    random.Random(20261211).shuffle(ref)
    assert q3.en_order(10) == ref


def test_en_walk_stops_after_the_page_that_reaches_ja_and_skips():
    sizes = {0: 5, 1: 5, 2: 5, 3: 5}
    walk = q3.en_walk([2, 0, 1, 3], lambda p: "wikitext" if p == 0 else None, sizes.__getitem__, ja_tokens=7)
    assert walk["used"] == [2, 1] and walk["tokens"] == 10 and walk["skipped"] == {"wikitext": 1}
    assert walk["shortfall"] == 0
    short = q3.en_walk([0, 1], lambda p: None, sizes.__getitem__, ja_tokens=30)
    assert short["shortfall"] == 20 and short["used"] == [0, 1]


def test_window_byte_ranges_move_to_char_starts():
    text = "aあb".encode()  # a, e3 81 82, b
    pieces = [b"a", b"\xe3", b"\x81\x82", b"b"]
    ws = [Window(0, 2, 1), Window(2, 4, 3)]
    assert q3.window_byte_ranges(pieces, text, ws) == [(0, 4), (4, 5)]
    with pytest.raises(ValueError):
        q3.window_byte_ranges(pieces[:-1], text, ws)


def test_scored_bytes_drop_the_unscored_tokens_and_check_the_join():
    assert q3.scored_bytes([b"ab", b"c", b"de"], b"abcde", 1) == 3
    assert q3.scored_bytes([b"", b"ab", b"cde"], b"abcde", 2) == 3  # BOS (0 bytes) then the first token
    with pytest.raises(ValueError):
        q3.scored_bytes([b"ab", b"c"], b"abcde", 1)
    with pytest.raises(ValueError):
        q3.scored_bytes([b"abc"], b"abc", 1)


def test_verdict_uses_ln_1_05():
    b = math.log(1.05)
    assert q3.verdict(-0.1, b) == "PASS"
    assert q3.verdict(b + 1e-9, 1) == "FAIL"
    assert q3.verdict(0.0, b + 1e-9) == "INCONCLUSIVE"
    assert q3.nll_per_byte([1.0, 3.0], [2, 2]) == 1.0
