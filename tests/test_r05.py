"""R05 kill test helpers: pure functions and synthetic inputs only (no zstd, no llama-bench)."""

import hashlib

import pytest

from origami import r05

ORIG = r05.SOURCE_BYTES


@pytest.mark.parametrize(
    ("zst", "ok"),
    [(ORIG * 9 // 10, True), (435_797_856, True), (435_797_857, False), (ORIG, False), (0, True)],
)
def test_size_passes_on_exact_integers(zst, ok):
    # 9 * 484,219,840 / 10 = 435,797,856 exactly; one byte more fails.
    assert r05.size_passes(ORIG, zst) is ok


def test_pair_order_alternates():
    assert [r05.pair_order(i) for i in range(4)] == [("A", "B"), ("B", "A"), ("A", "B"), ("B", "A")]


def test_added_summary_median_and_spread():
    a = [1.0] * 5
    b = [1.2, 1.5, 1.9, 2.0, 2.4]
    s = r05.added_summary(a, b)
    assert s["median_s"] == pytest.approx(0.9)
    assert (s["min_s"], s["max_s"]) == pytest.approx((0.2, 1.4))
    assert s["passes"] is True
    assert s["near_the_line"] is True


def test_added_summary_fails_above_one_second_and_not_near_line():
    s = r05.added_summary([1.0, 1.0, 1.0], [2.5, 2.6, 2.7])
    assert s["passes"] is False
    assert s["near_the_line"] is False


def test_added_summary_exactly_one_second_passes():
    assert r05.added_summary([2.0], [3.0])["passes"] is True


@pytest.mark.parametrize(("a", "b"), [([], []), ([1.0], [1.0, 2.0])])
def test_added_summary_rejects_bad_lengths(a, b):
    with pytest.raises(ValueError):
        r05.added_summary(a, b)


@pytest.mark.parametrize(
    ("clauses", "want"),
    [((True, True, True), "PASS"), ((True, True, False), "FAIL"), ((False, True, True), "FAIL"),
     ((True, False, True), "FAIL")],
)
def test_verdict_needs_all_three(clauses, want):
    assert r05.verdict(*clauses) == want


def test_clause_c_is_registered_unmet():
    assert r05.CLAUSE_C is False


def test_timed_pairs_warms_up_then_alternates():
    calls = []

    def a():
        calls.append("A")
        return 1.0

    def b():
        calls.append("B")
        return 2.0

    ta, tb = r05.timed_pairs(a, b, n=3)
    assert calls == ["A", "B", "A", "B", "B", "A", "A", "B"]
    assert (ta, tb) == ([1.0] * 3, [2.0] * 3)


def test_check_source_pins_size_and_hash(tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"abc")
    good = hashlib.sha256(b"abc").hexdigest()
    r05.check_source(f, 3, good)
    with pytest.raises(ValueError):
        r05.check_source(f, 4, good)
    with pytest.raises(ValueError):
        r05.check_source(f, 3, "0" * 64)


def test_monitor_summary(tmp_path):
    log = tmp_path / "m.jsonl"
    log.write_text(
        '{"load_avg": [2.0, 1, 1], "top": [{"name": "node", "cpu": 50.0}]}\n'
        '{"load_avg": [3.5, 1, 1], "top": [{"name": "node", "cpu": 80.0}, {"name": "x", "cpu": 5.0}]}\n'
    )
    s = r05._monitor_summary(log)
    assert s == {"samples": 2, "max_load_1m": 3.5, "busiest_other": {"node": 80.0, "x": 5.0}}
    assert r05._monitor_summary(tmp_path / "none.jsonl")["samples"] == 0
