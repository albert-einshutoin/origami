from fractions import Fraction

import pytest

from origami import paired


def test_table_counts_and_exact_drop():
    t = paired.table([True, True, False, False, True], [True, False, True, False, False])
    assert (t.both, t.orig_only, t.cand_only, t.neither) == (1, 2, 1, 1)
    assert t.drop == Fraction(1, 5)


def test_drop_variance_matches_sample_variance_of_differences():
    t = paired.Table(both=3, orig_only=2, cand_only=1, neither=4)
    diffs = [0] * 7 + [1, 1, -1]
    mean = sum(diffs) / 10
    s2 = sum((d - mean) ** 2 for d in diffs) / 9
    assert paired.drop_variance(t) == pytest.approx(s2 / 10)


def test_mcnemar_exact_known_values():
    assert paired.mcnemar_exact(paired.Table(5, 0, 0, 5)) == 1.0
    # b=25, c=8: two-sided binomial(33, 1/2)
    assert paired.mcnemar_exact(paired.Table(93, 25, 8, 74)) == pytest.approx(0.004551384132355452)


def test_newcombe_contains_point_estimate_and_is_symmetric_when_swapped():
    t = paired.Table(both=53, orig_only=18, cand_only=10, neither=119)
    lo, hi = paired.newcombe_paired(t)
    assert lo < float(t.drop) < hi
    lo2, hi2 = paired.newcombe_paired(paired.Table(53, 10, 18, 119))
    assert lo2 == pytest.approx(-hi) and hi2 == pytest.approx(-lo)


def test_newcombe_without_discordant_pairs_brackets_zero():
    lo, hi = paired.newcombe_paired(paired.Table(both=50, orig_only=0, cand_only=0, neither=50))
    assert lo < 0 < hi


def test_window_interval_mean_and_order():
    r = paired.window_interval([1.0, 2.0, 3.0], [1.1, 2.1, 3.2])
    assert r["mean_diff"] == pytest.approx(0.4 / 3)
    assert r["lo"] < r["mean_diff"] < r["hi"]
    with pytest.raises(ValueError):
        paired.window_interval([1.0], [1.0])
