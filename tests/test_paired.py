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


def test_exact_drop_variance_matches_float():
    t = paired.Table(93, 25, 8, 74)
    for ddof in (0, 1):
        assert float(paired.exact_drop_variance(t, ddof)) == pytest.approx(paired.drop_variance(t, ddof))


def test_lower_bound_above_is_exact_at_the_margin():
    margin, mean = Fraction(1, 100), Fraction(3, 100)
    var = ((mean - margin) / paired.Z95_EXACT) ** 2  # lower bound equals the margin exactly
    assert not paired.lower_bound_above(mean, var, margin)
    assert paired.lower_bound_above(mean, var - Fraction(1, 10**30), margin)
    assert paired.upper_bound_within(-Fraction(1, 100), var, margin)  # upper bound equals the margin exactly
    assert not paired.upper_bound_within(-Fraction(1, 100), var + Fraction(1, 10**30), margin)
    assert not paired.lower_bound_above(margin, Fraction(0), margin)  # a drop of exactly the margin is not above it


def test_stage_a_exact_call_matches_float_on_recorded_tables():
    tables = [paired.Table(93, 25, 8, 74), paired.Table(43, 12, 8, 137), paired.Table(81, 6, 2, 111),
              paired.Table(129, 4, 6, 61), paired.Table(101, 21, 15, 63), paired.Table(53, 18, 10, 119)]
    mean = sum(t.drop for t in tables) / 6
    assert mean == Fraction(37, 1200)
    var = sum(paired.exact_drop_variance(t) for t in tables) / 36
    lo, _ = paired.mean_drop_interval(float(var), float(mean))
    assert paired.lower_bound_above(mean, var, Fraction(1, 100)) == (lo > 0.01) is True


@pytest.mark.parametrize("t", [paired.Table(33, 45, 18, 104), paired.Table(120, 15, 7, 58), paired.Table(49, 39, 3, 109),
                               paired.Table(53, 18, 10, 119), paired.Table(50, 0, 0, 50), paired.Table(0, 3, 0, 197),
                               paired.Table(190, 0, 10, 0), paired.Table(100, 7, 7, 86)])
def test_newcombe_exact_comparison_matches_float_bounds(t):
    lo, hi = paired.newcombe_paired(t)
    for margin in (Fraction(5, 100), Fraction(0), Fraction(-3, 100)):
        lo_above, hi_within = paired.newcombe_vs_margin(t, margin)
        assert lo_above == (lo > float(margin)) and hi_within == (hi <= float(margin))


def test_newcombe_interval_encloses_float_bounds():
    t = paired.Table(120, 15, 7, 58)
    lo_iv, hi_iv = paired._newcombe_iv(t, 128)
    lo, hi = paired.newcombe_paired(t)
    assert abs(float(lo_iv.lo) - lo) < 1e-12 and abs(float(hi_iv.hi) - hi) < 1e-12
    assert hi_iv.hi - hi_iv.lo < Fraction(1, 2**100)
