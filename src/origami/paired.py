"""Paired statistics for the prospective procedure (docs/success-criteria.md, "Prospective procedure").

Every comparison is per item on the same items, original vs candidate. A "drop" is original minus candidate,
so a positive drop means the candidate is worse.
- Public tasks: per-item differences d_i in {-1, 0, 1}; the drop is mean(d); its variance is s^2 / n (sample
  variance). The six-task mean drop is the mean of the per-task drops, with variance sum(var_t) / 36.
- Own eval: the drop in pass rate with Newcombe's score interval for paired proportions (method 10) and the
  exact McNemar test.
- Perplexity: per-window mean token NLL, paired over windows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

Z95 = 1.959963984540054


@dataclass(frozen=True)
class Table:
    """2x2 paired counts: both right, original only, candidate only, neither."""

    both: int
    orig_only: int
    cand_only: int
    neither: int

    @property
    def n(self) -> int:
        return self.both + self.orig_only + self.cand_only + self.neither

    @property
    def orig_k(self) -> int:
        return self.both + self.orig_only

    @property
    def cand_k(self) -> int:
        return self.both + self.cand_only

    @property
    def drop(self) -> Fraction:
        return Fraction(self.orig_only - self.cand_only, self.n)


def table(orig: list[bool], cand: list[bool]) -> Table:
    if len(orig) != len(cand):
        raise ValueError("paired lists differ in length")
    pairs = list(zip(orig, cand))
    return Table(sum(o and c for o, c in pairs), sum(o and not c for o, c in pairs),
                 sum(c and not o for o, c in pairs), sum(not o and not c for o, c in pairs))


def drop_variance(t: Table, ddof: int = 1) -> float:
    """Variance of the mean per-item difference: s^2 / n, with s^2 = (sum d^2 - n mean^2) / (n - ddof)."""
    n = t.n
    m = float(t.drop)
    return ((t.orig_only + t.cand_only) - n * m * m) / (n - ddof) / n


def mean_drop_interval(v: float, drop: float) -> tuple[float, float]:
    half = Z95 * math.sqrt(v)
    return drop - half, drop + half


def mcnemar_exact(t: Table) -> float:
    """Two-sided exact McNemar p: binomial(b + c, 1/2) on the discordant pairs."""
    m = t.orig_only + t.cand_only
    if m == 0:
        return 1.0
    k = min(t.orig_only, t.cand_only)
    tail = sum(math.comb(m, i) for i in range(k + 1)) / 2**m
    return min(1.0, 2 * tail)


def wilson(k: int, n: int) -> tuple[float, float]:
    p, z2 = k / n, Z95 * Z95
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return centre - half, centre + half


def newcombe_paired(t: Table) -> tuple[float, float]:
    """Newcombe (1998) method 10: score interval for p_orig - p_cand on paired data."""
    a, b, c, d, n = t.both, t.orig_only, t.cand_only, t.neither, t.n
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n)
    l2, u2 = wilson(a + c, n)
    denom = (a + b) * (c + d) * (a + c) * (b + d)
    if denom == 0:
        phi = 0.0
    else:
        num = a * d - b * c
        if num > 0:
            num = max(num - n / 2, 0.0)
        phi = num / math.sqrt(denom)
    diff = p1 - p2
    lo = diff - math.sqrt(max((p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2, 0.0))
    hi = diff + math.sqrt(max((u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2, 0.0))
    return lo, hi


def window_interval(orig_nll: list[float], cand_nll: list[float], z: float = Z95) -> dict:
    """Paired interval over windows for the change in mean token NLL (candidate minus original).

    Inputs are per-window mean token NLLs. Windows carry the same token count, so the mean of the
    per-window differences equals the difference of the pooled means.
    """
    if len(orig_nll) != len(cand_nll) or len(orig_nll) < 2:
        raise ValueError("need two equal-length lists of at least 2 windows")
    diffs = [c - o for o, c in zip(orig_nll, cand_nll)]
    n = len(diffs)
    mean = sum(diffs) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in diffs) / (n - 1))
    half = z * sd / math.sqrt(n)
    return {"n_windows": n, "mean_diff": mean, "sd": sd, "lo": mean - half, "hi": mean + half}


# Exact boundary comparisons (success-criteria.md, "Prospective procedure", item 1: "never floats").
# Z95 enters as the exact rational value of the float constant above, so the exact and float paths use the same z.

Z95_EXACT = Fraction(Z95)
_MAX_BITS = 4096


def exact_drop_variance(t: Table, ddof: int = 1) -> Fraction:
    """``drop_variance`` as a Fraction."""
    n, m = t.n, t.drop
    return (Fraction(t.orig_only + t.cand_only) - n * m * m) / (n - ddof) / n


def lower_bound_above(mean: Fraction, var: Fraction, margin: Fraction) -> bool:
    """Exactly: mean - Z95 * sqrt(var) > margin."""
    gap = mean - margin
    return gap > 0 and gap * gap > Z95_EXACT * Z95_EXACT * var


def upper_bound_within(mean: Fraction, var: Fraction, margin: Fraction) -> bool:
    """Exactly: mean + Z95 * sqrt(var) <= margin."""
    room = margin - mean
    return room >= 0 and room * room >= Z95_EXACT * Z95_EXACT * var


@dataclass(frozen=True)
class _Iv:
    """A closed interval [lo, hi] of rationals that contains the true value."""

    lo: Fraction
    hi: Fraction

    def __add__(self, o: "_Iv") -> "_Iv":
        return _Iv(self.lo + o.lo, self.hi + o.hi)

    def __sub__(self, o: "_Iv") -> "_Iv":
        return _Iv(self.lo - o.hi, self.hi - o.lo)

    def __mul__(self, o: "_Iv") -> "_Iv":
        ps = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        return _Iv(min(ps), max(ps))


def _pt(x: Fraction | int) -> _Iv:
    return _Iv(Fraction(x), Fraction(x))


def _sqrt(x: _Iv, bits: int) -> _Iv:
    """Encloses sqrt(max(x, 0)) to within 2**-bits on each side."""
    scale = 1 << bits

    def floor_root(q: Fraction) -> Fraction:
        q = max(q, Fraction(0))
        return Fraction(math.isqrt(q.numerator * scale * scale // q.denominator), scale)

    def ceil_root(q: Fraction) -> Fraction:
        q = max(q, Fraction(0))
        num = -(-q.numerator * scale * scale // q.denominator)
        r = math.isqrt(num)
        return Fraction(r if r * r == num else r + 1, scale)

    return _Iv(floor_root(x.lo), ceil_root(x.hi))


def _wilson_iv(k: int, n: int, bits: int) -> tuple[_Iv, _Iv]:
    p, z2 = Fraction(k, n), Z95_EXACT * Z95_EXACT
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    root = _sqrt(_pt(p * (1 - p) / n + z2 / (4 * n * n)), bits)
    scale = Z95_EXACT / (1 + z2 / n)
    half = _Iv(root.lo * scale, root.hi * scale)
    return _pt(centre) - half, _pt(centre) + half


def _newcombe_iv(t: Table, bits: int) -> tuple[_Iv, _Iv]:
    """``newcombe_paired`` in interval arithmetic: each returned interval contains the exact bound."""
    a, b, c, d, n = t.both, t.orig_only, t.cand_only, t.neither, t.n
    p1, p2 = _pt(Fraction(a + b, n)), _pt(Fraction(a + c, n))
    l1, u1 = _wilson_iv(a + b, n, bits)
    l2, u2 = _wilson_iv(a + c, n, bits)
    denom = (a + b) * (c + d) * (a + c) * (b + d)
    if denom == 0:
        phi = _pt(0)
    else:
        num = Fraction(a * d - b * c)
        if num > 0:
            num = max(num - Fraction(n, 2), Fraction(0))
        root = _sqrt(_pt(denom), bits)
        inv = _Iv(1 / root.hi, 1 / root.lo)
        phi = _pt(num) * inv
    two = _pt(2)
    x1, y2 = p1 - l1, u2 - p2
    x2, y1 = u1 - p1, p2 - l2
    lo = p1 - p2 - _sqrt(x1 * x1 - two * phi * x1 * y2 + y2 * y2, bits)
    hi = p1 - p2 + _sqrt(x2 * x2 - two * phi * x2 * y1 + y1 * y1, bits)
    return lo, hi


def newcombe_vs_margin(t: Table, margin: Fraction) -> tuple[bool, bool]:
    """Exactly: (Newcombe lower bound > margin, Newcombe upper bound <= margin).

    Refines the enclosure until each comparison is decided. A bound equal to the margin within 2**-4096 raises.
    """
    bits = 64
    while bits <= _MAX_BITS:
        lo, hi = _newcombe_iv(t, bits)
        lo_known = lo.lo > margin or lo.hi <= margin
        hi_known = hi.hi <= margin or hi.lo > margin
        if lo_known and hi_known:
            return lo.lo > margin, hi.hi <= margin
        bits *= 2
    raise ValueError(f"a Newcombe bound equals the margin {margin} to {_MAX_BITS} bits: {t}")
