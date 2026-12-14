"""R13 statistic and verdict.

Per scoring window i, m_i = summed token NLL / scored tokens (the window's log-PPL). For the candidate "l0" and a
comparison arm a, d_i = m_i(l0) - m_i(a); mean d, SE = sample sd (ddof 1) / sqrt(n). "Beats a by more than
2 SE on PPL" is mean d < -2 SE (log is monotone, so lower mean log-PPL is lower PPL).
PASS: beats both "ls" and "lora". FAIL: a valid run that does not. INCONCLUSIVE: the run is not valid (a check in
``checks`` failed), and then no comparison is read.

``paired`` works on any number of windows (the CPU tests use a few). ``verdict`` checks the rows and training
records against a ``Grid``, by default the registered one: the exact 146 test windows (begin, end, score_from and
scored tokens of each) and the registered steps and tokens of both trained arms. It reads each arm from its own
rows and facts only: every row and the facts name the arm whose slot they are in, the facts hold the sha256 of those
rows, and no two arms share rows. Anything else is INCONCLUSIVE.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

from origami.r13 import config, data

TRAINED_ARMS = ("lora", "l0")


@dataclass(frozen=True)
class Grid:
    """What a valid run was scored and trained on: windows as (begin, end, score_from, n), and the budget."""

    windows: tuple[tuple[int, int, int, int], ...]
    steps: int
    tokens: int


def window_grid(n_tokens: int) -> tuple[tuple[int, int, int, int], ...]:
    return tuple((w.begin, w.end, w.score_from, w.end - w.score_from) for w in data.scoring_windows(n_tokens))


def registered_grid() -> Grid:
    windows = window_grid(config.TEST_TOKENS)
    if len(windows) != config.N_WINDOWS:
        raise AssertionError(f"{len(windows)} windows from TEST_TOKENS, registered {config.N_WINDOWS}")
    return Grid(windows, config.STEPS, config.TOKENS)


def window_keys(rows: list[dict]) -> tuple[tuple[int, int, int, int], ...]:
    return tuple((r.get("begin"), r.get("end"), r.get("score_from"), r.get("n")) for r in rows)


def rows_text(rows: list[dict]) -> str:
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)


def rows_sha256(rows: list[dict]) -> str:
    return hashlib.sha256(rows_text(rows).encode()).hexdigest()


def arms_bound(rows: dict[str, list[dict]], facts: dict) -> bool:
    """Each required arm's rows and facts are that arm's own, and no arm's rows stand in for another's."""
    if set(rows) != set(config.ARMS):
        return False
    shas = [rows_sha256(rows[a]) for a in config.ARMS]
    return (len(set(shas)) == len(shas)
            and all(all(r.get("arm") == a for r in rows[a]) and facts.get(a, {}).get("arm") == a
                    and facts.get(a, {}).get("rows_sha256") == sha for a, sha in zip(config.ARMS, shas)))


def mean_nll(rows: list[dict]) -> list[float]:
    return [r["nll"] / r["n"] for r in rows]


def paired(cand: list[dict], other: list[dict], k: float = config.SE_MULTIPLIER) -> dict:
    keys_c = [(r["begin"], r["end"], r["n"]) for r in cand]
    keys_o = [(r["begin"], r["end"], r["n"]) for r in other]
    if keys_c != keys_o:
        raise ValueError("arms were scored on different windows")
    if len(cand) < 2:
        raise ValueError("need at least two windows for an SE")
    d = [c - o for c, o in zip(mean_nll(cand), mean_nll(other))]
    n = len(d)
    mean = sum(d) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1))
    se = sd / math.sqrt(n)
    return {"n": n, "mean_diff": mean, "sd": sd, "se": se, "bound": mean + k * se, "k": k,
            "beats": mean < -k * se}


def pooled_ppl(rows: list[dict]) -> float:
    return math.exp(sum(r["nll"] for r in rows) / sum(r["n"] for r in rows))


def checks(rows: dict[str, list[dict]], facts: dict, layers: tuple[int, ...], k: int,
           grid: Grid) -> dict[str, bool]:
    """Validity checks; any False makes the result INCONCLUSIVE."""
    want = set(config.ARMS)
    out = {"all_arms_scored": set(rows) == want}
    if out["all_arms_scored"]:
        ref = window_keys(rows["base"])  # .get: a row missing a field fails the check instead of raising
        out["same_windows"] = all(window_keys(rows[a]) == ref for a in want)
        out["finite"] = all(isinstance(r.get("nll"), (int, float)) and math.isfinite(r["nll"])
                            for a in want for r in rows[a])
    out["arms_bound"] = arms_bound(rows, facts)
    out["registered_windows"] = out["all_arms_scored"] and all(window_keys(rows[a]) == grid.windows for a in want)
    out["registered_budget"] = all(facts.get(a, {}).get("steps") == grid.steps
                                   and facts.get(a, {}).get("tokens") == grid.tokens for a in TRAINED_ARMS)
    out["equal_kept"] = all(facts.get(a, {}).get("kept") == {str(i): k for i in layers}
                            for a in ("ls", "lora", "l0"))
    out["equal_budget"] = (facts.get("lora", {}).get("tokens") == facts.get("l0", {}).get("tokens")
                           and facts.get("lora", {}).get("tokens") is not None)
    out["inputs_match_pins"] = bool(facts.get("inputs_match_pins"))
    out["single_environment"] = bool(facts.get("single_environment"))
    return out


def verdict(rows: dict[str, list[dict]], facts: dict, layers: tuple[int, ...] = config.LAYERS,
            k: int = config.K, grid: Grid | None = None) -> dict:
    ok = checks(rows, facts, layers, k, registered_grid() if grid is None else grid)
    if not all(ok.values()):
        return {"verdict": "INCONCLUSIVE", "checks": ok, "comparisons": None}
    comps = {a: paired(rows["l0"], rows[a]) for a in config.VERDICT_ARMS}
    return {"verdict": "PASS" if all(c["beats"] for c in comps.values()) else "FAIL", "checks": ok,
            "comparisons": comps, "ppl": {a: pooled_ppl(rows[a]) for a in config.ARMS}}
