"""Q5 (LS-1) arm C: index from the committed Gram, LS map refit on the fit-part Gram, ridge by owner pick F, verdict.

Registered in ``docs/experiment-log.md`` ("Q5. LS-1" and "Q5 pre-registration addendum"). Pure functions only;
``scripts/q5_run.py`` does the I/O.
"""

from __future__ import annotations

import math

import torch

from origami.ffn import reduce

LAYERS = (12, 13, 14, 15)
N_FF = 3072
KEEP = 0.5
K = round(KEEP * N_FF)  # 1536, as variants.Variant.kept
RIDGE_GRID = (1e-6, 1e-4, 1e-2, 1e-1)  # owner pick F: the values D21 compared
SELECTION = "activation"

# Registered thresholds (log, "Q5. LS-1"); compared with the point values as written, no rounding.
PPL_PASS = 20.762  # PPL(C) <= arm A's PPL
OWN_PASS = 45  # own(C) >= 45/78
RATIO_PASS = 1.2  # held-out / in-sample error <= 1.2 in every layer
PPL_FAIL = 20.97  # PPL(C) > 20.97
OWN_FAIL = 42  # own(C) < 42/78


def pick_ridge(held_out: dict[float, list[float]]) -> float:
    """The ridge with the lowest mean held-out error over the layers; an exact tie goes to the larger ridge."""
    if not held_out:
        raise ValueError("no ridge candidates")
    means = {r: sum(v) / len(v) for r, v in held_out.items()}
    best = min(means.values())
    return max(r for r, m in means.items() if m == best)


def fit(weights: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]], g_select: dict[int, torch.Tensor],
        g_fit: dict[int, torch.Tensor], g_hold: dict[int, torch.Tensor], k: int = K,
        grid: tuple[float, ...] = RIDGE_GRID) -> dict:
    """Index S per layer from ``g_select`` (activation selection); for every ridge, M = ls_map on ``g_fit``;
    in-sample error on ``g_fit`` and held-out error on ``g_hold``. Returns the table, the chosen ridge and its maps."""
    layers = sorted(weights)
    index = {}
    for i in layers:
        gate, up, down = weights[i]
        index[i], _ = reduce.select(SELECTION, gate, up, down, g_select[i], k)
    table, maps = [], {}
    for ridge in grid:
        for i in layers:
            down = weights[i][2]
            m = reduce.ls_map(down, g_fit[i], index[i], ridge)
            ins = reduce.output_error(down, g_fit[i], index[i], m)
            held = reduce.output_error(down, g_hold[i], index[i], m)
            table.append({"ridge": ridge, "layer": i, "in_sample": ins, "held_out": held, "ratio": held / ins})
            maps[(ridge, i)] = m
    chosen = pick_ridge({r: [row["held_out"] for row in table if row["ridge"] == r] for r in grid})
    return {"index": index, "table": table, "ridge": chosen,
            "maps": {i: maps[(chosen, i)] for i in layers},
            "at_ridge": [row for row in table if row["ridge"] == chosen]}


def check_ratios(ratios: dict[int, float]) -> None:
    """The ratio rule needs exactly the registered layers, each a finite number; anything else is a malformed record."""
    if not isinstance(ratios, dict) or sorted(ratios) != list(LAYERS):
        raise ValueError(f"error ratios must be given for exactly layers {list(LAYERS)}, got {ratios!r}")
    if not all(isinstance(r, (int, float)) and math.isfinite(r) for r in ratios.values()):
        raise ValueError(f"error ratios must be finite, got {ratios!r}")


def verdict(ppl: float, own: int, ratios: dict[int, float]) -> str:
    """PASS: PPL <= 20.762, own >= 45 and every ratio <= 1.2. FAIL: PPL > 20.97 or own < 42. Else INCONCLUSIVE.

    ``ratios`` maps each of the four registered layers to its held-out / in-sample error at the chosen ridge; a
    missing, extra or non-finite layer raises before any verdict, so it can never read as PASS."""
    check_ratios(ratios)
    if not math.isfinite(ppl):
        raise ValueError(f"PPL must be finite, got {ppl!r}")
    if ppl > PPL_FAIL or own < OWN_FAIL:
        return "FAIL"
    if ppl <= PPL_PASS and own >= OWN_PASS and all(r <= RATIO_PASS for r in ratios.values()):
        return "PASS"
    return "INCONCLUSIVE"
