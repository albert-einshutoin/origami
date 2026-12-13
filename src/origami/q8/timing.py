"""Seeded block schedule, per-item client wall timing, load average, time and session checks
(Q8 pre-registration, "Timing").
"""

from __future__ import annotations

import math
import os
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from origami.q8 import METHODS, SEED, Q8Stop

ARMS = ("E00", "E01")
N_BLOCKS, BLOCK_SIZE = 10, 20

T = TypeVar("T")


@dataclass(frozen=True)
class Schedule:
    session: int
    arm_order: tuple[str, ...]
    blocks: tuple[tuple[str, ...], ...]  # item IDs, 10 blocks of 20
    method_orders: tuple[tuple[str, ...], ...]  # one per block


def schedule(session: int, item_ids: list[str]) -> Schedule:
    """Session s uses ``random.Random(20261213 + s)``: the arm order, then the item shuffle into 10 blocks of 20,
    then the method order for each block, drawn in that sequence. The blocks and method orders are the session's
    and apply to both arms.
    """
    if session not in (1, 2):
        raise ValueError("session is 1 or 2")
    if len(item_ids) != N_BLOCKS * BLOCK_SIZE or len(set(item_ids)) != len(item_ids):
        raise ValueError(f"need {N_BLOCKS * BLOCK_SIZE} distinct items")
    rng = random.Random(SEED + session)
    arms = list(ARMS)
    rng.shuffle(arms)
    items = list(item_ids)
    rng.shuffle(items)
    blocks = tuple(tuple(items[i : i + BLOCK_SIZE]) for i in range(0, len(items), BLOCK_SIZE))
    orders = []
    for _ in blocks:
        methods = list(METHODS)
        rng.shuffle(methods)
        orders.append(tuple(methods))
    return Schedule(session, tuple(arms), blocks, tuple(orders))


def timed(fn: Callable[[], T], clock: Callable[[], float] = time.perf_counter) -> tuple[T, float]:
    """One span: starts just before the item's first call, ends just after its scoring returns."""
    start = clock()
    out = fn()
    return out, check_time(clock() - start)


def check_time(t: object) -> float:
    """A time that is missing, not finite or <= 0 stops the run."""
    if not isinstance(t, (int, float)) or isinstance(t, bool) or not math.isfinite(t) or t <= 0:
        raise Q8Stop(f"invalid time {t!r}")
    return float(t)


def check_complete_times(times: dict[tuple[int, str, str, str], float], item_ids: list[str]) -> None:
    """Every (session, arm, method, item) has a valid time: 200 x 2 x 2 x 2. No imputation."""
    for s in (1, 2):
        for arm in ARMS:
            for method in METHODS:
                for item in item_ids:
                    if (s, arm, method, item) not in times:
                        raise Q8Stop(f"missing time: session {s}, {arm}, {method}, {item}")
                    check_time(times[(s, arm, method, item)])


def load_average() -> tuple[float, float, float]:
    return os.getloadavg()


def session_mismatches(s1: dict[tuple[str, str, str], dict], s2: dict[tuple[str, str, str], dict]) -> list[dict]:
    """Differences between the sessions' outputs (byte-equal text) and picks, keyed by (arm, method, item)."""
    diffs = []
    for key in sorted(set(s1) | set(s2)):
        a, b = s1.get(key), s2.get(key)
        if a is None or b is None or comparable(a) != comparable(b):
            arm, method, item = key
            diffs.append({"arm": arm, "method": method, "id": item})
    return diffs


def comparable(rec: dict) -> tuple:
    """What must match across sessions: the generation output, or the pick and its argument output."""
    if rec["method"] == "generation":
        return ("generation", rec["output"].encode("utf-8"))
    arg = rec.get("argument")
    return ("pick", rec["choice"], None if arg is None else arg["output"].encode("utf-8"))


def check_sessions(s1: dict, s2: dict) -> None:
    """Owner decision 4: any session mismatch stops the run, reported by item, method, arm and count."""
    diffs = session_mismatches(s1, s2)
    if diffs:
        raise Q8Stop(f"session mismatch: {len(diffs)} differences: {diffs}")
