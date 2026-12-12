"""Config, RAM budgets, fit and the per-tier pick rule (pure functions, no model runs)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from origami.paths import EXPERIMENTS_DIR

CONFIG = EXPERIMENTS_DIR / "e01_tiers.toml"
GIB = 1024**3
PRIMARY = {"conversation": "pass_rate", "extraction": "exact_rate", "tool_calling": "exact_rate"}


@dataclass(frozen=True)
class Candidate:
    key: str
    repo: str
    revision: str
    family: str
    predicted_fit: str
    original_gguf: str | None = None
    q4_gguf: str | None = None


def load_config(path: Path = CONFIG, quick: bool = False) -> dict:
    """Settings (with [quick] overrides when ``quick``), tiers, E19 arms and candidates in file order."""
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    settings = {**raw["settings"], **({k: v for k, v in raw["quick"].items() if k != "models"} if quick else {})}
    candidates = [Candidate(**m) for m in raw["models"].values()]
    if quick:
        keep = set(raw["quick"]["models"])
        candidates = [c for c in candidates if c.key in keep]
    return {"settings": settings, "tiers": dict(raw["tiers"]), "e19": dict(raw["e19"]), "candidates": candidates,
            "predicted_picks": dict(raw["predicted_picks"]), "predicted_ppl_within": list(raw["predicted_ppl_within"]["models"]),
            "e19_original": dict(raw["e19_original"])}


def budget_bytes(tier_gib: float, headroom_fraction: float) -> int:
    """Model-process memory budget: ``headroom_fraction`` of the tier's RAM; the rest is left to the OS."""
    if not 0 < headroom_fraction <= 1 or tier_gib <= 0:
        raise ValueError(f"bad budget inputs: {tier_gib=}, {headroom_fraction=}")
    return int(tier_gib * GIB * headroom_fraction)


def fits(max_rss_bytes: int, tier_gib: float, headroom_fraction: float) -> bool:
    return max_rss_bytes <= budget_bytes(tier_gib, headroom_fraction)


def smallest_fit(max_rss_bytes: int, tiers: dict[str, float], headroom_fraction: float) -> str | None:
    """Smallest tier (by RAM) whose budget holds the measured peak, or None if none does."""
    for name, gib in sorted(tiers.items(), key=lambda kv: kv[1]):
        if fits(max_rss_bytes, gib, headroom_fraction):
            return name
    return None


def own_eval_mean(summary: dict) -> float:
    """Mean of the three primary own-eval rates (conversation pass, extraction exact, tool exact)."""
    return sum(summary[cat][metric] for cat, metric in PRIMARY.items()) / len(PRIMARY)


def pick(tier_gib: float, headroom_fraction: float, rows: dict[str, dict]) -> str | None:
    """Tier pick among measured models that fit: highest own-eval mean, ties broken by the public average.

    ``rows`` maps model key -> {"max_rss_bytes", "own_mean", "public_avg"}. None if nothing fits.
    """
    fitting = [(k, r) for k, r in rows.items() if fits(r["max_rss_bytes"], tier_gib, headroom_fraction)]
    if not fitting:
        return None
    return max(fitting, key=lambda kr: (kr[1]["own_mean"], kr[1]["public_avg"]))[0]


def ttft_seconds(prompt_tokens: int, pp_tokens_per_s: float, tg_tokens_per_s: float) -> float:
    """Time to first token for a ``prompt_tokens`` prompt: prefill plus one decode step."""
    if pp_tokens_per_s <= 0 or tg_tokens_per_s <= 0:
        raise ValueError("throughputs must be positive")
    return prompt_tokens / pp_tokens_per_s + 1 / tg_tokens_per_s
