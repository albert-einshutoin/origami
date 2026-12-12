"""LS-1 text mix: units, the disjointness filter and the hold-out-first sampler (no model, no network).

The recipe is registered in ``docs/experiment-log.md`` ("LS-1 text mix recipe"). This module holds the pure parts so
that ``tests/test_ls1_filter.py`` can check them; ``scripts/ls1_mix.py`` reads the sources, tokenizes and writes.
"""

from __future__ import annotations

import random
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass

SEED = 20261212
NEAR_DUP_JACCARD = 0.5  # the same threshold as tests/test_eval_v2.py
SPAN = 20  # shared normalized span length that drops a unit
SKIP_KEYS = frozenset({"id"})
# The item's own texts per category (all three checks); every other string gets the shared-span check only.
OWN_TEXT_KEYS = {"conversation": ("user",), "extraction": ("text",), "tool_calling": ("user",)}
CALIBRATION_TEXT_KEYS = ("reference", "reference_text")  # only when the value is a string

_STRIP = re.compile(r"[\s\W_]+")


def norm(text: str) -> str:
    """NFKC, casefold, then strip whitespace / punctuation / ``_`` (as in tests/test_eval_v2.py)."""
    return _STRIP.sub("", unicodedata.normalize("NFKC", text).casefold())


def bigrams(text: str) -> set[str]:
    return {text[i : i + 2] for i in range(len(text) - 1)} or {text}


def string_leaves(value: object) -> Iterator[str]:
    """Every string value at any depth (dict values, list items); dict keys are not texts."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from string_leaves(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from string_leaves(v)


def item_strings(item: dict, category: str, split: str) -> tuple[list[str], list[str]]:
    """Split an eval item's strings into (own texts, other strings), skipping ``id``."""
    own_keys = set(OWN_TEXT_KEYS[category])
    if split == "calibration":
        own_keys |= {k for k in CALIBRATION_TEXT_KEYS if isinstance(item.get(k), str)}
    own: list[str] = []
    other: list[str] = []
    for key, value in item.items():
        if key in SKIP_KEYS:
            continue
        (own if key in own_keys else other).extend(string_leaves(value))
    return own, other


@dataclass(frozen=True)
class EvalIndex:
    """Normalized eval strings, indexed for the three checks. ``sets`` names each own text's eval set."""

    own: tuple[str, ...]
    own_sets: tuple[str, ...]
    own_grams: tuple[frozenset[str], ...]
    postings: dict[str, tuple[int, ...]]
    spans: dict[str, frozenset[str]]
    max_grams: int

    @classmethod
    def build(cls, items_by_set: dict[str, Iterable[tuple[str, dict]]]) -> EvalIndex:
        """``items_by_set``: eval set name -> (category, item) pairs."""
        own: list[str] = []
        own_sets: list[str] = []
        spans: dict[str, set[str]] = {}
        for set_name, pairs in items_by_set.items():
            for category, item in pairs:
                texts, others = item_strings(item, category, set_name)
                for text in texts:
                    n = norm(text)
                    if n:
                        own.append(n)
                        own_sets.append(set_name)
                for text in [*texts, *others]:
                    n = norm(text)
                    for i in range(len(n) - SPAN + 1):
                        spans.setdefault(n[i : i + SPAN], set()).add(set_name)
        grams = tuple(frozenset(bigrams(n)) for n in own)
        postings: dict[str, list[int]] = {}
        for idx, g in enumerate(grams):
            for b in g:
                postings.setdefault(b, []).append(idx)
        return cls(tuple(own), tuple(own_sets), grams, {k: tuple(v) for k, v in postings.items()},
                   {k: frozenset(v) for k, v in spans.items()}, max((len(g) for g in grams), default=0))

    def _near(self, candidate: str) -> set[str]:
        grams = bigrams(candidate)
        if len(grams) > 2 * self.max_grams:  # Jaccard <= |P| / |B| < 0.5 for every eval text
            return set()
        shared = Counter(i for b in grams for i in self.postings.get(b, ()))
        return {self.own_sets[i] for i, n in shared.items()
                if n / (len(grams) + len(self.own_grams[i]) - n) >= NEAR_DUP_JACCARD}

    def matches(self, unit_text: str) -> set[str]:
        """Eval sets a unit collides with (empty: the unit is kept)."""
        u = norm(unit_text)
        if not u:
            return set()
        hit: set[str] = set()
        for text, set_name in zip(self.own, self.own_sets):
            if set_name not in hit and (text in u or u in text):
                hit.add(set_name)
        for i in range(len(u) - SPAN + 1):
            hit |= self.spans.get(u[i : i + SPAN], frozenset())
        for candidate in {u, *(norm(line) for line in unit_text.split("\n"))}:
            if candidate:
                hit |= self._near(candidate)
        return hit


# ---- units ----

_WT_TITLE = re.compile(r"^ = (?!=).*(?<!=) = \n?$")


def wikitext_articles(rows: Sequence[str]) -> list[str]:
    """WikiText-2 rows -> articles, each from a level-1 heading up to the next (text before the first is dropped)."""
    articles: list[list[str]] = []
    for row in rows:
        if _WT_TITLE.match(row):
            articles.append([])
        if articles:
            articles[-1].append(row)
    return ["".join(a).strip("\n") for a in articles]


_DROP_LINK_PREFIX = {"file", "image", "media", "category", "ファイル", "画像", "メディア", "カテゴリ"}
_KEEP_LINK_PREFIX = {"w", "wikipedia", "wikt", "wiktionary", "n", "s", "b", "q", "v", "voy", "commons", "c"}
_INTERWIKI = re.compile(r"^[a-z]{2,3}(?:-[a-z0-9]+)*$")
_DROP_TAG_BLOCKS = re.compile(r"(?is)<(ref|gallery|math|source|syntaxhighlight|score|timeline|imagemap)\b[^>]*?"
                              r"(?:/>|>.*?</\1\s*>)")
_INNER_LINK = re.compile(r"\[\[([^\[\]]*)\]\]")


def _link(match: re.Match) -> str:
    body = match.group(1)
    target, _, label = body.partition("|")
    prefix = target.lstrip(":").split(":", 1)[0].strip().casefold() if ":" in target else ""
    if prefix in _DROP_LINK_PREFIX:
        return ""
    if prefix and not label and prefix not in _KEEP_LINK_PREFIX and _INTERWIKI.match(prefix):
        return ""
    return label if label else target.lstrip(":")


def _remove_nested(text: str, pattern: re.Pattern) -> str:
    while True:
        new = pattern.sub("", text)
        if new == text:
            return text
        text = new


def strip_wikitext(text: str) -> str:
    """Wikinews wikitext -> plain text by the recipe's fixed rules."""
    text = re.sub(r"(?s)<!--.*?-->", "", text)
    text = _DROP_TAG_BLOCKS.sub("", text)
    text = _remove_nested(text, re.compile(r"\{\{[^{}]*\}\}"))
    text = _remove_nested(text, re.compile(r"(?s)\{\|(?:(?!\{\|).)*?\|\}"))
    while True:
        new = _INNER_LINK.sub(_link, text)
        if new == text:
            break
        text = new
    text = re.sub(r"\[(?:https?:)?//[^\s\]]+\s+([^\]]*)\]", r"\1", text)
    text = re.sub(r"\[(?:https?:)?//[^\s\]]+\]", "", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"'{2,}", "", text)
    text = re.sub(r"__[A-Z]+__", "", text)
    lines = []
    for line in text.split("\n"):
        line = re.sub(r"^=+\s*(.*?)\s*=+\s*$", r"\1", line.strip()).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def oasst_text(row: dict) -> str:
    return "\n".join(turn["content"] for turn in row["conversations"])


# ---- sampling ----

@dataclass(frozen=True)
class Draw:
    holdout: tuple[int, ...]
    fit: tuple[int, ...]
    holdout_tokens: int
    fit_tokens: int


class QuotaNotMet(RuntimeError):
    pass


def draw(n_units: int, kept: Callable[[int], bool], tokens: Callable[[int], int], holdout_quota: int,
         fit_quota: int, seed: int = SEED) -> Draw:
    """Shuffle all unit indices with a fresh ``random.Random(seed)``, skip dropped units, fill the hold-out first,
    then the fit part; whole units only (the unit that crosses a quota is kept)."""
    order = list(range(n_units))
    random.Random(seed).shuffle(order)
    parts: tuple[list[int], list[int]] = ([], [])
    counts = [0, 0]
    quotas = (holdout_quota, fit_quota)
    part = 0
    for idx in order:
        if part == 2:
            break
        if not kept(idx):
            continue
        parts[part].append(idx)
        counts[part] += tokens(idx)
        if counts[part] >= quotas[part]:
            part += 1
    if part < 2:
        raise QuotaNotMet(f"ran out of units: hold-out {counts[0]}/{holdout_quota}, fit {counts[1]}/{fit_quota}")
    return Draw(tuple(parts[0]), tuple(parts[1]), counts[0], counts[1])
