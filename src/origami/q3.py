"""Q3 / R01 corpus A and the byte-level PPL windows, as pre-registered.

``docs/experiment-log.md``, "Q3 pre-registration (owner decisions 2026-12-11)" and "Gate 2 PPL unit for R01".
Only the pure steps live here (keys, title lines, eval-text matching, the EN walk, byte windows, NLL per byte);
``scripts/q3_corpus.py`` and ``scripts/q3_eval.py`` do the I/O. Nothing here prints or stores corpus or eval text.
"""

from __future__ import annotations

import math
import random
import re
import unicodedata
from bisect import bisect_right
from collections.abc import Callable, Iterable, Sequence

SEED = 20261211
WIKITEXT_TITLE = re.compile(r"^ = (?!=)(.+?) = $")
STRIP_ARGS = {"normalize": True, "collapse": True, "keep_template_params": False}
_SPACE_OR_AT = re.compile(r"[\s@]")
SEP = b"\n"  # never inside a key: keys hold no whitespace


def title_key(text: str) -> str:
    """NFKC, then delete every whitespace character and every ``@``, then casefold."""
    return _SPACE_OR_AT.sub("", unicodedata.normalize("NFKC", text)).casefold()


def wikitext_titles(lines: Iterable[str]) -> list[str]:
    """Article heading lines (one ``=`` on each side) of a WikiText split, as written."""
    out = []
    for line in lines:
        m = WIKITEXT_TITLE.match(line)
        if m:
            out.append(m.group(1))
    return out


def haystack(keys: Sequence[str]) -> tuple[bytes, list[int]]:
    """All article keys joined by ``SEP`` as UTF-8, and each key's start offset."""
    parts = [k.encode("utf-8") for k in keys]
    if any(SEP in p for p in parts):
        raise ValueError("a key holds the separator")
    starts, pos = [], 0
    for p in parts:
        starts.append(pos)
        pos += len(p) + len(SEP)
    return SEP.join(parts), starts


def articles_containing(hay: bytes, starts: Sequence[int], pattern: str) -> set[int]:
    """Indices of the articles whose key contains ``pattern`` (a key) as a substring.

    UTF-8 is self-synchronising, so a byte match of a whole UTF-8 pattern is a character match.
    """
    needle = pattern.encode("utf-8")
    if not needle:
        raise ValueError("empty eval key would match every article")
    found: set[int] = set()
    at = hay.find(needle)
    while at >= 0:
        i = bisect_right(starts, at) - 1
        found.add(i)
        nxt = starts[i + 1] if i + 1 < len(starts) else len(hay)
        at = hay.find(needle, nxt)
    return found


def en_order(n_pages: int, seed: int = SEED) -> list[int]:
    order = list(range(n_pages))
    random.Random(seed).shuffle(order)
    return order


def en_walk(order: Sequence[int], skip: Callable[[int], str | None], n_tokens: Callable[[int], int],
            ja_tokens: int) -> dict:
    """Walk the EN order: skipped pages add nothing; stop after the page that brings EN to >= JA."""
    used, total, skipped = [], 0, {}
    for page in order:
        if total >= ja_tokens:
            break
        why = skip(page)
        if why is not None:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        used.append(page)
        total += n_tokens(page)
    return {"used": used, "tokens": total, "skipped": skipped, "visited": len(used) + sum(skipped.values()),
            "shortfall": max(0, ja_tokens - total)}


# Byte-level PPL (R01 only).

def char_start(data: bytes, pos: int) -> int:
    """``pos`` moved forward to the next UTF-8 character start (unchanged if already one)."""
    while pos < len(data) and (data[pos] & 0xC0) == 0x80:
        pos += 1
    return pos


def window_byte_ranges(pieces: Sequence[bytes], text: bytes, windows) -> list[tuple[int, int]]:
    """Byte range of each token window over ``text``; boundaries moved to character starts."""
    if b"".join(pieces) != text:
        raise ValueError("the original tokenizer's pieces do not join back to the text")
    offsets = [0]
    for p in pieces:
        offsets.append(offsets[-1] + len(p))
    return [(char_start(text, offsets[w.begin]), char_start(text, offsets[w.end])) for w in windows]


def scored_bytes(pieces: Sequence[bytes], window: bytes, score_from: int) -> int:
    """Bytes of the tokens scored (index >= ``score_from``) in the sequence fed to the model.

    ``pieces`` are the raw bytes of every fed token, BOS included (its piece is empty, so BOS has 0 bytes).
    Raises if they do not join back to exactly the window, or if no byte is scored.
    """
    if b"".join(pieces) != window:
        raise ValueError("token bytes do not join back to the window")
    n = sum(len(p) for p in pieces[score_from:])
    if n <= 0:
        raise ValueError("window has 0 scored bytes")
    return n


def nll_per_byte(nll: Sequence[float], n_bytes: Sequence[int]) -> float:
    return sum(nll) / sum(n_bytes)


def verdict(lo: float, hi: float, bound: float = math.log(1.05)) -> str:
    if hi <= bound:
        return "PASS"
    if lo > bound:
        return "FAIL"
    return "INCONCLUSIVE"
