"""WikiText-2 token-level perplexity with a fixed context length and stride.

Convention (GPTQ-style, the one most compression papers report):
test split of ``wikitext-2-raw-v1``, documents joined with ``"\\n\\n"``, tokenized once
without special tokens. Windows of ``context`` tokens start every ``stride`` tokens;
only full windows are used (the partial tail is dropped). The first window scores every
token it can predict (``context - 1``); later windows score only the tokens not already
scored by an earlier window, so each token is scored at most once and always with at
least ``context - stride`` tokens of left context. With ``stride == context`` this is the
non-overlapping GPTQ evaluation. PPL = exp(total NLL / scored tokens).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from origami.public import datafiles
from origami.public.pins import revision

DATASET = "Salesforce/wikitext"
CONFIG = "wikitext-2-raw-v1"
SPLIT = "test"
JOINER = "\n\n"


@dataclass(frozen=True)
class Window:
    begin: int  # first token fed to the model
    end: int  # one past the last token fed to the model
    score_from: int  # first token whose prediction is scored (absolute index)


def windows(n_tokens: int, context: int, stride: int) -> list[Window]:
    """Full windows over ``n_tokens`` tokens; see the module docstring."""
    if context < 2 or not 0 < stride <= context:
        raise ValueError(f"need context >= 2 and 0 < stride <= context, got {context=}, {stride=}")
    out: list[Window] = []
    scored_to = 0
    for begin in range(0, n_tokens - context + 1, stride):
        end = begin + context
        out.append(Window(begin, end, max(begin + 1, scored_to)))
        scored_to = end
    return out


def perplexity(total_nll: float, n_scored: int) -> float:
    if n_scored <= 0:
        raise ValueError("no scored tokens")
    return math.exp(total_nll / n_scored)


def load_text() -> str:
    """The pinned test split, read only from files whose sha256 matches the pin."""
    ds = datafiles.load_splits(DATASET, CONFIG)[SPLIT]
    return JOINER.join(ds["text"])


@torch.inference_mode()
def window_nll(model, ids: torch.Tensor, w: Window) -> tuple[float, int]:
    """Summed NLL (fp32 log-softmax) of tokens [score_from, end) given the window."""
    x = ids[w.begin : w.end].unsqueeze(0).to(model.device)
    logits = model(x).logits[0, :-1].float()  # position i predicts token begin+i+1
    targets = x[0, 1:]
    first = w.score_from - w.begin - 1
    nll = torch.nn.functional.cross_entropy(logits[first:], targets[first:], reduction="sum")
    return float(nll), int(targets.numel() - first)


def evaluate(model, tokenizer, context: int, stride: int, max_windows: int = 0, per_window: bool = False) -> dict:
    """PPL over the windows; ``per_window`` also returns each window's summed NLL (paired intervals)."""
    ids = tokenizer(load_text(), return_tensors="pt", add_special_tokens=False).input_ids[0]
    ws = windows(len(ids), context, stride)
    if max_windows:
        ws = ws[:max_windows]
    total, scored, rows = 0.0, 0, []
    for w in ws:
        nll, n = window_nll(model, ids, w)
        total += nll
        scored += n
        rows.append({"begin": w.begin, "end": w.end, "nll": nll, "n": n})
    out = {
        "dataset": DATASET, "config": CONFIG, "split": SPLIT, "revision": revision(DATASET),
        "files": datafiles.manifest(DATASET, CONFIG)["files"], "joiner": JOINER, "context": context, "stride": stride, "n_tokens": len(ids),
        "n_windows": len(ws), "n_scored": scored, "total_nll": total, "ppl": perplexity(total, scored),
    }
    if per_window:
        out["windows"] = rows
    return out
