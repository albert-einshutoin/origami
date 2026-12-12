"""R01 kill test (Q3) tooling: vocabulary arithmetic, the registered cut / fill, and the GGUF rewrite.

Registered rule (``docs/research-backlog.md`` R01, ``docs/experiment-log.md`` Q3 and "Q3 pre-registration
(owner decisions 2026-12-11)"): trim the vocabulary to the arms of 32,000 and 47,161 tokens chosen from corpus A
counts, remap the embedding and the tied head, no training. Pass: >= 18 % of params removed, Gate 2 met, token
count on own-eval prompts up <= 5 %.

``cut_fill`` is the registered selection (point 2): the always-kept 282 tokens (point 3), then seen tokens by
count (ties by old id) each with its missing merge ancestors when the whole unit fits, then unseen normal tokens
in old-id order under the same unit rule; a list short of N is reported, never built.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ARMS = (32_000, 47_161)
TARGET_REMOVED = 0.18
PROMPT_TOKENS_UP_MAX = 0.05
VOCAB_TENSORS = ("token_embd.weight", "output.weight")
CONTROL_TYPES = (3,)  # llama.cpp LLAMA_TOKEN_TYPE_CONTROL
SPECIAL_ID_KEYS = ("tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
                   "tokenizer.ggml.padding_token_id", "tokenizer.ggml.unknown_token_id")
TOKEN_ARRAY_KEYS = ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.scores")


@dataclass(frozen=True)
class VocabShape:
    n_vocab: int
    hidden: int
    total_params: int
    vocab_tensors: tuple[str, ...]  # the matrices with one row per token present in the file


@dataclass(frozen=True)
class Removal:
    n_keep: int
    removed_params: int
    removed_frac: float
    meets_target: bool


def params_removed(shape: VocabShape, n_keep: int) -> Removal:
    if not 0 < n_keep <= shape.n_vocab:
        raise ValueError(f"n_keep {n_keep} outside 1..{shape.n_vocab}")
    removed = (shape.n_vocab - n_keep) * shape.hidden * len(shape.vocab_tensors)
    frac = removed / shape.total_params
    return Removal(n_keep, removed, frac, frac >= TARGET_REMOVED)


def largest_vocab_reaching(shape: VocabShape, target: float = TARGET_REMOVED) -> int:
    """Largest n_keep whose removal is >= target (exact integer arithmetic)."""
    per_token = shape.hidden * len(shape.vocab_tensors)
    # removed >= target * total  <=>  (n_vocab - n_keep) * per_token >= target * total
    num, den = _ratio(target)
    need = -(-num * shape.total_params // (den * per_token))  # ceil
    return shape.n_vocab - need


def _ratio(x: float) -> tuple[int, int]:
    from fractions import Fraction

    f = Fraction(str(x))
    return f.numerator, f.denominator


def prompt_tokens_change(base_counts: list[int], reduced_counts: list[int]) -> float:
    """Relative change in the total token count of the same prompts (reduced / base - 1)."""
    if len(base_counts) != len(reduced_counts) or not base_counts:
        raise ValueError("need the same, non-empty prompt list for both tokenizers")
    return sum(reduced_counts) / sum(base_counts) - 1


def seen_token_ids(token_ids) -> list[int]:
    """The registered set: every token id that occurs in the tokenized corpus."""
    return sorted({int(t) for t in token_ids})


NORMAL_TYPE = 1
USER_DEFINED_TYPE = 4
PAD_TYPE = 5
TEMPLATE_TOKENS = ("<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>")
N_ALWAYS = 282


def always_kept(tokens: list[str], token_types: list[int]) -> list[int]:
    """The 256 byte tokens, every control token and the 6 user-defined template tokens (point 3)."""
    idx = {t: i for i, t in enumerate(tokens)}
    alphabet = byte_level_alphabet()
    if not all(a in idx and token_types[idx[a]] == NORMAL_TYPE for a in alphabet):
        raise ValueError("a byte token is missing or not a normal token")
    control = [i for i, t in enumerate(token_types) if t in CONTROL_TYPES]
    user = [i for i, t in enumerate(token_types) if t == USER_DEFINED_TYPE]
    if sorted(tokens[i] for i in user) != sorted(TEMPLATE_TOKENS):
        raise ValueError(f"user-defined tokens are not the 6 template tokens: {[tokens[i] for i in user]}")
    return sorted({idx[a] for a in alphabet} | set(control) | set(user))


def merge_parents(tokens: list[str], merges: list[str]) -> dict[int, tuple[int, int]]:
    """Token id -> the ids of the two parts of the merge that makes it; one merge per result or it raises."""
    idx = {t: i for i, t in enumerate(tokens)}
    out: dict[int, tuple[int, int]] = {}
    for m in merges:
        a, b = m.split(" ", 1)
        child = idx[a + b]
        if child in out:
            raise ValueError(f"token {child} is made by more than one merge")
        out[child] = (idx[a], idx[b])
    return out


def ancestors(token: int, parents: dict[int, tuple[int, int]]) -> set[int]:
    """Both parts of the merge that makes ``token``, recursively down to tokens no merge makes (bytes)."""
    out: set[int] = set()
    stack = list(parents.get(token, ()))
    while stack:
        t = stack.pop()
        if t not in out:
            out.add(t)
            stack.extend(parents.get(t, ()))
    return out


def seen_order(counts) -> list[int]:
    """Seen token ids by corpus count, descending; ties by old id, ascending."""
    return sorted((i for i, c in enumerate(counts) if c > 0), key=lambda i: (-int(counts[i]), i))


def fill_order(counts, token_types: list[int]) -> list[int]:
    """Unseen normal tokens in old-id order."""
    return [i for i, t in enumerate(token_types) if t == NORMAL_TYPE and (i >= len(counts) or counts[i] == 0)]


def cut_fill(n: int, start: set[int], seen: list[int], fill: list[int],
             parents: dict[int, tuple[int, int]]) -> dict:
    """Walk ``seen`` then ``fill`` from ``start``; each candidate enters with its missing ancestors if all fit."""
    kept = set(start)
    if len(kept) > n:
        raise ValueError(f"start set of {len(kept)} exceeds N = {n}")
    added = {"walk": [], "fill": []}
    via_ancestor: dict[str, set[int]] = {"walk": set(), "fill": set()}
    skipped = {"walk": 0, "fill": 0}
    for phase, candidates in (("walk", seen), ("fill", fill)):
        for t in candidates:
            if len(kept) == n:
                break
            if t in kept:
                continue
            unit = {t} | (ancestors(t, parents) - kept)
            if len(kept) + len(unit) <= n:
                kept |= unit
                added[phase].append(t)
                via_ancestor[phase] |= unit - {t}
            else:
                skipped[phase] += 1
    return {"n": n, "kept": sorted(kept), "shortfall": n - len(kept), "added": added,
            "via_ancestor": via_ancestor, "skipped": skipped}


def byte_level_alphabet() -> set[str]:
    """The 256 single-character tokens of GPT-2 byte-level BPE (bytes_to_unicode)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c) for c in cs}


def check_kept(tokens: list[str], token_types: list[int], merges: list[str], kept: list[int]) -> dict:
    """Report, without fixing, what a kept list leaves out. Empty lists mean nothing is missing."""
    keep = set(kept)
    if len(keep) != len(kept) or min(kept) < 0 or max(kept) >= len(tokens):
        raise ValueError("kept ids must be distinct and inside the vocabulary")
    kept_text = {tokens[i] for i in keep}
    alphabet = byte_level_alphabet()
    made_by = {}
    for m in merges:
        a, b = m.split(" ", 1)
        made_by.setdefault(a + b, (a, b))
    unreachable = sorted(
        i for i in keep
        if token_types[i] == 1 and tokens[i] not in alphabet
        and not (tokens[i] in made_by and all(p in kept_text for p in made_by[tokens[i]])))
    return {
        "missing_byte_tokens": sorted(t for t in alphabet if t not in kept_text and t in set(tokens)),
        "missing_control_ids": sorted(i for i, t in enumerate(token_types) if t in CONTROL_TYPES and i not in keep),
        "unreachable_kept_ids": unreachable,
    }


def remap(tokens: list[str], merges: list[str], kept: list[int]) -> tuple[dict[int, int], list[str]]:
    """Old id -> new id in kept order, and the merges whose two parts and result all stay."""
    old_to_new = {old: new for new, old in enumerate(kept)}
    kept_text = {tokens[i] for i in kept}
    new_merges = []
    for m in merges:
        a, b = m.split(" ", 1)
        if a in kept_text and b in kept_text and a + b in kept_text:
            new_merges.append(m)
    return old_to_new, new_merges


def shape_of(reader) -> VocabShape:
    import numpy as np

    by_name = {t.name: t for t in reader.tensors}
    emb = by_name["token_embd.weight"]
    hidden, n_vocab = (int(x) for x in emb.shape)
    present = tuple(n for n in VOCAB_TENSORS if n in by_name)
    total = sum(int(np.prod([int(x) for x in t.shape])) for t in reader.tensors)
    return VocabShape(n_vocab, hidden, total, present)


def write_reduced(src: Path, dst: Path, kept: list[int]) -> dict:
    """Copy ``src`` keeping only ``kept`` vocabulary rows and tokens, ids renumbered in kept order."""
    import gguf

    reader = gguf.GGUFReader(str(src))
    shape = shape_of(reader)
    tokens = reader.fields["tokenizer.ggml.tokens"].contents()
    merges = reader.fields["tokenizer.ggml.merges"].contents()
    if len(tokens) != shape.n_vocab:
        raise ValueError(f"{len(tokens)} tokens vs {shape.n_vocab} embedding rows")
    old_to_new, new_merges = remap(tokens, merges, kept)
    replaced: dict[str, object] = {}
    for k in TOKEN_ARRAY_KEYS:
        if k in reader.fields:
            values = reader.fields[k].contents()  # decode once: contents() rebuilds the whole list per call
            replaced[k] = [values[i] for i in kept]
    replaced["tokenizer.ggml.merges"] = new_merges
    for k in SPECIAL_ID_KEYS:
        if k in reader.fields:
            old = int(reader.fields[k].contents())
            if old not in old_to_new:
                raise ValueError(f"{k} = {old} is not in the kept list")
            replaced[k] = old_to_new[old]
    arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
    writer = gguf.GGUFWriter(str(dst), arch=arch, endianess=reader.endianess)
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        value = replaced.get(field.name, field.contents())
        writer.add_key_value(field.name, value, val_type, sub_type=sub_type)
    out = []
    for t in reader.tensors:
        data = t.data[kept] if t.name in shape.vocab_tensors else t.data
        out.append((t, data))
        writer.add_tensor_info(t.name, data.shape, data.dtype, data.nbytes, t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for _, data in out:
        writer.write_tensor_data(data, tensor_endianess=reader.endianess)
    writer.close()
    return {"n_keep": len(kept), "merges_kept": len(new_merges), "merges_before": len(merges),
            "removal": params_removed(shape, len(kept)).__dict__}
