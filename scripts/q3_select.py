"""Q3 / R01: the registered cut / fill for both arms (nested), from corpus A counts.

Usage:
    python scripts/q3_select.py --counts counts.npy --gguf TIED_BF16.gguf --out DIR

Writes ``DIR/keep-32000.txt`` and ``DIR/keep-47161.txt`` (old ids, ascending = new-id order) and
``DIR/kept.json`` (hashes and counts). An arm short of N is reported and gets no keep file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from origami import r01


def arm_report(sel: dict, counts: np.ndarray, start: set[int], always: set[int]) -> dict:
    kept = sel["kept"]
    anc = sel["via_ancestor"]["walk"] | sel["via_ancestor"]["fill"]
    new = set(kept) - start
    return {
        "n": sel["n"], "kept": len(kept), "shortfall": sel["shortfall"],
        "from_start": len(start), "always_kept": len(always & set(kept)),
        "added_walk": len(sel["added"]["walk"]), "added_fill": len(sel["added"]["fill"]),
        "skipped_no_room": sel["skipped"],
        "via_ancestor_walk": len(sel["via_ancestor"]["walk"]), "via_ancestor_fill": len(sel["via_ancestor"]["fill"]),
        "ancestors_never_seen": sum(1 for t in anc if counts[t] == 0),
        "kept_seen": sum(1 for t in kept if counts[t] > 0),
        "kept_unseen": sum(1 for t in kept if counts[t] == 0),
        "kept_unseen_excluding_always": sum(1 for t in kept if counts[t] == 0 and t not in always),
        "corpus_tokens_covered": int(sum(int(counts[t]) for t in kept)),
        "new_vs_start": len(new),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--counts", type=Path, required=True)
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    import gguf

    reader = gguf.GGUFReader(str(args.gguf))
    tokens = reader.fields["tokenizer.ggml.tokens"].contents()
    types = reader.fields["tokenizer.ggml.token_type"].contents()
    merges = reader.fields["tokenizer.ggml.merges"].contents()
    counts = np.load(args.counts)
    if len(counts) != len(tokens):
        raise SystemExit(f"{len(counts)} counts vs {len(tokens)} tokens")
    if any(counts[i] > 0 and types[i] != r01.NORMAL_TYPE for i in range(len(tokens))):
        raise SystemExit("a non-normal token was seen in the corpus")
    always = set(r01.always_kept(tokens, types))
    if len(always) != r01.N_ALWAYS:
        raise SystemExit(f"{len(always)} always-kept tokens, registered {r01.N_ALWAYS}")
    parents = r01.merge_parents(tokens, merges)
    seen, fill = r01.seen_order(counts), r01.fill_order(counts, types)
    args.out.mkdir(parents=True, exist_ok=True)
    out = {"counts_sha256": hashlib.sha256(args.counts.read_bytes()).hexdigest(),
           "seen_ids": len(seen), "unseen_normal": len(fill), "always_kept": len(always),
           "pad_dropped": sum(1 for t in types if t == r01.PAD_TYPE), "arms": {}}
    start = always
    for n in r01.ARMS:  # 32,000 first; 47,161 starts from its final set (nesting)
        sel = r01.cut_fill(n, start, seen, fill, parents)
        rep = arm_report(sel, counts, start, always)
        if sel["shortfall"] == 0:
            report = r01.check_kept(tokens, types, merges, sel["kept"])
            if any(report.values()):
                raise SystemExit(f"arm {n}: kept list leaves tokens out")
            text = "".join(f"{i}\n" for i in sel["kept"])
            path = args.out / f"keep-{n}.txt"
            path.write_text(text, encoding="utf-8")
            rep["keep_file_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        rep["subset_of_previous"] = start <= set(sel["kept"])
        out["arms"][str(n)] = rep
        start = set(sel["kept"])
    (args.out / "kept.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
