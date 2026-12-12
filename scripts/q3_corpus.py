"""Q3 / R01 corpus A: per-token counts over JA + EN, as pre-registered (point 1).

Runs in a separate environment that adds ``mwparserfromhell`` 0.7.3 to the locked one (``uv.lock`` untouched):
    python scripts/q3_corpus.py --ja-dump JA.xml.bz2 --ja-sha1 SHA1 --en-corpus corpus.txt \
        --en-inventory inventory.jsonl --gguf TIED_BF16.gguf --out DIR

Writes ``DIR/counts.npy`` (one int64 per GGUF token id) and ``DIR/corpus.json`` (hashes and counts only;
no corpus or eval text). Any version or hash other than the pinned ones stops the run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

from origami import q3

EN_CORPUS_SHA256 = "a945452eb8dc4b9b0f31ebdb36786f25eb1373fd8f1f3b7cde0089c511c8309b"
EN_CORPUS_BYTES = 1_181_167_547
EN_INVENTORY_SHA256 = "6ef5a2c53ddb49286356b222408969d9a9065560b19b1c6e52d89df5db5b79d1"
EN_ROWS = 23_743
TOKENIZER = ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca")
VERSIONS = {"transformers": "5.27.0", "tokenizers": "0.23.3", "mwparserfromhell": "0.7.3"}
WORKERS = 8
CHUNK = 1 << 20


def file_hash(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        while b := f.read(CHUNK):
            h.update(b)
    return h.hexdigest()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def check_versions(lock: Path) -> dict:
    import importlib.metadata as md

    got = {k: md.version(k) for k in VERSIONS}
    lock_text = lock.read_text(encoding="utf-8")
    for k in ("transformers", "tokenizers"):
        if f'name = "{k}"\nversion = "{VERSIONS[k]}"' not in lock_text:
            raise SystemExit(f"uv.lock does not pin {k} {VERSIONS[k]}")
    if sys.version_info[:2] != (3, 12) or got != VERSIONS:
        raise SystemExit(f"version mismatch: python {sys.version}, {got} != {VERSIONS}")
    return {"python": sys.version.split()[0], **got, "uv_lock_sha256": file_hash(lock, "sha256")}


# --- extraction (pool workers) ---

def strip(body: str) -> str:
    import mwparserfromhell

    return mwparserfromhell.parse(body).strip_code(**q3.STRIP_ARGS)


def ja_pages(path: Path):
    """(title, body) of every ns 0 page without a <redirect> element, in file order; also counts all pages."""
    import bz2
    import xml.etree.ElementTree as ET

    stats = {"pages": 0, "ns0_non_redirect": 0}
    with bz2.open(path, "rb") as f:
        ns = ""
        for event, el in ET.iterparse(f, events=("start", "end")):
            if event == "start":
                if not ns and el.tag.startswith("{"):
                    ns = el.tag[: el.tag.index("}") + 1]
                continue
            if el.tag != ns + "page":
                continue
            stats["pages"] += 1
            if el.findtext(ns + "ns") == "0" and el.find(ns + "redirect") is None:
                text = el.find(f"{ns}revision/{ns}text")
                body = text.text if text is not None and text.text is not None else ""
                stats["ns0_non_redirect"] += 1
                yield el.findtext(ns + "title"), body
            el.clear()
    ja_pages.stats = stats


def en_bodies(corpus: Path, rows: list[dict]):
    with corpus.open("rb") as f:
        for r in rows:
            f.seek(r["global_offset"])
            raw = f.read(r["bytes"])
            if hashlib.sha256(raw).hexdigest() != r["sha256"]:
                raise SystemExit(f"EN row {r['doc_id']}: sha256 mismatch")
            yield raw.decode("utf-8")


# --- tokenization (pool workers) ---

_TOK = None


def _tok_init() -> None:
    global _TOK
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoTokenizer

    _TOK = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])


def tokenize(text: str) -> np.ndarray:
    ids = _TOK(text, add_special_tokens=False, split_special_tokens=True)["input_ids"]
    return np.asarray(ids, dtype=np.int32)


# --- eval-text matching (fork pool sharing the haystack) ---

_HAY: tuple[bytes, list[int]] | None = None


def _match(pattern: str) -> list[int]:
    return sorted(q3.articles_containing(_HAY[0], _HAY[1], pattern))


def excluded(keys: list[str], patterns: dict[str, list[str]]) -> dict[str, set[int]]:
    global _HAY
    _HAY = q3.haystack(keys)
    out = {}
    with mp.get_context("fork").Pool(WORKERS) as pool:
        for source, pats in patterns.items():
            hits: set[int] = set()
            for found in pool.imap(_match, pats, chunksize=8):
                hits.update(found)
            out[source] = hits
    _HAY = None
    return out


def eval_keys() -> dict[str, list[str]]:
    from origami.evals import prompts
    from origami.public import jmmlu

    out = {}
    for split in ("eval", "eval_v2", "calibration"):
        out[split] = [q3.title_key(it["text" if c == "extraction" else "user"])
                      for c in prompts.CATEGORIES for it in prompts.load_split(split, c)]
    out["jmmlu"] = [q3.title_key(d["question"]) for d in jmmlu.read_archive(jmmlu.archive_path())]
    for source, keys in out.items():
        if any(not k for k in keys):
            raise SystemExit(f"{source}: an eval string has an empty key")
    return out


def wikitext_keys() -> tuple[set[str], dict]:
    import pyarrow.parquet as pq

    from origami.public import datafiles, pins

    from huggingface_hub import hf_hub_download

    repo, config = "Salesforce/wikitext", "wikitext-2-raw-v1"
    pinned = pins.files(repo, config)  # only the test split is pinned; train and validation are hashed when read
    titles, info = [], {}
    for split in ("train", "validation", "test"):
        if split in pinned:
            path = datafiles.fetch(repo, pinned[split])
        else:
            path = Path(hf_hub_download(repo, f"{config}/{split}-00000-of-00001.parquet", repo_type="dataset",
                                        revision=pins.revision(repo)))
        found = q3.wikitext_titles(pq.read_table(path, columns=["text"]).column("text").to_pylist())
        info[split] = {"revision": pins.revision(repo), "sha256": datafiles.sha256(path), "titles": len(found)}
        titles += found
    return {q3.title_key(t) for t in titles}, info


def digest(texts) -> str:
    """sha256 over the per-article sha256 digests, in corpus order."""
    h = hashlib.sha256()
    for t in texts:
        h.update(hashlib.sha256(t.encode("utf-8")).digest())
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ja-dump", type=Path, required=True)
    p.add_argument("--ja-sha1", required=True)
    p.add_argument("--en-corpus", type=Path, required=True)
    p.add_argument("--en-inventory", type=Path, required=True)
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    m: dict = {"versions": check_versions(root / "uv.lock")}
    log(f"versions {m['versions']}")

    ja_sha1, ja_sha256 = file_hash(args.ja_dump, "sha1"), file_hash(args.ja_dump, "sha256")
    if ja_sha1 != args.ja_sha1:
        raise SystemExit(f"JA dump sha1 {ja_sha1} != pinned {args.ja_sha1}")
    en_sha = file_hash(args.en_corpus, "sha256")
    inv_sha = file_hash(args.en_inventory, "sha256")
    if (en_sha, inv_sha, args.en_corpus.stat().st_size) != (EN_CORPUS_SHA256, EN_INVENTORY_SHA256, EN_CORPUS_BYTES):
        raise SystemExit("EN extract or inventory differs from the pin")
    rows = [json.loads(line) for line in args.en_inventory.read_text(encoding="utf-8").splitlines() if line]
    pos = 0
    for r in rows:
        if r["global_offset"] != pos:
            raise SystemExit("EN inventory offsets are not contiguous")
        pos += r["bytes"]
    if len(rows) != EN_ROWS or pos != EN_CORPUS_BYTES:
        raise SystemExit("EN inventory does not cover the extract")
    m["inputs"] = {"ja_dump": {"name": args.ja_dump.name, "bytes": args.ja_dump.stat().st_size, "sha1": ja_sha1,
                               "sha256": ja_sha256},
                   "en_extract": {"bytes": EN_CORPUS_BYTES, "sha256": en_sha},
                   "en_inventory": {"rows": len(rows), "sha256": inv_sha},
                   "tokenizer": {"repo": TOKENIZER[0], "revision": TOKENIZER[1]},
                   "gguf_sha256": file_hash(args.gguf, "sha256")}
    wt_keys, m["inputs"]["wikitext2"] = wikitext_keys()
    m["inputs"]["wikitext2_title_keys"] = len(wt_keys)
    ev = eval_keys()
    m["inputs"]["eval_strings"] = {k: len(v) for k, v in ev.items()}
    log(f"inputs ok; wikitext title keys {len(wt_keys)}; eval strings {m['inputs']['eval_strings']}")

    with mp.get_context("spawn").Pool(WORKERS) as pool:
        ja = pool.map(strip, (b for _, b in ja_pages(args.ja_dump)), chunksize=16)
        ja_stats = ja_pages.stats
        log(f"JA stripped: {ja_stats}")
        en = pool.map(strip, en_bodies(args.en_corpus, rows), chunksize=16)
        log(f"EN stripped: {len(en)}")
    ja_ex = excluded([q3.title_key(t) for t in ja], ev)
    en_ex = excluded([q3.title_key(t) for t in en], ev)
    ja_out = set().union(*ja_ex.values())
    en_out = set().union(*en_ex.values())
    log(f"excluded JA {len(ja_out)}, EN {len(en_out)}")

    import gguf

    n_vocab = len(gguf.GGUFReader(str(args.gguf)).fields["tokenizer.ggml.tokens"].contents())
    counts = np.zeros(n_vocab, dtype=np.int64)
    ja_used = [i for i in range(len(ja)) if i not in ja_out]
    with mp.get_context("spawn").Pool(WORKERS, initializer=_tok_init) as pool:
        ja_tokens = 0
        for ids in pool.imap(tokenize, (ja[i] for i in ja_used), chunksize=8):
            counts += np.bincount(ids, minlength=n_vocab)
            ja_tokens += len(ids)
        log(f"JA tokens {ja_tokens} over {len(ja_used)} articles")

        order = q3.en_order(len(rows))
        wt_skip = {i for i, r in enumerate(rows) if q3.title_key(r["title"]) in wt_keys}

        def skip(page: int) -> str | None:
            if page in en_out:
                return "eval_text"
            if page in wt_skip:
                return "wikitext2_title"
            return None

        # Tokenize EN pages in walk order, a block at a time, until the walk has what it needs.
        en_counts: dict[int, np.ndarray] = {}
        eligible = [pg for pg in order if skip(pg) is None]
        block, at, total = 512, 0, 0
        while total < ja_tokens and at < len(eligible):
            pages = eligible[at: at + block]
            for pg, ids in zip(pages, pool.imap(tokenize, (en[pg] for pg in pages), chunksize=4)):
                en_counts[pg] = ids
                total += len(ids)
            at += block
    walk = q3.en_walk(order, skip, lambda pg: len(en_counts[pg]), ja_tokens)
    for pg in walk["used"]:
        counts += np.bincount(en_counts[pg], minlength=n_vocab)
    en_tokens = walk["tokens"]
    log(f"EN walk: {len(walk['used'])} pages, {en_tokens} tokens, skipped {walk['skipped']}, "
        f"shortfall {walk['shortfall']}")

    np.save(args.out / "counts.npy", counts)
    m["ja"] = {"pages_in_file": ja_stats["pages"], "ns0_non_redirect": ja_stats["ns0_non_redirect"],
               "excluded_eval_text": len(ja_out),
               "excluded_by_source": {k: len(v) for k, v in ja_ex.items()},
               "used": len(ja_used), "tokens": ja_tokens,
               "stripped_digest": digest(ja[i] for i in ja_used)}
    m["en"] = {"pages": len(rows), "excluded_eval_text_all_pages": len(en_out),
               "excluded_by_source_all_pages": {k: len(v) for k, v in en_ex.items()},
               "wikitext2_title_matches_all_pages": len(wt_skip),
               "walk_visited": walk["visited"], "walk_skipped": walk["skipped"], "used": len(walk["used"]),
               "tokens": en_tokens, "over_ja": en_tokens - ja_tokens, "shortfall": walk["shortfall"],
               "stripped_digest": digest(en[pg] for pg in walk["used"])}
    m["counts"] = {"total_tokens": int(counts.sum()), "seen_ids": int((counts > 0).sum()),
                   "n_vocab": n_vocab, "counts_npy_sha256": file_hash(args.out / "counts.npy", "sha256")}
    (args.out / "corpus.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
