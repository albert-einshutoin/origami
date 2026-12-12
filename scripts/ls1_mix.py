"""Build the LS-1 text mix as registered in ``docs/experiment-log.md`` ("LS-1 text mix recipe" as changed by
"LS-1 text mix recipe, corrected (v2)" and its v3 correction).

Reads the pinned, already-downloaded sources (no network), filters every unit against eval/, eval_v2/ and
calibration/, drops exact duplicates (normalized, first in seed order kept), then draws in seed 20261212 order:
every 5th unit to the hold-out, the rest to fit, until fit reaches its quota and the drawn count is a multiple
of 5 (hold-out = exactly a fifth of the drawn units). Writes:
  - OUT_DIR/ls1_fit.txt, OUT_DIR/ls1_holdout.txt, OUT_DIR/manifest.json (unit indices; local, ignored);
  - RECORD: counts and hashes only (no eval text, no per-item match), for the repo.
Exits non-zero if a hash differs, eval_v2 is missing, or a source cannot fill its quotas.

Usage (from scripts/): python ls1_mix.py DOWNLOADS WIKITEXT_TRAIN_PARQUET GGUF OUT_DIR RECORD
"""

from __future__ import annotations

import bz2
import hashlib
import json
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from q3_eval import Tok

from origami import ls1
from origami.evals import prompts

FILES = {  # name: (relative path, sha256, bytes)
    "wikitext2_train": ("wikitext-2-raw-v1/train-00000-of-00001.parquet",
                        "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7", 6_357_543),
    "wikinews": ("wikinews/jawikinews-20261201-pages-articles.xml.bz2",
                 "5840b06a51fc672a70e081e9acbc3117a4c71b04d64d36307aef4eef81c05e04", 10_082_450),
    "oasst2": ("oasst2/oasst2-33k-ja.jsonl", "71f82d3d6bb167a03b0a09794097ba020bfcffda531a404508d26ee80a62497d",
               73_789_956),
    "massive": ("massive/ja-JP-train-0000.parquet", "90fb4b86ba1b6ff76d07deb21c9b4d08a5fba329e09f79c14ae64a5c01fb1c6e",
                821_838),
}
REVISIONS = {
    "wikitext2_train": "Salesforce/wikitext@b08601e04326c79dfdd32d625aee71d232d685c3 wikitext-2-raw-v1 train",
    "wikinews": "dumps.wikimedia.org jawikinews-20261201-pages-articles.xml.bz2",
    "oasst2": "llm-jp/oasst2-33k-ja@df6f564ceaa48d3435a200f9f926aa9ab71768a9 oasst2-33k-ja.jsonl",
    "massive": ("AmazonScience/massive@refs/convert/parquet ed58ac423a2f4121720918bf5301577edce4ffd3 "
                "ja-JP/train/0000.parquet (main ff6bd8e4b27c3543e4f8fe2108f32bb95a6f8740)"),
}
LICENSES = {"wikitext2_train": "CC BY-SA 3.0 and GFDL (card metadata); CC BY-SA 4.0 (card text); used locally since E01",
            "wikinews": "CC BY 4.0 (site rights info)",
            "oasst2": "Apache-2.0", "massive": "CC BY 4.0"}
FIT_QUOTAS = {"wikitext2_train": 100_000, "wikinews": 50_000, "oasst2": 25_000,
              "massive": 25_000}  # fit tokens (50 / 25 / 12.5 / 12.5 % of 200k), in the registered source order
GGUF_SHA256 = "b3314af73afc08afe683ff7772c536df84aa2970ab4ed0202976652151cf6bac"
EVAL_SETS = ("eval", "eval_v2", "calibration")
EVAL_SIZES = {"eval": 78, "eval_v2": 600, "calibration": 45}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(path: Path, want_sha: str, want_size: int) -> str:
    got = sha256(path)
    if got != want_sha:
        raise SystemExit(f"{path.name}: sha256 {got} differs from the pinned {want_sha}")
    if path.stat().st_size != want_size:
        raise SystemExit(f"{path.name}: {path.stat().st_size} B differs from the pinned {want_size} B")
    return got


def cross_part_texts(fit: list[str], holdout: list[str]) -> dict[str, int]:
    """Distinct strings found in both parts: raw, and after the registered ``norm``."""
    return {"raw": len(set(fit) & set(holdout)),
            "normalized": len({ls1.norm(t) for t in fit} & {ls1.norm(t) for t in holdout})}


def cross_part(texts: list[str], d: ls1.Draw) -> dict[str, int]:
    return cross_part_texts([texts[i] for i in d.fit], [texts[i] for i in d.holdout])


def overlap_scan(index: ls1.EvalIndex, texts: list[str], d: ls1.Draw) -> dict[str, dict[str, int]]:
    """Re-run the registered eval check on every drawn unit: units per part that match each eval set (must be 0)."""
    scan = {}
    for part, ids in (("fit", d.fit), ("holdout", d.holdout)):
        hits: Counter[str] = Counter()
        for i in ids:
            hits.update(index.matches(texts[i]))
        scan[part] = {s: hits[s] for s in EVAL_SETS}
    return scan


def wikinews_units(path: Path) -> list[str]:
    units = []
    with bz2.open(path, "rb") as f:
        for _, elem in ET.iterparse(f, events=("end",)):
            if not elem.tag.endswith("}page"):
                continue
            ns = elem.findtext("{*}ns")
            redirect = elem.find("{*}redirect") is not None
            text = elem.findtext("{*}revision/{*}text") or ""
            if ns == "0" and not redirect and not text.lstrip().upper().startswith(("#REDIRECT", "#転送")):
                plain = ls1.strip_wikitext(text)
                if plain:
                    units.append(plain)
            elem.clear()
    return units


def load_units(downloads: Path, wikitext: Path) -> dict[str, list[str]]:
    return {
        "wikitext2_train": ls1.wikitext_articles(pq.read_table(wikitext).column("text").to_pylist()),
        "wikinews": wikinews_units(downloads / FILES["wikinews"][0]),
        "oasst2": [ls1.oasst_text(json.loads(line)) for line in
                   (downloads / FILES["oasst2"][0]).read_text(encoding="utf-8").splitlines() if line.strip()],
        "massive": pq.read_table(downloads / FILES["massive"][0]).column("utt").to_pylist(),
    }


def eval_index() -> ls1.EvalIndex:
    items = {}
    for split in EVAL_SETS:
        pairs = [(c, it) for c in prompts.CATEGORIES for it in prompts.load_split(split, c)]
        if len(pairs) != EVAL_SIZES[split]:
            raise SystemExit(f"{split}: {len(pairs)} items, expected {EVAL_SIZES[split]}")
        items[split] = pairs
    return ls1.EvalIndex.build(items)


def main() -> None:
    downloads, wikitext, gguf, out_dir, record_path = (Path(a) for a in sys.argv[1:6])
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    hashes = {name: check(downloads / rel if name != "wikitext2_train" else wikitext, s, b)
              for name, (rel, s, b) in FILES.items()}
    if sha256(gguf) != GGUF_SHA256:
        raise SystemExit("tokenizer GGUF sha256 differs from the E01 BF16 file")
    log("hashes ok; loading units")
    units = load_units(downloads, wikitext)
    index = eval_index()
    log("eval index built; filtering " + ", ".join(f"{k} {len(v)}" for k, v in units.items()))
    sources = {}
    kept_by_source = {}
    for name, texts in units.items():
        per_set: Counter[str] = Counter()
        kept = []
        for text in texts:
            hit = index.matches(text)
            per_set.update(hit)
            kept.append(not hit)
        kept_by_source[name] = kept
        sources[name] = {"units": len(texts), "dropped": kept.count(False), "kept": kept.count(True),
                         "dropped_by_eval_set": {s: per_set[s] for s in EVAL_SETS}}
        log(f"{name}: dropped {kept.count(False)} of {len(texts)} {dict(per_set)}")
    tok = Tok(gguf)
    try:
        parts: dict[str, list[str]] = {"holdout": [], "fit": []}
        manifest = {}
        for name, texts in units.items():
            cache: dict[int, int] = {}

            def n_tokens(i: int, texts: list[str] = texts, cache: dict[int, int] = cache) -> int:
                if i not in cache:
                    cache[i] = len(tok.tokenize(texts[i], parse_special=False))
                return cache[i]

            try:
                d = ls1.draw(len(texts), kept_by_source[name].__getitem__, n_tokens, FIT_QUOTAS[name],
                             key=lambda i, texts=texts: ls1.norm(texts[i]))
            except ls1.QuotaNotMet as exc:
                raise SystemExit(f"{name}: {exc}; stop and ask the owner (no substitute source)") from exc
            parts["holdout"] += [texts[i] for i in d.holdout]
            parts["fit"] += [texts[i] for i in d.fit]
            manifest[name] = {"holdout": list(d.holdout), "fit": list(d.fit)}
            drawn = len(d.holdout) + len(d.fit)
            sources[name].update({"exact_duplicates_dropped": d.duplicates, "drawn_units": drawn,
                                  "holdout_units": len(d.holdout), "fit_units": len(d.fit),
                                  "holdout_unit_share": len(d.holdout) / drawn, "fit_unit_share": len(d.fit) / drawn,
                                  "holdout_tokens": d.holdout_tokens, "fit_tokens": d.fit_tokens,
                                  "cross_part_exact": cross_part(texts, d),
                                  "eval_overlap_scan": overlap_scan(index, texts, d)})
            if len(d.holdout) * ls1.HOLDOUT_EVERY != drawn:
                raise SystemExit(f"{name}: hold-out {len(d.holdout)} is not exactly a fifth of {drawn}")
            log(f"{name}: {d.duplicates} duplicates dropped; hold-out {len(d.holdout)} units {d.holdout_tokens} tok, "
                f"fit {len(d.fit)} units {d.fit_tokens} tok")
        out_dir.mkdir(parents=True, exist_ok=True)
        files = {}
        for part, texts in parts.items():
            body = "\n\n".join(texts) + "\n"
            path = out_dir / f"ls1_{part}.txt"
            path.write_text(body, encoding="utf-8")
            files[part] = {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path),
                           "units": len(texts), "tokens_whole_file": len(tok.tokenize(body, parse_special=False))}
        tokenizer = tok.info
    finally:
        tok.close()
    (out_dir / "manifest.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    total = files["fit"]["tokens_whole_file"] + files["holdout"]["tokens_whole_file"]
    both = cross_part_texts(parts["fit"], parts["holdout"])
    if both["raw"] or both["normalized"]:
        raise SystemExit(f"exact strings in both fit and hold-out: {both}")
    if files["fit"]["tokens_whole_file"] < 200_000:
        raise SystemExit(f"fit part has {files['fit']['tokens_whole_file']} tokens, fewer than 200,000")
    record = {
        "recipe": ("docs/experiment-log.md, LS-1 text mix recipe; LS-1 text mix recipe, corrected (v2), "
                   "with its correction (v3)"),
        "owner_picks": "1a A, 1b A, 1c A", "seed": ls1.SEED,
        "split": {"holdout_every": ls1.HOLDOUT_EVERY, "dedup": "norm(unit) exact, first in seed order kept",
                  "stop": "fit tokens reach the source's fit quota, then the drawn count reaches a multiple of 5"}, "started": started,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "tokenizer": {"gguf_sha256": GGUF_SHA256, "add_special": False, "parse_special": False, "info": tokenizer},
        "filter": {"normalize": "NFKC, casefold, strip [\\s\\W_]+", "near_dup_jaccard": ls1.NEAR_DUP_JACCARD,
                   "span": ls1.SPAN, "eval_sets": EVAL_SIZES},
        "inputs": {n: {"revision": REVISIONS[n], "license": LICENSES[n], "sha256": hashes[n]} for n in FILES},
        "fit_quotas_tokens": FIT_QUOTAS,
        "sources": sources, "parts": files, "total_tokens": total, "cross_part_exact_all_sources": both,
        "manifest_sha256": sha256(out_dir / "manifest.json"),
    }
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"parts": files, "total_tokens": total}))


if __name__ == "__main__":
    main()
