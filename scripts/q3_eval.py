"""Q3 / R01: the <= 5 % prompt-token rule and Gate 2's byte-level WikiText-2 PPL, as pre-registered.

``docs/experiment-log.md``, "Q3 pre-registration (owner decisions 2026-12-11)" point 4 and
"Gate 2 PPL unit for R01". Own eval and JMMLU are not scored here.

Usage:
  python scripts/q3_eval.py prompts --orig ORIG.gguf --arm 32000=A.gguf --arm 47161=B.gguf --out prompts.json
  python scripts/q3_eval.py ppl --orig ORIG.gguf --model M.gguf --out ppl_M.json   # one heavy job
  python scripts/q3_eval.py compare --orig ppl_orig.json --cand ppl_A.json --out gate2_A.json

Only counts, hashes and NLL values are written; no eval or WikiText text.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

from origami import envinfo, paired, q3
from origami.paths import PROJECT_ROOT

TOK_BIN = PROJECT_ROOT / ".cache/llama.cpp/build/bin/llama-tok"
TOKENIZER = ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca")
EVAL_SET = "eval_v2"
N_PROMPTS = 600


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


class Tok:
    """A persistent ``llama-tok`` process (vocabulary only)."""

    def __init__(self, model: Path):
        self.proc = subprocess.Popen([str(TOK_BIN), str(model)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
        self.info = self.call({"op": "info"})

    def call(self, req: dict) -> dict:
        self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"llama-tok exited (code {self.proc.poll()})")
        out = json.loads(line)
        if "error" in out:
            raise RuntimeError(out["error"])
        return out

    def tokenize(self, text: str, parse_special: bool) -> list[int]:
        return self.call({"op": "tokenize", "text": text, "add_special": False, "parse_special": parse_special})["ids"]

    def pieces(self, ids: list[int]) -> list[bytes]:
        return [bytes.fromhex(h) for h in self.call({"op": "pieces", "ids": ids})["hex"]]

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait(timeout=60)


def file_info(path: Path) -> dict:
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": envinfo.sha256_file(path)}


# --- the <= 5 % prompt rule ---

def rendered_prompts() -> list[tuple[str, str, str]]:
    """(category, rendered prompt, raw user text) for every eval v2 item, rendered as the runner renders it."""
    from transformers import AutoTokenizer

    from origami.evals import prompts

    hf = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    out = []
    for cat in prompts.CATEGORIES:
        for item in prompts.load_split(EVAL_SET, cat):
            messages, tools = prompts.build_messages(cat, item, EVAL_SET)
            text = hf.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                          enable_thinking=prompts.ENABLE_THINKING, tokenize=False)
            out.append((cat, text, item["text" if cat == "extraction" else "user"]))
    if len(out) != N_PROMPTS:
        raise SystemExit(f"{len(out)} eval v2 prompts, registered {N_PROMPTS}")
    return out


def count(tok: Tok, items: list[tuple[str, str, str]]) -> dict:
    per_cat: dict[str, int] = {}
    raw = 0
    for cat, text, user in items:
        per_cat[cat] = per_cat.get(cat, 0) + len(tok.tokenize(text, parse_special=True))
        raw += len(tok.tokenize(user, parse_special=True))
    return {"total": sum(per_cat.values()), "per_category": per_cat, "raw_user_text": raw}


def run_prompts(args) -> dict:
    items = rendered_prompts()
    models = {"original": args.orig, **{k: Path(v) for k, v in (a.split("=", 1) for a in args.arm)}}
    counts = {}
    for name, path in models.items():
        tok = Tok(path)
        counts[name] = {"file": file_info(path), "add_bos": tok.info["add_bos"], **count(tok, items)}
        tok.close()
        log(f"{name}: {counts[name]['total']} prompt tokens")
    orig = counts["original"]["total"]
    rule = "100 * reduced <= 105 * original (total over all 600 eval v2 prompts)"
    arms = {}
    for name in models:
        if name == "original":
            continue
        red = counts[name]["total"]
        arms[name] = {"reduced": red, "original": orig, "ratio": red / orig,
                      "per_category_ratio": {c: counts[name]["per_category"][c] / counts["original"]["per_category"][c]
                                             for c in counts["original"]["per_category"]},
                      "raw_user_text_ratio": counts[name]["raw_user_text"] / counts["original"]["raw_user_text"],
                      "verdict": "PASS" if 100 * red <= 105 * orig else "FAIL"}
    return {"eval_set": EVAL_SET, "n_prompts": len(items), "rule": rule, "parse_special": True,
            "render": "apply_chat_template(tools, add_generation_prompt=True, enable_thinking=False, tokenize=False)",
            "counts": counts, "arms": arms}


# --- Gate 2, byte-level WikiText-2 ---

def byte_windows(orig: Path, text: bytes, s: dict) -> list[tuple[int, int]]:
    from origami.public import wikitext

    tok = Tok(orig)
    ids = tok.tokenize(text.decode("utf-8"), parse_special=False)
    pieces = tok.pieces(ids)
    tok.close()
    ws = wikitext.windows(len(ids), s["ppl_context"], s["ppl_stride"])[: s["ppl_windows"] or None]
    return q3.window_byte_ranges(pieces, text, ws)


def run_ppl(args) -> dict:
    from origami.public import wikitext
    from origami.tiers import plan, scorer

    s = plan.load_config()["settings"]
    text = wikitext.load_text().encode("utf-8")
    ranges = byte_windows(args.orig, text, s)
    tok = Tok(args.model)
    seqs = []
    for i, (a, b) in enumerate(ranges):
        window = text[a:b]
        ids = tok.tokenize(window.decode("utf-8"), parse_special=False)
        seqs.append((window, ids))
    n_ctx = max(len(ids) for _, ids in seqs) + 1
    rows = []
    with scorer.Scorer(args.model, n_ctx, threads=s["threads"]) as sc:
        bos = [sc.info["bos"]] if sc.info["add_bos"] else []
        for i, ((a, b), (window, ids)) in enumerate(zip(ranges, seqs)):
            if sc.tokenize(window.decode("utf-8"), add_special=False) != ids:
                raise SystemExit(f"window {i}: llama-tok and llama-score tokenize differently")
            fed = bos + ids
            start = len(bos) + 1  # the first window token is not scored
            try:
                nbytes = q3.scored_bytes(tok.pieces(fed), window, start)
            except ValueError as e:
                raise SystemExit(f"window {i}: {e}") from e
            lp, n, _ = sc.score(fed, start)
            rows.append({"window": i, "byte_begin": a, "byte_end": b, "n_tokens": len(fed), "n_scored": n,
                         "nll": -lp, "scored_bytes": nbytes, "nll_per_byte": -lp / nbytes})
        info = sc.info
    tok.close()
    return {"model": file_info(args.model), "windows_from": file_info(args.orig), "context": s["ppl_context"],
            "stride": s["ppl_stride"], "n_windows": len(rows), "n_ctx": n_ctx, "bos_prepended": bool(bos),
            "text_bytes": len(text), "tokenizer": info,
            "nll_per_byte": q3.nll_per_byte([r["nll"] for r in rows], [r["scored_bytes"] for r in rows]),
            "windows": rows}


def run_compare(args) -> dict:
    o = json.loads(args.orig.read_text(encoding="utf-8"))
    c = json.loads(args.cand.read_text(encoding="utf-8"))
    if [(w["byte_begin"], w["byte_end"]) for w in o["windows"]] != [(w["byte_begin"], w["byte_end"]) for w in c["windows"]]:
        raise SystemExit("the two runs used different byte windows")
    if o["windows_from"]["sha256"] != c["windows_from"]["sha256"] or o["model"]["sha256"] != o["windows_from"]["sha256"]:
        raise SystemExit("windows must come from the original file, scored as the original")
    iv = paired.window_interval([w["nll_per_byte"] for w in o["windows"]], [w["nll_per_byte"] for w in c["windows"]])
    bound = math.log(1.05)
    b, cc = o["nll_per_byte"], c["nll_per_byte"]
    return {"original": o["model"], "candidate": c["model"], "b": b, "c": cc, "pooled_c_minus_b": cc - b,
            "exp_pooled_c_minus_b": math.exp(cc - b), "equal_weight_mean_d": iv["mean_diff"], "interval": iv,
            "bound_ln_1_05": bound, "verdict": q3.verdict(iv["lo"], iv["hi"], bound),
            "scored_bytes": {"original": sum(w["scored_bytes"] for w in o["windows"]),
                             "candidate": sum(w["scored_bytes"] for w in c["windows"])},
            "scored_tokens": {"original": sum(w["n_scored"] for w in o["windows"]),
                              "candidate": sum(w["n_scored"] for w in c["windows"])}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prompts")
    a.add_argument("--orig", type=Path, required=True)
    a.add_argument("--arm", action="append", required=True)
    a.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("ppl")
    a.add_argument("--orig", type=Path, required=True)
    a.add_argument("--model", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("compare")
    a.add_argument("--orig", type=Path, required=True)
    a.add_argument("--cand", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = {"prompts": run_prompts, "ppl": run_ppl, "compare": run_compare}[args.cmd](args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    summary = {k: v for k, v in out.items() if k not in ("windows", "counts")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
