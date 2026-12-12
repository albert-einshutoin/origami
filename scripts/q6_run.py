"""Q6 (Astra's test A): build, score and judge, exactly as registered in ``docs/experiment-log.md``
("Q6 pre-registration"). One heavy job per invocation; every stage writes one JSON under ``results/q6/``.

Usage:
  python scripts/q6_run.py build             # slice -> stock convert -> stock quantize -> block upgrades -> bytes
  python scripts/q6_run.py ppl ARM           # ARM: q6, e01, bf16; the 40 windows of the registered cut text
  python scripts/q6_run.py own               # eval v2, all three categories, plain arm, on the Q6 file
  python scripts/q6_run.py stats             # primary, PPL and own-eval checks, and the verdict

A stage that hits a registered "Untested" condition writes it to results/q6/untested.json and exits 3.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from origami import envinfo, paired
from origami.cli import _check_disk
from origami.evals import prompts
from origami.ffn import calib, llamacpp, reduce
from origami.ffn.variants import _index_digest
from origami.modeling import model_dir
from origami.paths import ARTIFACTS_DIR, PROJECT_ROOT, rel
from origami.public import wikitext
from origami.tiers import plan, scorer
from origami.tiers import run as tiers_run

OUT = PROJECT_ROOT / "results" / "q6"
WORK = PROJECT_ROOT / ".cache" / "q6"
HF_DIR = WORK / "hf-keep075"
GGUF_DIR = ARTIFACTS_DIR / "q6"
BF16_SLICE = GGUF_DIR / "qwen3-0.6b-keep075-bf16.gguf"
BASE = WORK / "keep075-q4_k_m-base.gguf"
TRIAL = WORK / "keep075-q4_k_m-trial.gguf"
FINAL = GGUF_DIR / "qwen3-0.6b-keep075-q4_k_m-up.gguf"

# Registered inputs.
LAYERS = [12, 13, 14, 15]
KEEP, N_FF = 0.75, 3072
K = round(KEEP * N_FF)  # 2304, as variants.Variant.kept
GRAM_SHA256 = "69c014b79eeccfaebf91e69f366a71bcb1d4799f617f2bc7a1333d5a526d4b1d"
INDEX_SHA = {12: "c6551cb714efb600", 13: "1bca41a86a146020", 14: "e0853b8eda8f4257", 15: "ba2da9448b594878"}
SNAPSHOT_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
E01_BYTES = 484_219_840
BYTES_MIN = 481_798_741  # ceil(0.995 * E01_BYTES)
UPGRADE_FROM, UPGRADE_TO = "Q4_K", "q6_k"
CUT_TEXT = WORK / "wikitext2_test_chunks41_80.txt"
CUT_SHA256 = "e4459bce2bc682846579277560d3fcadd557d5d37a21bafbced77321944570f2"
N_WINDOWS, CONTEXT = 40, 2048
ARMS = {
    "e01": ("artifacts/e01/qwen3-0.6b-q4_k_m.gguf", "5a66c1be5dc3196aa33dc1bed397aaee85042362d46298bc56ec7c2c4c1e3f75"),
    "bf16": ("artifacts/e01/qwen3-0.6b-bf16.gguf", "b3314af73afc08afe683ff7772c536df84aa2970ab4ed0202976652151cf6bac"),
}
PPL_LIMIT = math.log(1.05)
OWN_MARGIN = Fraction(5, 100)
OWN_REFERENCE = {  # the original's records that set the frozen floors: (file, metric, floor %)
    "conversation": ("results/e01_tiers/qwen3-0.6b/e19_bf16_none_records.jsonl", "pass", 30),
    "extraction": ("results/qr/qwen3-0.6b/bf16_own_records.jsonl", "exact", 60),
    "tool_calling": ("results/qr/qwen3-0.6b/bf16_own_records.jsonl", "exact", 35),
}
UNTESTED = 3


def write(name: str, data: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def untested(stage: str, reason: str, detail: dict | None = None) -> None:
    write("untested.json", {"verdict": "Untested", "stage": stage, "reason": reason, **(detail or {})})
    print(f"Untested at {stage}: {reason}", file=sys.stderr)
    sys.exit(UNTESTED)


def timed(cmd: list[str], **kw) -> dict:
    start = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, **kw)
    root = str(PROJECT_ROOT) + "/"
    return {"cmd": " ".join(str(c) for c in cmd).replace(root, ""), "exit": proc.returncode,
            "wall_s": time.perf_counter() - start, "stdout_tail": proc.stdout[-4000:].replace(root, ""),
            "stderr_tail": proc.stderr[-4000:].replace(root, "")}


# ---- build -------------------------------------------------------------------------------------------------------

def slice_checkpoint() -> dict:
    """Pinned snapshot with layers 12-15 sliced to the 2,304 activation-selected neurons; all else byte-identical."""
    src = model_dir()
    if src.name != SNAPSHOT_REVISION:
        raise SystemExit(f"snapshot {src.name} is not the pinned revision")
    grams, _, manifest = calib.load_grams(ARTIFACTS_DIR / "ffn" / "gram", LAYERS)
    if manifest["sha256"] != GRAM_SHA256:
        raise SystemExit("Gram sha256 differs from the registered one")
    with safe_open(str(src / "model.safetensors"), "pt") as f:
        tensors = {k: f.get_tensor(k) for k in f.keys()}
        meta = f.metadata()
    per_layer = {}
    for i in LAYERS:
        names = [f"model.layers.{i}.mlp.{p}.weight" for p in ("gate_proj", "up_proj", "down_proj")]
        gate, up, down = (tensors[n] for n in names)
        red = reduce.reduce_layer(*(t.to(torch.float64) for t in (gate, up, down)), grams[i], K, "activation", "none",
                                  0.01)
        digest = _index_digest(red.index)
        if digest != INDEX_SHA[i]:
            raise SystemExit(f"layer {i}: index digest {digest} != registered {INDEX_SHA[i]}")
        idx = red.index.to(torch.int64)
        tensors[names[0]] = gate[idx].contiguous()
        tensors[names[1]] = up[idx].contiguous()
        tensors[names[2]] = down[:, idx].contiguous()
        per_layer[i] = {"k": len(idx), "index_sha": digest}
    if HF_DIR.exists():
        shutil.rmtree(HF_DIR)
    HF_DIR.mkdir(parents=True)
    save_file(tensors, str(HF_DIR / "model.safetensors"), metadata=meta)
    for p in src.iterdir():
        if p.name != "model.safetensors":
            shutil.copyfile(p, HF_DIR / p.name)
    return {"snapshot_revision": src.name, "gram_sha256": manifest["sha256"], "per_layer": per_layer,
            "safetensors_sha256": envinfo.sha256_file(HF_DIR / "model.safetensors")}


def tensor_types(path: Path) -> dict[str, str]:
    from gguf import GGUFReader

    return {t.name: t.tensor_type.name for t in GGUFReader(str(path)).tensors}


def quantize(dst: Path, upgrades: list[int], pins: dict[int, str] | None = None) -> dict:
    """Stock llama-quantize Q4_K_M. With ``pins`` (the plain build's ffn_down types), every ffn_down is named
    explicitly: the upgraded ones as Q6_K, the rest as their plain-build type. Overriding only some of them shifts
    Q4_K_M's ffn_down layer counter (llama-quant.cpp skips the mix for overridden tensors) and so changes other
    layers' types; pinning all of them keeps every tensor except the upgraded ones at its plain-build type."""
    types = {n: (UPGRADE_TO if n in upgrades else t.lower()) for n, t in (pins or {}).items()}
    opts = [a for n, t in sorted(types.items()) for a in ("--tensor-type", rf"^blk\.{n}\.ffn_down\.weight$={t}")]
    return timed([str(llamacpp.BIN / "llama-quantize"), *opts, str(BF16_SLICE), str(dst), llamacpp.QUANT_TYPE])


def check_types(base: dict[str, str], path: Path, upgrades: list[int]) -> dict[str, list[str]]:
    """Tensors whose type differs from the plain build, other than the upgraded ffn_down -> Q6_K."""
    got, want = tensor_types(path), {**base, **{f"blk.{n}.ffn_down.weight": "Q6_K" for n in upgrades}}
    bad = {k: [want.get(k), got.get(k)] for k in set(got) | set(want) if want.get(k) != got.get(k)}
    if bad:
        raise SystemExit(f"{path.name}: tensor types differ from the registered rule: {bad}")
    return bad


def build() -> None:
    _check_disk()
    start = time.perf_counter()
    WORK.mkdir(parents=True, exist_ok=True)
    GGUF_DIR.mkdir(parents=True, exist_ok=True)
    rec: dict = {"commands": []}
    t = time.perf_counter()
    rec["slice"] = slice_checkpoint()
    rec["commands"].append({"cmd": "slice (scripts/q6_run.py)", "exit": 0, "wall_s": time.perf_counter() - t})
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONPATH": str(llamacpp.LLAMA / "gguf-py")}
    conv = timed(["uv", "run", "--with", llamacpp.SENTENCEPIECE, "python", str(llamacpp.LLAMA / "convert_hf_to_gguf.py"),
                  str(HF_DIR), "--outtype", "bf16", "--outfile", str(BF16_SLICE)], env=env, cwd=PROJECT_ROOT)
    rec["commands"].append(conv)
    if conv["exit"] != 0:
        write("build.json", rec)
        untested("export", "the stock converter did not write the keep-0.75 shapes", {"command": conv})
    rec["bf16_slice"] = {"bytes": BF16_SLICE.stat().st_size, "sha256": envinfo.sha256_file(BF16_SLICE)}
    base = quantize(BASE, [])
    rec["commands"].append(base)
    if base["exit"] != 0:
        write("build.json", rec)
        untested("quantize", "stock llama-quantize did not quantize the keep-0.75 file", {"command": base})
    base_types = tensor_types(BASE)
    types = base_types
    pins = {n: types[f"blk.{n}.ffn_down.weight"] for n in range(28)}
    cands = [n for n in range(28) if types.get(f"blk.{n}.ffn_down.weight") == UPGRADE_FROM]
    rec["base"] = {"bytes": BASE.stat().st_size, "sha256": envinfo.sha256_file(BASE),
                   "ffn_down_types": {n: types[f"blk.{n}.ffn_down.weight"] for n in range(28)}, "candidates": cands}
    chosen, sizes = [], []
    if BASE.stat().st_size <= E01_BYTES:
        for j in range(1, len(cands) + 1):
            q = quantize(TRIAL, cands[:j], pins)
            rec["commands"].append(q)
            if q["exit"] != 0:
                write("build.json", rec)
                untested("quantize", "llama-quantize failed on an upgrade trial", {"command": q})
            check_types(base_types, TRIAL, cands[:j])
            size = TRIAL.stat().st_size
            sizes.append({"upgraded": cands[:j], "bytes": size})
            if size > E01_BYTES:
                break
            chosen = cands[:j]
    rec["trials"] = sizes
    rec["upgraded_layers"] = chosen
    final = quantize(FINAL, chosen, pins)
    rec["commands"].append(final)
    check_types(base_types, FINAL, chosen)
    rec["types_check"] = "every tensor has its plain-build type except the upgraded ffn_down (Q6_K)"
    for p in (BASE, TRIAL):
        p.unlink(missing_ok=True)
    size = FINAL.stat().st_size
    types = tensor_types(FINAL)
    rec["final"] = {"path": rel(FINAL), "bytes": size, "sha256": envinfo.sha256_file(FINAL),
                    "ffn_down_types": {n: types[f"blk.{n}.ffn_down.weight"] for n in range(28)},
                    "ffn_shapes": {}}
    from gguf import GGUFReader

    for t in GGUFReader(str(FINAL)).tensors:
        if t.name.startswith(tuple(f"blk.{n}.ffn_" for n in LAYERS)) and t.name.endswith(".weight") \
                and "norm" not in t.name:
            rec["final"]["ffn_shapes"][t.name] = [int(x) for x in t.shape]
    rec["byte_rule"] = {"min": BYTES_MIN, "max": E01_BYTES, "bytes": size, "met": BYTES_MIN <= size <= E01_BYTES}
    rec["wall_s"] = time.perf_counter() - start
    rec["llama_cpp"] = {"tag": llamacpp.TAG, "commit": llamacpp.SHA}
    write("build.json", rec)
    if not rec["byte_rule"]["met"]:
        untested("bytes", "the byte match failed", {"byte_rule": rec["byte_rule"]})
    print(json.dumps({k: rec[k] for k in ("upgraded_layers", "byte_rule")}))


# ---- scoring -----------------------------------------------------------------------------------------------------

def arm_file(arm: str) -> dict:
    if arm == "q6":
        b = json.loads((OUT / "build.json").read_text())["final"]
        path, sha = PROJECT_ROOT / b["path"], b["sha256"]
    else:
        path, sha = PROJECT_ROOT / ARMS[arm][0], ARMS[arm][1]
    got = envinfo.sha256_file(path)
    if got != sha:
        raise SystemExit(f"{arm}: sha256 {got} != {sha}")
    return {"arm": arm, "path": rel(path), "bytes": path.stat().st_size, "sha256": got}


def settings() -> dict:
    return plan.load_config()["settings"]


def ppl(arm: str) -> None:
    _check_disk()
    info, s = arm_file(arm), settings()
    data = CUT_TEXT.read_bytes()
    if hashlib.sha256(data).hexdigest() != CUT_SHA256:
        raise SystemExit("cut text sha256 differs from the registered one")
    start = time.perf_counter()
    try:
        with scorer.Scorer(PROJECT_ROOT / info["path"], CONTEXT + 1, threads=s["threads"]) as sc:
            ids = sc.tokenize(data.decode("utf-8"), add_special=False)
            if len(ids) != N_WINDOWS * CONTEXT:
                raise SystemExit(f"{arm}: cut text gives {len(ids)} tokens, not {N_WINDOWS * CONTEXT}")
            ws = wikitext.windows(len(ids), CONTEXT, CONTEXT)
            bos = [sc.info["bos"]] if sc.info["add_bos"] else []
            windows = []
            for w in ws:
                lp, n, _ = sc.score(bos + ids[w.begin : w.end], len(bos) + w.score_from - w.begin)
                windows.append({"begin": w.begin, "end": w.end, "nll": -lp, "n": n})
    except (scorer.ScorerError, BrokenPipeError) as exc:
        if arm == "q6":
            untested("load", f"llama.cpp did not load the keep-0.75 file: {exc}")
        raise
    total, scored = sum(w["nll"] for w in windows), sum(w["n"] for w in windows)
    write(f"ppl_{arm}.json", {
        "model": info, "cut_sha256": CUT_SHA256, "n_tokens": len(ids),
        "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(), "bos_prepended": bool(bos),
        "n_windows": len(windows), "n_scored": scored, "total_nll": total, "ppl": wikitext.perplexity(total, scored),
        "windows": windows, "settings": s, "llama_cpp": {"tag": llamacpp.TAG, "commit": llamacpp.SHA},
        "wall_s": time.perf_counter() - start,
        "peak_rss_bytes": {"children": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                           "driver": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}})


def own() -> None:
    _check_disk()
    info, s = arm_file("q6"), settings()
    start = time.perf_counter()
    summary = tiers_run.own_eval(PROJECT_ROOT / info["path"], s, prompts.CATEGORIES, {}, OUT / "own_records.jsonl",
                                 WORK / "server_own.log")
    write("own.json", {"model": info, "summary": summary, "settings": s, "wall_s": time.perf_counter() - start,
                       "llama_cpp": {"tag": llamacpp.TAG, "commit": llamacpp.SHA},
                       "peak_rss_bytes": {"children": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                                          "driver": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}})


# ---- statistics --------------------------------------------------------------------------------------------------

def per_window(arm: str) -> tuple[list[float], dict]:
    d = json.loads((OUT / f"ppl_{arm}.json").read_text())
    ws = d["windows"]
    expect = [(i * CONTEXT, (i + 1) * CONTEXT, CONTEXT - 1) for i in range(N_WINDOWS)]
    if [(w["begin"], w["end"], w["n"]) for w in ws] != expect:
        raise SystemExit(f"{arm}: windows are not the registered 40")
    return [w["nll"] / w["n"] for w in ws], d


def primary(q6: list[float], e01: list[float]) -> dict:
    diffs = [c - o for o, c in zip(e01, q6)]
    n = len(diffs)
    mean = sum(diffs) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in diffs) / (n - 1))
    se = sd / math.sqrt(n)
    return {"n_windows": n, "mean_diff_q6_minus_e01": mean, "sd": sd, "se": se, "threshold": -2 * se,
            "met": mean < -2 * se, "per_window_diff": diffs}


def ppl_check(q6: list[float], bf16: list[float]) -> dict:
    iv = paired.window_interval(bf16, q6)
    v = "FAIL" if iv["lo"] > PPL_LIMIT else ("PASS" if iv["hi"] <= PPL_LIMIT else "INCONCLUSIVE")
    return {**iv, "ratio_point": math.exp(iv["mean_diff"]), "ratio_95": [math.exp(iv["lo"]), math.exp(iv["hi"])],
            "limit_ln": PPL_LIMIT, "verdict": v, "met": v == "PASS"}


def own_check() -> dict:
    def recs(path: str, cat: str, key: str) -> dict:
        return {r["id"]: bool(r["score"][key]) for r in map(json.loads, open(path)) if r["category"] == cat}

    out = {}
    for cat, (bp, key, floor) in OWN_REFERENCE.items():
        b, c = recs(str(PROJECT_ROOT / bp), cat, key), recs(str(OUT / "own_records.jsonl"), cat, key)
        if sorted(b) != sorted(c) or len(b) != 200:
            raise SystemExit(f"{cat}: items differ from the reference or n != 200")
        ids = sorted(b)
        t = paired.table([b[i] for i in ids], [c[i] for i in ids])
        lo, hi = paired.newcombe_paired(t)
        floor_ok = t.cand_k * 100 >= floor * t.n
        lo_above, hi_within = paired.newcombe_vs_margin(t, OWN_MARGIN)
        v = "FAIL" if (not floor_ok or lo_above) else ("PASS" if hi_within else "INCONCLUSIVE")
        out[cat] = {"orig_k": t.orig_k, "cand_k": t.cand_k, "n": t.n, "both": t.both, "orig_only": t.orig_only,
                    "cand_only": t.cand_only, "neither": t.neither, "drop_pp": 100 * float(t.drop),
                    "newcombe95_pp": [100 * lo, 100 * hi], "mcnemar_p": paired.mcnemar_exact(t), "floor_pct": floor,
                    "floor_met": floor_ok, "verdict": v, "met": v == "PASS"}
    return out


def stats() -> None:
    (q6, dq), (e01, de), (bf16, db) = per_window("q6"), per_window("e01"), per_window("bf16")
    if not dq["ids_sha256"] == de["ids_sha256"] == db["ids_sha256"]:
        raise SystemExit("the three arms tokenized the cut text differently")
    p, x, o = primary(q6, e01), ppl_check(q6, bf16), own_check()
    met = [p["met"], x["met"], *(c["met"] for c in o.values())]
    write("q6.json", {"primary": p, "ppl_vs_bf16": x, "own": o,
                      "ppl": {a: d["ppl"] for a, d in (("q6", dq), ("e01", de), ("bf16", db))},
                      "verdict": "PASS" if all(met) else "FAIL"})
    print(json.dumps({"primary_mean": p["mean_diff_q6_minus_e01"], "se": p["se"], "ppl": x["verdict"],
                      "own": {c: v["verdict"] for c, v in o.items()}, "verdict": "PASS" if all(met) else "FAIL"}))


def main() -> None:
    stage = sys.argv[1]
    if stage == "build":
        build()
    elif stage == "ppl":
        ppl(sys.argv[2])
    elif stage == "own":
        own()
    elif stage == "stats":
        stats()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
