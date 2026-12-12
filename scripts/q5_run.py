"""Q5 (LS-1) arm C: the LS map refit on the LS-1 v3 fit part, judged exactly as registered in
``docs/experiment-log.md`` ("Q5. LS-1" and "Q5 pre-registration addendum"). One heavy job per invocation; every stage
writes one JSON under ``results/q5/``.

Usage:
  python scripts/q5_run.py tokcheck       # HF ids == llama-tok ids on both parts, or stop (owner pick E)
  python scripts/q5_run.py gram fit       # Gram over the fit part, 2,048-token windows, CPU fp32, seed 0
  python scripts/q5_run.py gram holdout   # same over the hold-out part
  python scripts/q5_run.py ridge          # index from the committed Gram, maps per ridge, pick by owner rule F
  python scripts/q5_run.py serve C        # own 78-item eval of arm C, torch row harness
  python scripts/q5_run.py score C        # PPL (CPU fp32, 40 windows) + public subset of arm C
  python scripts/q5_run.py serve A        # same-session re-score of arm A (owner pick G), descriptive
  python scripts/q5_run.py score A
  python scripts/q5_run.py stats          # verdict for arm C; arm A re-score vs its record, descriptive
"""

from __future__ import annotations

import json
import sys
import time
import tomllib
from pathlib import Path

import torch
from safetensors.torch import save_file

from origami import armi, envinfo
from origami.cli import _check_disk, _run
from origami.ffn import calib, q5, rawgram
from origami.ffn.diagnose import ffn_weights
from origami.ffn.variants import _index_digest
from origami.modeling import model_dir
from origami.paths import ARTIFACTS_DIR, EXPERIMENTS_DIR, PROJECT_ROOT, rel

OUT = PROJECT_ROOT / "results" / "q5"
WORK = PROJECT_ROOT / ".cache" / "q5"
MAPS = WORK / "armC_maps.safetensors"

# Registered inputs.
PARTS = {
    "fit": (PROJECT_ROOT / ".cache" / "ls1" / "mix_v3" / "ls1_fit.txt",
            "d1aeb392246f2d5d478f0a64a44f7570339cfd3086f99f903c9ba3091863316f"),
    "holdout": (PROJECT_ROOT / ".cache" / "ls1" / "mix_v3" / "ls1_holdout.txt",
                "b5277576886d2f4c988b1664c28dd7c4285f69833b304f34bf2bc8b4fd9330f0"),
}
TOK_GGUF = (ARTIFACTS_DIR / "e01" / "qwen3-0.6b-bf16.gguf",
            "b3314af73afc08afe683ff7772c536df84aa2970ab4ed0202976652151cf6bac")
GRAM = ARTIFACTS_DIR / "ffn" / "gram"  # committed Gram: index selection only
GRAM_SHA256 = "69c014b79eeccfaebf91e69f366a71bcb1d4799f617f2bc7a1333d5a526d4b1d"
INDEX_DIGESTS = {12: "392e6e259a58bf3e", 13: "015b75f83436cce2", 14: "9fb61f1160d7000a", 15: "240835f6c7b6f053"}
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
GRAM_DEVICE, GRAM_DTYPE, GRAM_SEED = "cpu", "fp32", 0  # owner pick E
ARM_A_RECORD = {"ppl": 20.76196367696757, "own": 35}
ARMS = {"C": f"maps:{rel(MAPS)}", "A": "ffn:activation:none:0.5"}


def write(name: str, data: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def check(path: Path, sha: str) -> dict:
    got = envinfo.sha256_file(path)
    if got != sha:
        raise SystemExit(f"{rel(path)}: sha256 {got} != registered {sha}")
    return {"path": rel(path), "bytes": path.stat().st_size, "sha256": got}


def hf_tokenizer():
    from transformers import AutoTokenizer

    path = model_dir(offline=True)
    if MODEL_REVISION not in str(path):
        raise SystemExit(f"model snapshot {path.name} is not the pinned revision {MODEL_REVISION}")
    return AutoTokenizer.from_pretrained(path)


def tokcheck() -> None:
    from q3_eval import Tok

    tok_file = check(*TOK_GGUF)
    hf, llama = hf_tokenizer(), Tok(TOK_GGUF[0])
    rec = {"tokenizer_gguf": tok_file, "model_revision": MODEL_REVISION, "parts": {}}
    try:
        for part, (path, sha) in PARTS.items():
            text_file = check(path, sha)
            text = path.read_text(encoding="utf-8")
            a, b = rawgram.hf_ids(hf, text), llama.tokenize(text, parse_special=False)
            diff = rawgram.first_difference(a, b)
            rec["parts"][part] = {"text": text_file, "hf_tokens": len(a), "llama_tokens": len(b),
                                  "first_difference": diff, "ids_sha256": rawgram.ids_sha256(a) if diff is None else None}
    finally:
        llama.close()
    rec["equal"] = all(p["first_difference"] is None for p in rec["parts"].values())
    write("tokcheck.json", rec)
    if not rec["equal"]:
        raise SystemExit("HF and llama-tok ids differ: stop (owner pick E)")


def gram(part: str) -> None:
    _check_disk()
    tc = read("tokcheck.json")
    if not tc["equal"]:
        raise SystemExit("tokenizer check did not pass")
    path, sha = PARTS[part]
    check(path, sha)
    ids = rawgram.hf_ids(hf_tokenizer(), path.read_text(encoding="utf-8"))
    if rawgram.ids_sha256(ids) != tc["parts"][part]["ids_sha256"]:
        raise SystemExit("ids differ from the ones the tokenizer check compared")
    manifest = rawgram.collect(ids, sha, list(q5.LAYERS), GRAM_DEVICE, GRAM_DTYPE, GRAM_SEED, WORK / f"gram_{part}")
    write(f"gram_{part}.json", {**manifest, "dir": rel(WORK / f"gram_{part}")})


def ridge() -> None:
    _check_disk()
    layers = list(q5.LAYERS)
    check(GRAM / calib.FILE, GRAM_SHA256)
    g_select, _, _ = calib.load_grams(GRAM, layers)
    g_fit, m_fit = rawgram.load_grams(WORK / "gram_fit", layers)
    g_hold, m_hold = rawgram.load_grams(WORK / "gram_holdout", layers)
    for part, m in (("fit", m_fit), ("holdout", m_hold)):
        if m["text_sha256"] != PARTS[part][1] or m["sha256"] != read(f"gram_{part}.json")["sha256"]:
            raise SystemExit(f"{part} Gram does not match its registered text or recorded hash")
    start = time.perf_counter()
    out = q5.fit(ffn_weights(layers), g_select, g_fit, g_hold)
    digests = {i: _index_digest(out["index"][i]) for i in layers}
    if digests != INDEX_DIGESTS:
        raise SystemExit(f"index digests {digests} differ from the registered {INDEX_DIGESTS}")
    tensors = {}
    for i in layers:
        tensors[f"{rawgram.key(i)}.index"] = out["index"][i].to(dtype=torch.int64).contiguous()
        tensors[f"{rawgram.key(i)}.down"] = out["maps"][i].contiguous()
    WORK.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(MAPS))
    write("ridge.json", {"grid": list(q5.RIDGE_GRID), "rule": "lowest mean held-out error over layers 12-15; "
                         "an exact tie goes to the larger ridge (owner pick F)", "table": out["table"],
                         "ridge": out["ridge"], "ratios": {str(r["layer"]): r["ratio"] for r in out["at_ridge"]},
                         "index_digests": {str(i): d for i, d in digests.items()},
                         "maps": {"path": rel(MAPS), "sha256": envinfo.sha256_file(MAPS)},
                         "gram_select_sha256": GRAM_SHA256, "seconds": time.perf_counter() - start})


def full_profile() -> dict:
    return tomllib.loads((EXPERIMENTS_DIR / "ffn_sweep.toml").read_text(encoding="utf-8"))["full"]


def row(stage: str, arm: str) -> None:
    _check_disk()
    if arm == "C":
        check(MAPS, read("ridge.json")["maps"]["sha256"])
    full = full_profile()
    tmp = OUT / f"{stage}_{arm}.tmp"
    extra = OUT / (f"{arm}.eval_outputs.jsonl" if stage == "serve" else f"{arm}.samples")
    OUT.mkdir(parents=True, exist_ok=True)
    seconds = _run(["-m", "origami.ffn.row", "--stage", stage, "--variant", ARMS[arm],
                    "--layers", ",".join(map(str, q5.LAYERS)), "--gram-dir", str(GRAM),
                    "--ridge", repr(full["ridge"]), "--profile-json", json.dumps(full[stage]),
                    "--out", str(tmp), "--extra", str(extra)])
    tmp.rename(OUT / f"{stage}_{arm}.json")
    print(f"{stage} {arm}: {seconds:.0f} s")


def stats() -> None:
    r = read("ridge.json")
    res = {}
    for arm in ARMS:
        records = [json.loads(x) for x in (OUT / f"{arm}.eval_outputs.jsonl").read_text(encoding="utf-8").splitlines()]
        res[arm] = {"ppl": read(f"score_{arm}.json")["score"]["wikitext2"]["ppl"], "own": armi.own_count(records),
                    "tool_calls": armi.tool_calls(records, armi.expected_calls())}
    ratios = {int(layer): ratio for layer, ratio in r["ratios"].items()}
    v = q5.verdict(res["C"]["ppl"], res["C"]["own"], ratios)  # raises unless exactly layers 12-15, all finite
    rec = {"arm_C": res["C"], "ridge": r["ridge"], "ratios": r["ratios"], "verdict": v,
           "rule": {"pass": f"ppl <= {q5.PPL_PASS} and own >= {q5.OWN_PASS} and every ratio <= {q5.RATIO_PASS}",
                    "fail": f"ppl > {q5.PPL_FAIL} or own < {q5.OWN_FAIL}"},
           "arm_A_rescore": {**res["A"], "record": ARM_A_RECORD, "descriptive_only": True}}
    write("q5.json", rec)
    print(json.dumps({"C": res["C"], "verdict": v, "A": res["A"]}))


def main() -> None:
    a = sys.argv[1:]
    if a == ["tokcheck"]:
        tokcheck()
    elif len(a) == 2 and a[0] == "gram" and a[1] in PARTS:
        gram(a[1])
    elif a == ["ridge"]:
        ridge()
    elif len(a) == 2 and a[0] in ("serve", "score") and a[1] in ARMS:
        row(a[0], a[1])
    elif a == ["stats"]:
        stats()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
