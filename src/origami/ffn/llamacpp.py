"""`origami-e01`: E01 native numbers in llama.cpp (pinned b13151): Q4_K_M vs BF16 GGUF.

Steps (each skipped when its output exists):
  1. build llama.cpp (``scripts/build_llamacpp.sh``)
  2. convert the pinned HF snapshot to a BF16 GGUF, then ``llama-quantize`` it to Q4_K_M
  3. ``llama-bench`` (prompt 128/512, 128 generated tokens, 5 repeats) on Metal (all layers
     offloaded) and on CPU (no offload), each wrapped in ``/usr/bin/time -l`` for max RSS and
     peak memory footprint
  4. ``llama-perplexity`` on the same WikiText-2 test text (context 2048, first N chunks) as a
     cross-check of the Q4/BF16 PPL ratio against the torch (dequantized) rows. llama.cpp
     scores only the second half of each chunk, so its absolute PPL is not the harness's.

BF16 GGUF is E00 inside the same runtime, so the Q4_K_M speed/memory ratio is like-for-like.
Writes ``results/ffn/e01/e01.{json,md}`` (``--quick``: results/quick/ffn/e01/).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from origami import envinfo
from origami.cli import _check_disk, _ensure_model
from origami.modeling import model_dir
from origami.paths import ARTIFACTS_DIR, PROJECT_ROOT, RESULTS_DIR, rel

TAG, SHA = "b13151", "f7c9e791ea1695e3c3ae5912e387d707d37284d3"
LLAMA = PROJECT_ROOT / ".cache" / "llama.cpp"
BIN = LLAMA / "build" / "bin"
GGUF_DIR = ARTIFACTS_DIR / "e01"
BF16 = GGUF_DIR / "qwen3-0.6b-bf16.gguf"
Q4 = GGUF_DIR / "qwen3-0.6b-q4_k_m.gguf"
QUANT_TYPE = "Q4_K_M"
SENTENCEPIECE = "sentencepiece==0.2.1"  # the converter imports it even for BPE vocabularies
BACKENDS = {"metal": 99, "cpu": 0}
TIME_FIELDS = {"maximum resident set size": "max_rss_bytes", "peak memory footprint": "peak_footprint_bytes"}


def _env() -> dict:
    return {**os.environ, "HF_HUB_OFFLINE": "1"}


def build_tools() -> None:
    subprocess.run(["bash", str(PROJECT_ROOT / "scripts" / "build_llamacpp.sh"), str(LLAMA)], check=True, cwd=PROJECT_ROOT)


def make_ggufs() -> dict[str, float]:
    t: dict[str, float] = {}
    GGUF_DIR.mkdir(parents=True, exist_ok=True)
    if not BF16.exists():
        start = time.perf_counter()
        env = {**_env(), "PYTHONPATH": str(LLAMA / "gguf-py")}
        subprocess.run(["uv", "run", "--with", SENTENCEPIECE, "python", str(LLAMA / "convert_hf_to_gguf.py"),
                        str(model_dir()), "--outtype", "bf16", "--outfile", str(BF16)], check=True, env=env, cwd=PROJECT_ROOT)
        t["convert_bf16"] = time.perf_counter() - start
    if not Q4.exists():
        start = time.perf_counter()
        subprocess.run([str(BIN / "llama-quantize"), str(BF16), str(Q4), QUANT_TYPE], check=True, capture_output=True)
        t["quantize_q4_k_m"] = time.perf_counter() - start
    return t


def parse_time_l(stderr: str) -> dict[str, int]:
    """Memory lines of macOS ``/usr/bin/time -l`` (bytes)."""
    out = {}
    for line in stderr.splitlines():
        m = re.match(r"\s*(\d+)\s+(.+?)\s*$", line)
        if m and m.group(2) in TIME_FIELDS:
            out[TIME_FIELDS[m.group(2)]] = int(m.group(1))
    return out


def bench(model: Path, ngl: int, prompts: list[int], gen: int, reps: int, threads: int) -> dict:
    cmd = ["/usr/bin/time", "-l", str(BIN / "llama-bench"), "-m", str(model), "-p", ",".join(map(str, prompts)),
           "-n", str(gen), "-r", str(reps), "-ngl", str(ngl), "-t", str(threads), "-o", "json"]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    tests = json.loads(proc.stdout)
    keep = ("n_prompt", "n_gen", "avg_ts", "stddev_ts", "samples_ts", "model_size", "model_n_params", "n_gpu_layers",
            "n_threads", "backends", "build_commit", "type_k", "flash_attn")
    return {"tests": [{k: t.get(k) for k in keep} for t in tests], "process": parse_time_l(proc.stderr),
            "cmd": " ".join(cmd[2:]).replace(str(PROJECT_ROOT) + "/", "")}


def perplexity(model: Path, text_file: Path, ctx: int, chunks: int, ngl: int) -> dict:
    proc = subprocess.run([str(BIN / "llama-perplexity"), "-m", str(model), "-f", str(text_file), "-c", str(ctx),
                           "--chunks", str(chunks), "-ngl", str(ngl)], check=True, capture_output=True, text=True)
    m = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", proc.stdout + proc.stderr)
    if not m:
        raise RuntimeError("llama-perplexity printed no final estimate")
    return {"ppl": float(m.group(1)), "stderr": float(m.group(2)), "ctx": ctx, "chunks": chunks, "ngl": ngl}


def render(res: dict) -> str:
    lines = ["# E01: Q4_K_M vs BF16 in llama.cpp " + res["llama_cpp"]["tag"], "",
             f"Machine: {res['env']['machine']}, macOS {res['env']['macos']}. llama-bench, "
             f"{res['settings']['repetitions']} repetitions; t/s = mean ± stdev. Memory from `/usr/bin/time -l` "
             "over the whole llama-bench process (all its tests).", "",
             "| format | file MB | backend | " + " | ".join(f"pp{p} t/s" for p in res["settings"]["prompts"])
             + f" | tg{res['settings']['gen']} t/s | max RSS MB | peak footprint MB |",
             "|---|---:|---|" + "---:|" * (len(res["settings"]["prompts"]) + 3)]
    for fmt, r in res["formats"].items():
        for backend, b in r["bench"].items():
            ts = {(t["n_prompt"], t["n_gen"]): f"{t['avg_ts']:.1f} ± {t['stddev_ts']:.1f}" for t in b["tests"]}
            cells = [ts.get((p, 0), "—") for p in res["settings"]["prompts"]] + [ts.get((0, res["settings"]["gen"]), "—")]
            lines.append(f"| {fmt} | {r['bytes'] / 1e6:.0f} | {backend} | " + " | ".join(cells) + " | "
                         f"{b['process'].get('max_rss_bytes', 0) / 1e6:.0f} | "
                         f"{b['process'].get('peak_footprint_bytes', 0) / 1e6:.0f} |")
    if all("perplexity" in r for r in res["formats"].values()):
        p = {f: r["perplexity"] for f, r in res["formats"].items()}
        lines += ["", f"llama-perplexity, WikiText-2 test, ctx {p['bf16']['ctx']}, first {p['bf16']['chunks']} chunks: "
                  f"BF16 {p['bf16']['ppl']:.3f}, Q4_K_M {p['q4_k_m']['ppl']:.3f} "
                  f"(ratio {p['q4_k_m']['ppl'] / p['bf16']['ppl']:.4f})."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--threads", type=int, default=4, help="llama-bench CPU threads (llama.cpp default)")
    args = parser.parse_args()
    _check_disk()
    _ensure_model()
    quick = args.quick
    dest = (RESULTS_DIR / "quick" / "ffn" / "e01") if quick else (RESULTS_DIR / "ffn" / "e01")
    dest.mkdir(parents=True, exist_ok=True)
    settings = {"prompts": [128] if quick else [128, 512], "gen": 16 if quick else 128,
                "repetitions": 2 if quick else 5, "threads": args.threads,
                "ppl_ctx": 2048, "ppl_chunks": 2 if quick else 40}
    start = time.perf_counter()
    build_tools()
    timings = make_ggufs()
    from origami.public import wikitext

    text_file = PROJECT_ROOT / ".cache" / "e01_wikitext2_test.txt"
    text_file.write_text(wikitext.load_text(), encoding="utf-8")
    formats = {}
    for fmt, path in (("bf16", BF16), ("q4_k_m", Q4)):
        r = {"file": rel(path), "bytes": path.stat().st_size, "sha256": envinfo.sha256_file(path), "bench": {}}
        for backend, ngl in BACKENDS.items():
            print(f"[llama-bench] {fmt} {backend}", flush=True)
            t = time.perf_counter()
            r["bench"][backend] = bench(path, ngl, settings["prompts"], settings["gen"], settings["repetitions"],
                                        args.threads)
            timings[f"bench {fmt} {backend}"] = time.perf_counter() - t
        print(f"[llama-perplexity] {fmt}", flush=True)
        t = time.perf_counter()
        r["perplexity"] = perplexity(path, text_file, settings["ppl_ctx"], settings["ppl_chunks"], BACKENDS["metal"])
        timings[f"perplexity {fmt}"] = time.perf_counter() - t
        formats[fmt] = r
    timings["total"] = time.perf_counter() - start
    res = {"llama_cpp": {"tag": TAG, "commit": SHA, "repo": "https://github.com/ggml-org/llama.cpp"},
           "quant_type": QUANT_TYPE, "settings": settings, "formats": formats, "env": {**envinfo.collect(), "git": envinfo.git_state(exclude="results")},
           "text_sha256": envinfo.sha256_file(text_file), "wall_times_s": timings}
    (dest / "e01.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (dest / "e01.md").write_text(render(res), encoding="utf-8")
    print(f"wrote {rel(dest / 'e01.md')} in {timings['total']:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
