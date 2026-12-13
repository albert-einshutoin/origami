"""One Phase 1 row in a fresh process: build a model variant, then measure it.

Two stages, each its own process so memory peaks are attributable to one row and one device:

    serve  (perf device, default mps/fp32): load time, memory, TTFT / decode speed, own 78q eval
    score  (cpu/fp32, as Phase 0's D15):    WikiText-2 PPL and the zero-shot lm-eval tasks

The variant is always built on CPU in fp32 from the pinned checkpoint (reduction math runs in
float64), then cast and moved to the stage's device. Memory "after build" is read after the
original weights it replaced are released, so it reflects the variant, not the build.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import torch

from origami import envinfo, memory
from origami.evals import runner
from origami.ffn import calib, gguf_weights
from origami.ffn.variants import Variant, apply_ffn, apply_maps, param_counts
from origami.modeling import DTYPES, Loaded, load, seed_all, sync
from origami.perf import bench_case
from origami.public import wikitext


def build(spec: str, device: str, dtype: str, layers: list[int], gram_dir: Path, ridge: float) -> tuple[Loaded, dict]:
    variant = Variant.parse(spec)
    start = time.perf_counter()
    base = load("cpu", "fp32")
    facts: dict = {"variant": variant.spec, "name": variant.name, "kind": variant.kind}
    if variant.kind == "ffn":
        grams, _, manifest = calib.load_grams(gram_dir, layers)
        facts["layers"] = layers
        facts["ridge"] = ridge
        facts["gram_sha256"] = manifest["sha256"]
        facts["per_layer"] = apply_ffn(base.model, variant, layers, grams, ridge)
        del grams
    elif variant.kind == "gguf":
        facts["gguf"] = gguf_weights.load_into(base.model, Path(variant.path))
    elif variant.kind == "maps":
        from safetensors.torch import load_file

        facts["layers"] = layers
        facts["maps_sha256"] = envinfo.sha256_file(Path(variant.path))
        facts["per_layer"] = apply_maps(base.model, layers, load_file(variant.path))
    facts["params"] = param_counts(base.model, layers)
    model = base.model.to(device=device, dtype=DTYPES[dtype])
    model.eval()
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    sync(device)
    facts["build_s"] = time.perf_counter() - start
    return Loaded(model, base.tokenizer, facts["build_s"], device, dtype), facts


def serve(loaded: Loaded, profile: dict) -> tuple[dict, list[dict]]:
    after = memory.MemorySnapshot.now()
    cases = [bench_case(loaded, p, profile["output_tokens"], profile["warmup"], profile["repeats"])
             for p in profile["prompt_tokens"]]
    out = {
        "device": loaded.device, "dtype": loaded.dtype,
        "rss_after_build_bytes": after.rss, "footprint_after_build_bytes": after.footprint,
        "perf": cases,
        # lifetime peaks include building the variant from the full fp32 checkpoint
        "peak_footprint_bytes": memory.lifetime_peak_footprint_bytes(),
        "peak_rss_bytes": memory.max_rss_bytes(),
        "load_avg_start": os.getloadavg(),
    }
    seed_all(profile["seed"])
    summary, records = runner.run(loaded, limit=profile["eval_limit"] or None, eval_set=profile.get("eval_set", "eval"))
    out["eval"] = summary
    return out, records


def score(loaded: Loaded, profile: dict, samples_dir: Path) -> dict:
    from origami.public.bench import run_harness

    t = time.perf_counter()
    wt = profile["wikitext"]
    ppl = wikitext.evaluate(loaded.model, loaded.tokenizer, wt["context"], wt["stride"], wt["max_windows"])
    ppl_s = time.perf_counter() - t
    t = time.perf_counter()
    tasks = run_harness(loaded, profile, samples_dir)
    return {"device": loaded.device, "dtype": loaded.dtype, "wikitext2": ppl, "tasks": tasks,
            "seconds": {"wikitext2": ppl_s, "lm_eval": time.perf_counter() - t}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("serve", "score", "score_full"), required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--layers", required=True, help="comma list of 0-based layers")
    parser.add_argument("--gram-dir", type=Path, required=True)
    parser.add_argument("--ridge", type=float, required=True)
    parser.add_argument("--profile-json", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extra", type=Path, help="serve: per-item eval outputs; score*: samples dir")
    args = parser.parse_args()
    profile = json.loads(args.profile_json)
    layers = [int(x) for x in args.layers.split(",")]
    seed_all(profile["seed"])
    loaded, facts = build(args.variant, profile["device"], profile["dtype"], layers, args.gram_dir, args.ridge)
    if args.stage == "serve":
        result, records = serve(loaded, profile)
        with open(args.extra, "w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    else:
        result = score(loaded, profile, args.extra)
    env = envinfo.collect()
    # earlier rows of the same sweep write into results/; the code state is what matters here
    env["git"] = envinfo.git_state(exclude="results")
    args.out.write_text(json.dumps({"build": facts, args.stage: result, "profile": profile, "env": env},
                                   ensure_ascii=False, indent=2),
                        encoding="utf-8")


if __name__ == "__main__":
    main()
