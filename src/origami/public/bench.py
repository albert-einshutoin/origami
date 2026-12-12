"""`origami-public-bench`: WikiText-2 PPL + zero-shot lm-eval tasks + JMMLU for Qwen3-0.6B."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import time
import tomllib
from pathlib import Path

from origami import envinfo
from origami.cli import _check_disk, _ensure_model
from origami.modeling import load, seed_all
from origami.paths import EXPERIMENTS_DIR, RESULTS_DIR, rel
from origami.public import harness, jmmlu, published, wikitext
from origami.public.pins import DATASET_REVISIONS, PINS

CONFIG = EXPERIMENTS_DIR / "public_bench.toml"
PACKAGES = ["lm-eval", "datasets", "accelerate"]
SEED = 0


def out_dir(quick: bool) -> Path:
    return RESULTS_DIR / "quick" / "public_bench" if quick else RESULTS_DIR / "public_bench"


def run_harness(loaded, profile: dict, samples_dir: Path) -> dict:
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager

    lm = HFLM(pretrained=loaded.model, tokenizer=loaded.tokenizer, batch_size=profile["batch_size"], softmax_dtype="float32")
    out = simple_evaluate(
        model=lm, tasks=harness.task_specs(profile["tasks"], TaskManager()), num_fewshot=harness.NUM_FEWSHOT,
        limit=profile["limit"] or None, log_samples=True, random_seed=SEED, numpy_random_seed=SEED,
        torch_random_seed=SEED, fewshot_random_seed=SEED, bootstrap_iters=100000,
    )
    rows = harness.summarize(out)
    samples_dir.mkdir(parents=True, exist_ok=True)
    for task, samples in out["samples"].items():
        lines = (json.dumps(r) for r in harness.sample_rows(samples))
        (samples_dir / f"{task}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        if task == jmmlu.TASK:
            rows[task]["macro"] = jmmlu.macro_accuracy(samples)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="subset profile; writes results/quick/public_bench/")
    args = parser.parse_args()
    _check_disk()
    name = "quick" if args.quick else "full"
    profile = tomllib.loads(CONFIG.read_text(encoding="utf-8"))[name]
    dest = out_dir(args.quick)
    dest.mkdir(parents=True, exist_ok=True)
    env = envinfo.collect()
    env["packages"].update({p: importlib.metadata.version(p) for p in PACKAGES})
    timings: dict[str, float] = {}
    start = time.perf_counter()
    _ensure_model()
    seed_all(SEED)
    loaded = load(profile["device"], profile["dtype"])
    t = time.perf_counter()
    wt = profile["wikitext"]
    ppl = wikitext.evaluate(loaded.model, loaded.tokenizer, wt["context"], wt["stride"], wt["max_windows"])
    timings["wikitext2 ppl"] = time.perf_counter() - t
    _check_disk()
    t = time.perf_counter()
    tasks = run_harness(loaded, profile, dest / "samples")
    timings["lm-eval tasks"] = time.perf_counter() - t
    timings["total"] = time.perf_counter() - start
    results = {
        "profile": name, "config_file": rel(CONFIG), "config_sha256": envinfo.sha256_file(CONFIG),
        "profile_settings": profile, "env": env, "dataset_revisions": DATASET_REVISIONS,
        "dataset_files": {repo: {str(c): {s: {"path": f.path, "sha256": f.sha256} for s, f in sp.items()}
                                 for c, sp in p.configs.items()} for repo, p in PINS.items()},
        "seed": SEED, "chat_template": False, "thinking": "n/a (log-likelihood scoring on raw text, no chat template)",
        "wikitext2": ppl, "tasks": tasks, "published": published.PUBLISHED, "wall_times_s": timings,
    }
    (dest / "public_bench.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (dest / "public_bench.md").write_text(published.render(results), encoding="utf-8")
    print(f"wrote {rel(dest / 'public_bench.md')} in {timings['total']:.0f} s")


if __name__ == "__main__":
    main()
