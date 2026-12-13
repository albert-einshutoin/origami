"""R14 kill test: layer 13 runs with layer 12's weights in pretrained Qwen3-0.6B, no training.

Registered in ``docs/experiment-log.md`` ("R14 kill test pre-registration"). PASS if PPL_tied / PPL_original
<= 1.25 on the Phase 1 WikiText-2 profile (cpu/fp32, first 40 windows of 2048), with PPL_original the committed
``results/ffn/rows/orig.score.json``. Run as ``python -m origami.r14``; writes ``results/r14/r14.json``.

Step 1, loop vs skip (``docs/experiment-log.md``, "R14 step 1 pre-registration: loop vs skip"): layer 13 removed
(27 layers), paired per window against the saved tied run. Run as ``python -m origami.r14 skip``; writes
``results/r14/skip.json`` and never rewrites ``r14.json``.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import psutil
import torch
from torch import nn

from origami import envinfo, memory
from origami.modeling import load
from origami.paired import window_interval
from origami.paths import RESULTS_DIR, rel
from origami.public import wikitext

SRC, DST = 12, 13
BAR = 1.25
NORMS = ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm")
CONTEXT, WINDOWS = 2048, 40

BASELINE = RESULTS_DIR / "ffn" / "rows" / "orig.score.json"
BASELINE_SHA256 = "465174e3bbdee2e07b052673c304b7a29a89aff1e7c108002220ec21da781fc4"
BASELINE_TOTAL_NLL = 243411.19482421875
BASELINE_SCORED = 81880
REPRO_RTOL = 1e-6
OUT = RESULTS_DIR / "r14" / "r14.json"

# Step 1 (loop vs skip). The saved R14 record is pinned so the reused tied windows are the ones registered.
SKIP = 13
R14_SHA256 = "5b45e301d35bb379ffc46945bf751fdc854d7ef95bf13fa92572a99dcf65ede5"
SKIP_OUT = RESULTS_DIR / "r14" / "skip.json"
ENV_KEYS = ("torch", "transformers")
# Registered structure of the real model (pre-registration, "Skip model"): checked before the skip pass is scored.
LAYERS_ORIGINAL, LAYERS_SKIP = 28, 27
PARAMS_ORIGINAL, PARAMS_SKIP = 596_049_920, 580_318_976

# Other ORIGAMI jobs that use the model, the memory or the timing budget (pre-registration, "Machine check").
COMPETING = ("llama-server", "llama-bench", "llama-perplexity", "origami", "lm_eval", "scripts/")


def tie_layer(model, src: int, dst: int, keep_own: tuple[str, ...] = ()) -> list[str]:
    """Make decoder layer ``dst`` use layer ``src``'s parameter tensors (the same objects), except the modules
    named in ``keep_own``. ``dst`` keeps its place in the stack and its own ``layer_idx`` (KV-cache slot)."""
    layers = model.model.layers
    s, d = layers[src], layers[dst]
    src_names = [n for n, _ in s.named_parameters()]
    if src_names != [n for n, _ in d.named_parameters()]:
        raise ValueError(f"layers {src} and {dst} hold different parameter names")
    tied = []
    for name, param in s.named_parameters():
        owner, attr = name.rsplit(".", 1)
        if owner in keep_own:
            continue
        setattr(d.get_submodule(owner), attr, param)
        tied.append(name)
    shared = dict(d.named_parameters(remove_duplicate=False))
    for name in tied:
        if shared[name] is not s.get_parameter(name):
            raise AssertionError(f"layer {dst} {name} is not layer {src}'s tensor")
    return tied


def skip_layer(model, drop: int) -> None:
    """Remove decoder layer ``drop`` whole. Later layers move down one KV-cache slot so the cache stays contiguous,
    and the config the forward pass reads (``num_hidden_layers``, per-layer ``layer_types``) shrinks with it."""
    layers = model.model.layers
    if not 0 <= drop < len(layers):
        raise ValueError(f"no layer {drop} in a {len(layers)}-layer model")
    expected = {id(p) for p in model.parameters()} - {id(p) for p in layers[drop].parameters()}
    kept = [layer for i, layer in enumerate(layers) if i != drop]
    model.model.layers = nn.ModuleList(kept)
    for i, layer in enumerate(kept):
        layer.self_attn.layer_idx = i
    config = model.config
    config.num_hidden_layers = len(kept)
    config.layer_types = [t for i, t in enumerate(config.layer_types) if i != drop]
    if model.model.config is not config or len(config.layer_types) != len(kept):
        raise AssertionError("model config not updated consistently")
    if [layer.self_attn.layer_idx for layer in model.model.layers] != list(range(len(kept))):
        raise AssertionError("KV-cache slots are not contiguous")
    if {id(p) for p in model.parameters()} != expected:
        raise AssertionError("remaining parameters are not the loaded tensors")


def unique_params(model) -> int:
    return sum(p.numel() for p in model.parameters())  # parameters() skips repeated tensor objects


def mean_nll(run: dict) -> list[float]:
    return [w["nll"] / w["n"] for w in run["windows"]]


def ratio(total_nll: float, n_scored: int = BASELINE_SCORED, base_total: float = BASELINE_TOTAL_NLL) -> float:
    return math.exp((total_nll - base_total) / n_scored)


def verdict(r: float) -> str:
    return "PASS" if r <= BAR else "FAIL"


def compare(orig: dict, cand: dict) -> dict:
    """Point ratio against the committed baseline plus the paired window interval against the re-run original."""
    if [(w["begin"], w["n"]) for w in orig["windows"]] != [(w["begin"], w["n"]) for w in cand["windows"]]:
        raise ValueError("the two runs scored different windows")
    if cand["n_scored"] != BASELINE_SCORED:
        raise ValueError(f"expected {BASELINE_SCORED} scored tokens, got {cand['n_scored']}")
    iv = window_interval(mean_nll(orig), mean_nll(cand))
    r = ratio(cand["total_nll"])
    return {"ppl": cand["ppl"], "total_nll": cand["total_nll"], "ratio": r, "verdict": verdict(r),
            "interval_nats": iv, "interval_ratio": [math.exp(iv["lo"]), math.exp(iv["hi"])],
            "interval_contains_bar": math.exp(iv["lo"]) <= BAR <= math.exp(iv["hi"])}


def describe(orig: dict, cand: dict, primary_verdict: str) -> dict:
    """A descriptive control: the numbers of ``compare`` without a verdict (pre-registration: "no verdict"), plus
    whether its point ratio lands on the other side of the bar from the primary."""
    out = {k: v for k, v in compare(orig, cand).items() if k != "verdict"}
    out["other_side_of_bar"] = (out["ratio"] <= BAR) != (primary_verdict == "PASS")
    return out


def skip_verdict(iv: dict) -> str:
    """Bar on tied minus skip per token: the whole 95 % interval below 0 means the loop beats the skip."""
    if iv["hi"] < 0:
        return "PASS"
    if iv["lo"] > 0:
        return "FAIL"
    return "INCONCLUSIVE"


def loop_vs_skip(tied: dict, skip: dict) -> dict:
    """Paired per-window interval of NLL_tied - NLL_skip per token (``window_interval`` returns cand - orig)."""
    if [(w["begin"], w["end"], w["n"]) for w in tied["windows"]] != \
            [(w["begin"], w["end"], w["n"]) for w in skip["windows"]]:
        raise ValueError("the tied and skip runs scored different windows")
    if skip["n_scored"] != BASELINE_SCORED or len(skip["windows"]) != WINDOWS:
        raise ValueError(f"expected {WINDOWS} windows and {BASELINE_SCORED} scored tokens")
    if not all(math.isfinite(w["nll"]) for w in tied["windows"] + skip["windows"]):
        raise ValueError("a window NLL is not finite; the interval would be undefined")
    iv = window_interval(mean_nll(skip), mean_nll(tied))
    if not all(math.isfinite(iv[k]) for k in ("mean_diff", "sd", "lo", "hi")):
        raise ValueError(f"interval is not finite: {iv}")
    return {"statistic": "NLL_tied - NLL_skip per token", "interval_nats": iv,
            "mean_ratio": math.exp(iv["mean_diff"]), "verdict": skip_verdict(iv)}


def describe_skip(orig: dict, skip: dict) -> dict:
    """Skip against the original, descriptive only: not judged against R14's 1.25x bar."""
    return {k: v for k, v in compare(orig, skip).items() if k not in ("verdict", "interval_contains_bar")}


def window_mismatches(saved: list[dict], new: list[dict], rtol: float = REPRO_RTOL) -> list[dict]:
    """Windows of ``new`` that do not reproduce ``saved`` (compared over ``new``'s length). A non-finite NLL on
    either side is a mismatch: NaN compares false against any tolerance and would otherwise pass."""
    if len(new) > len(saved):
        raise ValueError("more new windows than saved ones")
    bad = []
    for i, (s, n) in enumerate(zip(saved, new)):
        same_window = (s["begin"], s["end"], s["n"]) == (n["begin"], n["end"], n["n"])
        finite = math.isfinite(s["nll"]) and math.isfinite(n["nll"])
        if not same_window or not finite or abs(n["nll"] - s["nll"]) > rtol * abs(s["nll"]):
            bad.append({"window": i, "saved": s, "new": n})
    return bad


def env_mismatches(saved_env: dict, current_env: dict) -> list[str]:
    bad = [f"{k}: saved {saved_env['packages'].get(k)} now {current_env['packages'].get(k)}"
           for k in ENV_KEYS if saved_env["packages"].get(k) != current_env["packages"].get(k)]
    if saved_env.get("model_revision") != current_env.get("model_revision"):
        bad.append(f"model_revision: saved {saved_env.get('model_revision')} now {current_env.get('model_revision')}")
    return bad


def structure_check(layers_before: int, params_before: int, layer_idx_after: list[int], params_after: int) -> dict:
    """The registered layer and unique-parameter counts, before and after layer 13 is removed."""
    mismatches = []
    if layers_before != LAYERS_ORIGINAL:
        mismatches.append(f"original has {layers_before} layers, registered {LAYERS_ORIGINAL}")
    if params_before != PARAMS_ORIGINAL:
        mismatches.append(f"original has {params_before} unique params, registered {PARAMS_ORIGINAL}")
    if len(layer_idx_after) != LAYERS_SKIP:
        mismatches.append(f"skip has {len(layer_idx_after)} layers, registered {LAYERS_SKIP}")
    contiguous = layer_idx_after == list(range(LAYERS_SKIP))
    if not contiguous:
        mismatches.append(f"skip layer_idx {layer_idx_after}, registered 0..{LAYERS_SKIP - 1}")
    if params_after != PARAMS_SKIP:
        mismatches.append(f"skip has {params_after} unique params, registered {PARAMS_SKIP}")
    return {"layers": {"original": layers_before, "skip": len(layer_idx_after)},
            "layer_idx_contiguous": contiguous,
            "unique_params": {"original": params_before, "skip": params_after,
                              "dropped": params_before - params_after},
            "mismatches": mismatches}


def json_safe(obj):
    """Non-finite floats as strings, so a failed run's diagnostics stay standard JSON."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return repr(obj)
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [json_safe(v) for v in obj]
    return obj


def reproduces(total_nll: float) -> bool:
    return abs(total_nll - BASELINE_TOTAL_NLL) <= REPRO_RTOL * BASELINE_TOTAL_NLL


def competing_jobs() -> list[str]:
    me = os.getpid()
    found = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        if p.info["pid"] in (me, os.getppid()):
            continue
        cmd = " ".join(p.info["cmdline"] or [])
        name = p.info["name"] or ""
        if name.startswith("llama-") or ("python" in name.lower() and any(k in cmd for k in COMPETING)):
            found.append(f"{p.info['pid']} {name} {cmd[:120]}")
    return found


def _ppl(model, tokenizer, windows: int = WINDOWS) -> tuple[dict, float]:
    t = time.perf_counter()
    out = wikitext.evaluate(model, tokenizer, CONTEXT, CONTEXT, windows, per_window=True)
    return out, time.perf_counter() - t


def main() -> None:
    jobs = competing_jobs()
    if jobs:
        raise SystemExit("another ORIGAMI job is running; not starting:\n" + "\n".join(jobs))
    if hashlib.sha256(BASELINE.read_bytes()).hexdigest() != BASELINE_SHA256:
        raise SystemExit(f"{rel(BASELINE)} does not match its pinned sha256")
    base = json.loads(BASELINE.read_text())["score"]["wikitext2"]
    if base["total_nll"] != BASELINE_TOTAL_NLL or base["n_windows"] != WINDOWS:
        raise SystemExit("baseline file does not hold the registered total")

    start = time.perf_counter()
    torch.manual_seed(0)
    loaded = load("cpu", "fp32")
    params_before = unique_params(loaded.model)
    orig, orig_s = _ppl(loaded.model, loaded.tokenizer)
    print(f"original re-run: PPL {orig['ppl']:.6f}, total {orig['total_nll']!r}, {orig_s:.1f} s", flush=True)
    if not reproduces(orig["total_nll"]):
        raise SystemExit(f"re-run total {orig['total_nll']!r} does not reproduce {BASELINE_TOTAL_NLL!r}; no verdict")

    tied_names = tie_layer(loaded.model, SRC, DST)
    params_tied = unique_params(loaded.model)
    tied, tied_s = _ppl(loaded.model, loaded.tokenizer)
    print(f"tied: PPL {tied['ppl']:.6f}, {tied_s:.1f} s", flush=True)
    del loaded
    gc.collect()

    loaded = load("cpu", "fp32")
    variant_names = tie_layer(loaded.model, SRC, DST, keep_own=NORMS)
    params_variant = unique_params(loaded.model)
    variant, variant_s = _ppl(loaded.model, loaded.tokenizer)
    print(f"norms untied: PPL {variant['ppl']:.6f}, {variant_s:.1f} s", flush=True)

    primary = compare(orig, tied)
    descriptive = describe(orig, variant, primary["verdict"])
    record = {
        "test": "R14", "src_layer": SRC, "dst_layer": DST, "bar": BAR, "device": "cpu", "dtype": "fp32",
        "baseline": {"file": rel(BASELINE), "sha256": BASELINE_SHA256, "total_nll": BASELINE_TOTAL_NLL,
                     "n_scored": BASELINE_SCORED, "ppl": base["ppl"]},
        "original_rerun": orig, "tied": tied, "norms_untied": variant,
        "tied_tensors": tied_names, "variant_tied_tensors": variant_names,
        "unique_params": {"original": params_before, "tied": params_tied, "norms_untied": params_variant},
        "primary": primary, "descriptive_norms_untied": descriptive,
        "verdict": primary["verdict"],
        "seconds": {"original": orig_s, "tied": tied_s, "norms_untied": variant_s,
                    "total": time.perf_counter() - start},
        "peak_rss_bytes": memory.max_rss_bytes(),
        "peak_footprint_bytes": memory.lifetime_peak_footprint_bytes(),
        "env": envinfo.collect(),
    }
    for run in (record["original_rerun"], record["tied"], record["norms_untied"]):
        run.pop("files", None)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: record[k] for k in ("primary", "descriptive_norms_untied", "verdict", "seconds",
                                             "peak_rss_bytes", "peak_footprint_bytes", "unique_params")},
                     indent=1, default=str))


def _write_skip(record: dict) -> None:
    record["peak_rss_bytes"] = memory.max_rss_bytes()
    record["peak_footprint_bytes"] = memory.lifetime_peak_footprint_bytes()
    SKIP_OUT.parent.mkdir(parents=True, exist_ok=True)
    SKIP_OUT.write_text(json.dumps(json_safe(record), indent=1, allow_nan=False) + "\n")


def _stop(record: dict, message: str) -> None:
    record["verdict"] = None
    _write_skip(record)
    raise SystemExit(message)


def main_skip() -> None:
    """Step 1 in the registered order: original on all windows, then the tied model on window 0 (fresh load), then,
    only if both reproduce and the registered structure holds, the skip pass on the original's load."""
    jobs = competing_jobs()
    if jobs:
        raise SystemExit("another ORIGAMI job is running; not starting:\n" + "\n".join(jobs))
    raw = OUT.read_bytes()  # hash and parse the same bytes
    if hashlib.sha256(raw).hexdigest() != R14_SHA256:
        raise SystemExit(f"{rel(OUT)} does not match its pinned sha256")
    saved = json.loads(raw)
    env = envinfo.collect()
    bad_env = env_mismatches(saved["env"], env)
    if bad_env:
        raise SystemExit("environment differs from the R14 run; no verdict:\n" + "\n".join(bad_env))

    start = time.perf_counter()
    torch.manual_seed(0)
    record = {"test": "R14 step 1, loop vs skip", "skip_layer": SKIP, "tied_src_layer": SRC, "device": "cpu",
              "dtype": "fp32", "r14_record": {"file": rel(OUT), "sha256": R14_SHA256}, "rtol": REPRO_RTOL,
              "env": env}

    # (1) original, all 40 windows; this load is kept for the skip pass.
    loaded = load("cpu", "fp32")
    layers_before = len(loaded.model.model.layers)
    params_before = unique_params(loaded.model)
    orig, orig_s = _ppl(loaded.model, loaded.tokenizer)
    # (2) tied, first window, on a fresh load that is freed before the skip pass.
    tied_load = load("cpu", "fp32")
    tie_layer(tied_load.model, SRC, DST)
    tied_check, tied_check_s = _ppl(tied_load.model, tied_load.tokenizer, 1)
    del tied_load
    gc.collect()
    for run in (orig, tied_check):
        run.pop("files", None)
    mismatches = (window_mismatches(saved["original_rerun"]["windows"], orig["windows"])
                  + [dict(m, run="tied") for m in window_mismatches(saved["tied"]["windows"], tied_check["windows"])])
    if len(orig["windows"]) != WINDOWS:
        mismatches.append({"run": "original", "windows": len(orig["windows"])})
    record["reproduction"] = {"original_rerun": orig, "tied_first_window": tied_check, "mismatches": mismatches}
    record["seconds"] = {"original": orig_s, "tied_first_window": tied_check_s}
    if mismatches:
        _stop(record, f"reproduction check failed on {len(mismatches)} window(s); skip pass not run, no verdict")
    print(f"reproduction check passed: original 40 windows, tied window 0 ({orig_s:.1f} s)", flush=True)

    skip_layer(loaded.model, SKIP)
    structure = structure_check(layers_before, params_before,
                                [layer.self_attn.layer_idx for layer in loaded.model.model.layers],
                                unique_params(loaded.model))
    record["structure"] = structure
    if structure["mismatches"]:
        _stop(record, "registered structure does not hold; skip pass not run, no verdict:\n"
              + "\n".join(structure["mismatches"]))

    skip, skip_s = _ppl(loaded.model, loaded.tokenizer)
    skip.pop("files", None)
    record["skip"] = skip
    record["seconds"].update({"skip": skip_s, "total": time.perf_counter() - start})
    try:
        primary = loop_vs_skip(saved["tied"], skip)
    except ValueError as exc:
        _stop(record, f"skip run cannot be scored ({exc}); no verdict")
    record.update({
        "primary": primary, "verdict": primary["verdict"],
        "descriptive_skip_vs_original": describe_skip(orig, skip),
        "unique_params": {**structure["unique_params"], "tied": saved["unique_params"]["tied"]},
    })
    _write_skip(record)
    print(json.dumps({k: record[k] for k in ("primary", "verdict", "descriptive_skip_vs_original", "seconds",
                                             "unique_params", "peak_rss_bytes")}, indent=1, default=str))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == []:
        main()
    elif args == ["skip"]:
        main_skip()
    else:
        raise SystemExit("usage: python -m origami.r14 [skip]")
