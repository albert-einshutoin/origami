"""Phase 1 report: one table row per variant, the collapse classification and the Pareto plot.

Reads ``rows/*.json`` written by ``origami.ffn.sweep`` and writes ``ffn.json``, ``ffn.md`` and
``pareto.png`` next to them. Collapse rule (pre-registered in docs/experiment-log.md, H13),
always against the E00 row of the same profile and the same subset:

    holds      PPL <= 1.25 x E00 and mean public acc drop <= 3 points
    collapsed  PPL >  2 x E00  or  mean public acc drop > 10 points
    degraded   anything in between

The collapse rule only marks where a reduction breaks. Whether quality is *kept* is decided by Gate 2 of
docs/success-criteria.md (committed before any Phase 1 verdict; every threshold a proposed default):

    meets      mean public acc drop <= 1 pt, no task drops > 2 pts, PPL <= 1.05 x E00, and each own-eval
               pass rate >= the lower bound of E00's 95 % Wilson interval on the same items
    fails      any of those checks fails

Each verdict carries 95 % CIs. Accuracy-difference CIs treat the two rows as independent samples, which is
conservative for rows scored on the same items. ``noise_limited`` is set when a public-set check passes or
fails by less than its CI half-width.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from origami.ffn.variants import Variant

HOLD_PPL, HOLD_ACC = 1.25, 3.0
COLLAPSE_PPL, COLLAPSE_ACC = 2.0, 10.0
GATE_MEAN_DROP, GATE_TASK_DROP, GATE_PPL = 1.0, 2.0, 1.05  # proposed defaults, docs/success-criteria.md
Z95 = 1.959964
OWN = {"conversation_pass": "conversation", "extraction_exact": "extraction", "tool_exact": "tool_calling"}
BF16_BYTES = 2
TASKS = ["arc_easy", "arc_challenge", "hellaswag", "piqa", "winogrande", "jmmlu"]


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _acc(tasks: dict, task: str) -> float | None:
    t = tasks.get(task)
    return None if t is None else 100 * t["metrics"]["acc"]["value"]


def _n(tasks: dict, task: str) -> int | None:
    t = tasks.get(task)
    return None if t is None else t["n_samples"]


def wilson(p: float, n: int, z: float = Z95) -> tuple[float, float]:
    """95 % Wilson score interval for a proportion ``p`` observed on ``n`` items."""
    if n <= 0:
        raise ValueError("n must be positive")
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _se_pts(acc_pts: float, n: int) -> float:
    p = acc_pts / 100
    return 100 * math.sqrt(p * (1 - p) / n)


def _median(case: dict, key: str) -> float:
    return case[key]["median"]


def summarize_row(group: str, spec: str, rows_dir: Path) -> dict | None:
    v = Variant.parse(spec)
    serve, score = _load(rows_dir / f"{v.name}.serve.json"), _load(rows_dir / f"{v.name}.score.json")
    if serve is None and score is None:
        return None
    build = (serve or score)["build"]
    params = build["params"]
    row = {
        "group": group, "variant": spec, "name": v.name, "selection": v.selection, "recovery": v.recovery,
        "keep": v.keep if v.kind == "ffn" else (1.0 if v.kind == "orig" else None),
        "params_total": params["total"], "params_ffn_layers": params["ffn_layers"],
        # reduced rows are stored bf16 like the original checkpoint; E01 is its GGUF file
        "size_bytes": build["gguf"]["bytes"] if v.kind == "gguf" else params["total"] * BF16_BYTES,
        "size_basis": "gguf file" if v.kind == "gguf" else "params x 2 B (bf16)",
        "calib_err": (statistics.mean(x["calib_output_rel_error"] for x in build["per_layer"].values()
                                      if "calib_output_rel_error" in x) if build.get("per_layer") and v.keep else None),
        "git": {s: d["env"]["git"] for s, d in (("serve", serve), ("score", score)) if d},
    }
    if score:
        sc = score["score"]
        accs = {t: _acc(sc["tasks"], t) for t in TASKS}
        row.update(ppl=sc["wikitext2"]["ppl"], wikitext_windows=sc["wikitext2"]["n_windows"], acc=accs,
                   acc_n={t: _n(sc["tasks"], t) for t in TASKS},
                   acc_mean=statistics.mean(a for a in accs.values() if a is not None),
                   limit=score["profile"]["limit"])
    if serve:
        s, ev = serve["serve"], serve["serve"]["eval"]
        row.update(
            own={"conversation_pass": ev["conversation"]["pass_rate"], "extraction_exact": ev["extraction"]["exact_rate"],
                 "tool_exact": ev["tool_calling"]["exact_rate"]},
            own_n={k: ev[cat]["n"] for k, cat in OWN.items()},
            perf={c["prompt_tokens"]: {"ttft_s": _median(c, "ttft_s"), "decode_tok_s": _median(c, "decode_tok_s"),
                                       "e2e_s": _median(c, "e2e_s"), "e2e_min": c["e2e_s"]["min"],
                                       "e2e_max": c["e2e_s"]["max"]} for c in s["perf"]},
            footprint_after_build=s["footprint_after_build_bytes"], peak_footprint_perf=max(
                c["peak_footprint_sampled_bytes"] for c in s["perf"]),
            # lifetime peak of the serve process: includes building the variant from the fp32 checkpoint
            peak_footprint_with_build=s["peak_footprint_bytes"],
            serve_device=f"{s['device']}/{s['dtype']}")
    full = _load(rows_dir / f"{v.name}.score_full.json")
    if full:
        fs = full["score_full"]  # row.py stores each stage under its own name
        row["full"] = {"ppl": fs["wikitext2"]["ppl"], "acc": {t: _acc(fs["tasks"], t) for t in TASKS}}
    return row


def classify(row: dict, base: dict) -> str | None:
    if "ppl" not in row or "ppl" not in base:
        return None
    ratio, drop = row["ppl"] / base["ppl"], base["acc_mean"] - row["acc_mean"]
    if ratio > COLLAPSE_PPL or drop > COLLAPSE_ACC:
        return "collapsed"
    if ratio <= HOLD_PPL and drop <= HOLD_ACC:
        return "holds"
    return "degraded"


def _public_checks(row: dict, base: dict) -> tuple[list[str], bool, dict]:
    tasks = [t for t in TASKS if row["acc"].get(t) is not None and base["acc"].get(t) is not None]
    drops = {t: base["acc"][t] - row["acc"][t] for t in tasks}
    half = {t: Z95 * math.hypot(_se_pts(base["acc"][t], base["acc_n"][t]), _se_pts(row["acc"][t], row["acc_n"][t]))
            for t in tasks}
    mean_drop = statistics.mean(drops.values())
    mean_half = math.sqrt(sum((h / Z95) ** 2 for h in half.values())) / len(tasks) * Z95
    failed = [f"mean drop {mean_drop:.1f} > {GATE_MEAN_DROP:g}"] if mean_drop > GATE_MEAN_DROP else []
    failed += [f"{t} drop {d:.1f} > {GATE_TASK_DROP:g}" for t, d in drops.items() if d > GATE_TASK_DROP]
    # a public check is noise-limited when it passes or fails by less than its CI half-width
    noise = abs(mean_drop - GATE_MEAN_DROP) < mean_half or any(
        abs(d - GATE_TASK_DROP) < half[t] for t, d in drops.items())
    if failed and mean_drop - GATE_MEAN_DROP < mean_half and all(
            d - GATE_TASK_DROP < half[t] for t, d in drops.items()):
        noise = True  # every public failure is within noise
    elif failed:
        noise = False  # at least one public failure is beyond its CI
    worst = max(drops, key=drops.get)
    detail = {"mean_drop": mean_drop, "mean_drop_ci": mean_half, "worst_task": worst,
              "worst_drop": drops[worst], "worst_drop_ci": half[worst], "task_drops": drops}
    return failed, noise, detail


def _own_checks(row: dict, base: dict) -> tuple[list[str], dict]:
    failed, floors = [], {}
    for key in OWN:
        floor = wilson(base["own"][key], base["own_n"][key])[0]
        floors[key] = {"value": row["own"][key], "floor": floor, "base": base["own"][key],
                       "ci": wilson(row["own"][key], row["own_n"][key])}
        if row["own"][key] < floor:
            failed.append(f"{key} {100 * row['own'][key]:.0f} % < floor {100 * floor:.0f} %")
    return failed, floors


def gate2(row: dict, base: dict) -> dict | None:
    """Gate 2 of docs/success-criteria.md: does the row keep the original model's quality?"""
    if not all(k in r for r in (row, base) for k in ("ppl", "acc", "acc_n", "own", "own_n")):
        return None
    failed, noise, detail = _public_checks(row, base)
    ratio = row["ppl"] / base["ppl"]
    if ratio > GATE_PPL:
        failed.append(f"PPL x{ratio:.3f} > {GATE_PPL:g}")
    own_failed, floors = _own_checks(row, base)
    firm = ratio > GATE_PPL or bool(own_failed)  # PPL and the Wilson floor are not noise-limited here
    failed += own_failed
    # noise-limited: the verdict could flip within the public-set CIs (a firm failure never flips)
    noise = noise and not firm
    return {"verdict": "fails" if failed else "meets", "failed": failed, "noise_limited": noise,
            "ppl_ratio": ratio, "own_floors": floors, **detail}


def collect(dest: Path, profile: dict) -> list[dict]:
    from origami.ffn.sweep import expand

    rows = [r for g, s in expand(profile, None) if (r := summarize_row(g, s, dest / "rows"))]
    base = next((r for r in rows if r["variant"] == "orig"), None)
    for r in rows:
        r["status"] = classify(r, base) if base else None
        if base and "ppl" in r and "ppl" in base:
            r["ppl_ratio"] = r["ppl"] / base["ppl"]
            r["acc_drop"] = base["acc_mean"] - r["acc_mean"]
        r["gate2"] = gate2(r, base) if base and r is not base else None
    return rows


def _f(x, fmt: str = ".1f", scale: float = 1.0) -> str:
    return "—" if x is None else format(x * scale, fmt)


def _render_gate2(rows: list[dict]) -> list[str]:
    gated = [r for r in rows if r.get("gate2")]
    if not gated:
        return []
    lines = ["", "## Gate 2 detail (docs/success-criteria.md)", "",
             f"Thresholds (proposed defaults): mean public drop ≤ {GATE_MEAN_DROP:g} pt, every task drop ≤ "
             f"{GATE_TASK_DROP:g} pts, PPL ≤ {GATE_PPL:g} × E00, own-eval pass ≥ E00's 95 % Wilson lower bound. "
             "± is the 95 % CI half-width of the difference (independent samples; conservative for shared items). "
             "At n = 200 per task the per-task and mean checks cannot be resolved; WikiText-2 PPL is the precise "
             "check.", "",
             "| variant | mean drop | worst task drop | PPL × | conv (floor) | extr (floor) | tool (floor) | Gate 2 "
             "| failed checks |", "|" + "---|" * 9]
    for r in gated:
        g = r["gate2"]
        own = [f"{100 * g['own_floors'][k]['value']:.0f} ({100 * g['own_floors'][k]['floor']:.0f})" for k in OWN]
        lines.append("| " + " | ".join([
            f"`{r['variant']}`", f"{g['mean_drop']:+.1f} ± {g['mean_drop_ci']:.1f}",
            f"{g['worst_task']} {g['worst_drop']:+.1f} ± {g['worst_drop_ci']:.1f}", f"{g['ppl_ratio']:.3f}", *own,
            g["verdict"] + (" (noise-limited)" if g["noise_limited"] else ""),
            "; ".join(g["failed"]) or "—"]) + " |")
    return lines


def render(rows: list[dict], diag: list[dict] | None) -> str:
    lines = ["# Phase 1: FFN reduction on Qwen3-0.6B (layers 12–15) vs structured pruning and 4-bit", "",
             "Generated by `origami.ffn.report` from `rows/*.json`. Public scores are the first `limit` items per "
             "task (0-shot `acc`, %) and the first WikiText-2 windows (seqlen 2048), cpu/fp32; own eval and speed "
             "on the serve device. `H13 band` is the pre-registered collapse rule (docs/experiment-log.md H13); "
             "`Gate 2` is the quality-keeping rule of docs/success-criteria.md (detail below). Memory: `after build` "
             "is the footprint once the variant is built; `peak w/ build` is the serve process's lifetime peak, which "
             "includes building the variant from the fp32 checkpoint; `peak serve` is the highest footprint sampled "
             "during the speed cases, which excludes the build. "
             "E01 speed/memory here are the dequantized torch model, not 4-bit; see `e01/` for llama.cpp numbers.", "",
             "Code: " + ", ".join(sorted({f"`{g['commit'][:7]}`" + (" (dirty)" if g["dirty"] else " (clean)")
                                          for r in rows for g in r["git"].values()})) + " (dirty ignores `results/`).", "",
             "| group | variant | keep | size MB | FFN params (L12–15) | calib err | PPL | ×E00 | mean acc | Δacc | "
             + " | ".join(TASKS) + " | conv | extr | tool | TTFT128 ms | dec tok/s | after build MB | peak w/ build MB | peak serve MB "
             "| H13 band | Gate 2 |",
             "|" + "---|" * (24)]
    for r in rows:
        acc = r.get("acc", {})
        perf = r.get("perf", {}).get(128) or r.get("perf", {}).get("128") or {}
        own = r.get("own", {})
        lines.append("| " + " | ".join([
            r["group"], f"`{r['variant']}`", _f(r["keep"], "g"), _f(r["size_bytes"], ".0f", 1e-6),
            f"{r['params_ffn_layers']:,}", _f(r["calib_err"], ".3f"), _f(r.get("ppl"), ".2f"), _f(r.get("ppl_ratio"), ".2f"),
            _f(r.get("acc_mean")), _f(r.get("acc_drop") and -r["acc_drop"], "+.1f"),
            *[_f(acc.get(t)) for t in TASKS],
            _f(own.get("conversation_pass"), ".0f", 100), _f(own.get("extraction_exact"), ".0f", 100),
            _f(own.get("tool_exact"), ".0f", 100), _f(perf.get("ttft_s"), ".0f", 1000), _f(perf.get("decode_tok_s")),
            _f(r.get("footprint_after_build"), ".0f", 1e-6), _f(r.get("peak_footprint_with_build"), ".0f", 1e-6),
            _f(r.get("peak_footprint_perf"), ".0f", 1e-6), r.get("status") or "—",
            (r["gate2"]["verdict"] + (" (noise-limited)" if r["gate2"]["noise_limited"] else ""))
            if r.get("gate2") else "—"]) + " |")
    lines += _render_gate2(rows)
    full = [r for r in rows if "full" in r]
    if full:
        lines += ["", "## Full public bench (every item)", "",
                  "| variant | PPL | " + " | ".join(TASKS) + " |", "|" + "---|" * (2 + len(TASKS))]
        for r in full:
            lines.append(f"| `{r['variant']}` | {_f(r['full']['ppl'], '.2f')} | "
                         + " | ".join(_f(r["full"]["acc"].get(t)) for t in TASKS) + " |")
    if diag:
        lines += ["", "## Calibration output error (mean over layers; in-sample / held-out)", "",
                  "Relative FFN output error from the Gram matrices only (`diagnose.py`); held-out = fit on 4/5 of "
                  "the calibration items, measured on the other 1/5.", "",
                  "| keep | selection | none | ls |", "|---|---|---|---|"]
        for keep in sorted({d["keep"] for d in diag}, reverse=True):
            for sel in ("magnitude", "activation", "deim"):
                cell = {}
                for rec in ("none", "ls"):
                    ds = [d for d in diag if d["keep"] == keep and d["selection"] == sel and d["recovery"] == rec]
                    if ds:
                        cell[rec] = (f"{statistics.mean(d['in_sample'] for d in ds):.3f} / "
                                     f"{statistics.mean(d['held_out'] for d in ds):.3f}")
                lines.append(f"| {keep:g} | {sel} | {cell.get('none', '—')} | {cell.get('ls', '—')} |")
    return "\n".join(lines) + "\n"


def write(dest: Path, profile: dict) -> list[dict]:
    rows = collect(dest, profile)
    diag = _load(dest / "diagnose.json")
    (dest / "ffn.json").write_text(json.dumps({"rows": rows, "diagnose": diag}, indent=1, default=str), encoding="utf-8")
    (dest / "ffn.md").write_text(render(rows, diag), encoding="utf-8")
    if any("ppl" in r for r in rows):
        from origami.ffn.plot import pareto

        pareto(rows, dest / "pareto.png")
    return rows
