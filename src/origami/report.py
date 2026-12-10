"""Render baseline results to Markdown, CSV and JSON."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from origami import envinfo
from origami.evals.prompts import CATEGORIES, ENABLE_THINKING
from origami.paths import EVALS_DIR, rel

MIB = 1024**2

NOT_MEASURED = [
    ("Power / energy (W, J per token, J per successful task)",
     "needs powermetrics (sudo) or an external meter; not available to this unattended run"),
    ("Memory bandwidth / bytes transferred", "needs hardware counters (Instruments/Metal counters); no scriptable path set up"),
    ("Cold-cache load time", "page-cache purge needs sudo; load_s is warm-cache (weights already in OS file cache)"),
    ("llama.cpp runtime", "no llama.cpp binary/wheel on this machine; building it was out of scope"),
    ("Google Colab", "no paid/cloud compute in Phase 0"),
    ("Small-device runs (2 GB-class SBC, phones)", "no such device attached; Phase 0 is Mac mini M4 only"),
    ("Batch size > 1, long context (> 512 prompt tokens)", "kept to one fixed setting so later phases change one variable"),
    ("Quantized weights (int8/int4)", "a different variable; belongs to a later comparison"),
    ("Thinking-mode quality", f"thinking mode is fixed to {ENABLE_THINKING}"),
]


def eval_data_hashes() -> dict[str, str]:
    files = sorted((EVALS_DIR / "eval").glob("*.jsonl")) + [EVALS_DIR / "tools.json"]
    return {rel(f): envinfo.sha256_file(f) for f in files}


def _mib(n: float) -> str:
    return f"{n / MIB:,.0f}"


def _stat(s: dict, digits: int = 3) -> str:
    return f"{s['median']:.{digits}f} [{s['min']:.{digits}f}–{s['max']:.{digits}f}]"


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def perf_rows(results: dict) -> list[dict]:
    out = []
    for row in results["rows"]:
        for case in row["perf"]:
            out.append({
                "device": row["device"], "dtype": row["dtype"],
                "prompt_tokens": case["prompt_tokens"], "output_tokens": case["output_tokens"],
                "repeats": case["repeats"], "warmup": case["warmup"],
                "load_s": round(row["load_s"], 4),
                "ttft_s_median": round(case["ttft_s"]["median"], 5),
                "ttft_s_min": round(case["ttft_s"]["min"], 5), "ttft_s_max": round(case["ttft_s"]["max"], 5),
                "decode_tok_s_median": round(case["decode_tok_s"]["median"], 3),
                "decode_tok_s_min": round(case["decode_tok_s"]["min"], 3),
                "decode_tok_s_max": round(case["decode_tok_s"]["max"], 3),
                "e2e_s_median": round(case["e2e_s"]["median"], 4),
                "e2e_s_min": round(case["e2e_s"]["min"], 4), "e2e_s_max": round(case["e2e_s"]["max"], 4),
                "rss_after_load_mib": round(row["rss_after_load_bytes"] / MIB, 1),
                "footprint_after_load_mib": round(row["footprint_after_load_bytes"] / MIB, 1),
                "peak_rss_gen_mib": round(case["peak_rss_sampled_bytes"] / MIB, 1),
                "peak_footprint_gen_mib": round(case["peak_footprint_sampled_bytes"] / MIB, 1),
                "peak_footprint_process_mib": round(row["peak_footprint_bytes"] / MIB, 1),
                "peak_rss_process_mib": round(row["peak_rss_bytes"] / MIB, 1),
            })
    return out


def eval_rows(results: dict) -> list[dict]:
    out = []
    for row in results["rows"]:
        e = row["eval"]
        out.append({
            "device": row["device"], "dtype": row["dtype"],
            "conversation_pass_rate": round(e["conversation"]["pass_rate"], 4),
            "conversation_rubric_mean": round(e["conversation"]["rubric_mean"], 4),
            "extraction_exact_rate": round(e["extraction"]["exact_rate"], 4),
            "extraction_field_accuracy": round(e["extraction"]["field_accuracy"], 4),
            "tool_exact_rate": round(e["tool_calling"]["exact_rate"], 4),
            "tool_name_accuracy": round(e["tool_calling"]["name_accuracy"], 4),
            "tool_decision_accuracy": round(e["tool_calling"]["decision_accuracy"], 4),
        })
    return out


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _env_section(r: dict) -> list[str]:
    env = r["env"]
    pkgs = ", ".join(f"{k} {v}" for k, v in env["packages"].items())
    git = env["git"]
    return [
        "## Environment", "",
        "| item | value |", "|---|---|",
        f"| machine | {env['machine']} ({env['perf_cores']}P + {env['efficiency_cores']}E cores), {env['ram_bytes'] / 1024**3:.0f} GiB RAM |",
        f"| OS | macOS {env['macos']} ({env['arch']}) |",
        f"| Python | {env['python']} |",
        f"| packages | {pkgs} |",
        f"| torch CPU threads | {env['torch_num_threads']} (library default, not overridden) |",
        f"| model | `{env['model_id']}` @ `{env['model_revision']}` |",
        f"| model on disk | {_mib(r['model_disk']['total_bytes'])} MiB total, {_mib(r['model_disk']['weights_bytes'])} MiB weights (bf16 safetensors) |",
        f"| code | git `{git['commit']}`{' (dirty tree)' if git['dirty'] else ''} |",
        f"| config | `{r['config_file']}` [{r['profile']}] sha256 `{r['config_sha256'][:12]}` |",
        f"| thinking mode | {'on' if ENABLE_THINKING else 'off'} (`enable_thinking={ENABLE_THINKING}`) |",
        "",
    ]


def _perf_section(r: dict) -> list[str]:
    lines = [
        "## Latency and throughput", "",
        "Greedy decoding, batch 1, raw token-id prompt (no chat template), output forced to exactly "
        "`output_tokens`. Cells: median [min–max] over the repeats after warmup.", "",
        "| device | dtype | prompt tok | out tok | load s | TTFT s | decode tok/s | end-to-end s |",
        "|---|---|---:|---:|---:|---|---|---|",
    ]
    for row in r["rows"]:
        for c in row["perf"]:
            lines.append(
                f"| {row['device']} | {row['dtype']} | {c['prompt_tokens']} | {c['output_tokens']} | "
                f"{row['load_s']:.2f} | {_stat(c['ttft_s'])} | {_stat(c['decode_tok_s'], 1)} | {_stat(c['e2e_s'], 2)} |"
            )
    lines += ["", "System load average (1/5/15 min) at row start → after perf; this is a shared machine and "
              "competing load widens the spread:", ""]
    for row in r["rows"]:
        fmt = lambda t: "/".join(f"{x:.1f}" for x in t)
        lines.append(f"* {row['device']}/{row['dtype']}: {fmt(row['load_avg_start'])} → {fmt(row['load_avg_after_perf'])}")
    lines += [
        "", "## Memory (MiB)", "",
        "RSS = resident set size (psutil). Footprint = macOS phys_footprint (libproc), which also counts "
        "Metal/GPU allocations; use footprint to compare CPU and MPS. Peak = kernel lifetime maximum over "
        "load + all perf runs of that row's process (eval excluded).", "",
        "| device | dtype | RSS after load | footprint after load | peak RSS during gen (sampled) | "
        "peak footprint during gen (sampled) | peak RSS (process) | peak footprint (process) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in r["rows"]:
        gen_rss = max(c["peak_rss_sampled_bytes"] for c in row["perf"])
        gen_fp = max(c["peak_footprint_sampled_bytes"] for c in row["perf"])
        lines.append(
            f"| {row['device']} | {row['dtype']} | {_mib(row['rss_after_load_bytes'])} | "
            f"{_mib(row['footprint_after_load_bytes'])} | {_mib(gen_rss)} | {_mib(gen_fp)} | "
            f"{_mib(row['peak_rss_bytes'])} | {_mib(row['peak_footprint_bytes'])} |"
        )
    return lines + [""]


def _eval_section(r: dict) -> list[str]:
    n = {c: r["rows"][0]["eval"][c]["n"] for c in CATEGORIES}
    lines = [
        "## Quality (self-written eval set, deterministic scoring)", "",
        f"Items: conversation {n['conversation']}, extraction {n['extraction']}, tool calling {n['tool_calling']}. "
        "Scoring rules: `evals/README.md`. Per-item outputs: `eval_outputs/<device>-<dtype>.jsonl`.", "",
        "| device | dtype | conv pass | conv rubric | extr exact | extr field acc | tool exact | tool name acc | tool call/no-call acc | eval s |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in r["rows"]:
        e = row["eval"]
        secs = sum(e[c]["seconds"] for c in CATEGORIES)
        lines.append(
            f"| {row['device']} | {row['dtype']} | {_pct(e['conversation']['pass_rate'])} | "
            f"{_pct(e['conversation']['rubric_mean'])} | {_pct(e['extraction']['exact_rate'])} | "
            f"{_pct(e['extraction']['field_accuracy'])} | {_pct(e['tool_calling']['exact_rate'])} | "
            f"{_pct(e['tool_calling']['name_accuracy'])} | {_pct(e['tool_calling']['decision_accuracy'])} | {secs:.0f} |"
        )
    lines += ["", "Conversation rubric check pass rates:", "",
              "| device | dtype | " + " | ".join(r["rows"][0]["eval"]["conversation"]["check_rates"]) + " |",
              "|---|---|" + "---:|" * len(r["rows"][0]["eval"]["conversation"]["check_rates"])]
    for row in r["rows"]:
        rates = row["eval"]["conversation"]["check_rates"]
        lines.append(f"| {row['device']} | {row['dtype']} | " + " | ".join(_pct(v) for v in rates.values()) + " |")
    return lines + [""]


def h2_summary(h2_json: Path) -> dict | None:
    """Summary of the controlled CPU dtype run (`make h2`), if it exists."""
    if not h2_json.exists():
        return None
    h2 = json.loads(h2_json.read_text(encoding="utf-8"))
    return {
        "file": rel(h2_json),
        "sha256": envinfo.sha256_file(h2_json),
        "started": h2["started"],
        "code": h2["env"]["git"],
        "repeats": h2["config"]["repeats"],
        "quiet_during_run": h2["quiet_during_run"],
        "e2e_s": {k: v["e2e_s"] for k, v in h2["cells"].items()},
        "verdict_per_length": h2["verdict_per_length"],
        "verdict": h2["verdict"],
    }


def public_bench_summary(path: Path) -> dict | None:
    """Summary of the public-benchmark run (`make public-bench`), if it exists."""
    if not path.exists():
        return None
    from origami.public.published import summary

    return summary(json.loads(path.read_text(encoding="utf-8")), rel(path), envinfo.sha256_file(path))


def _public_section(r: dict) -> list[str]:
    head = ["## Public benchmarks (WikiText-2, zero-shot lm-eval, JMMLU)", ""]
    p = r.get("public_bench")
    if p is None:
        return [*head, "Not run yet: `make public-bench`.", ""]
    return [
        *head,
        f"From `make public-bench` on {p['device']}/{p['dtype']} (code `{p['code']['commit'][:7]}`). "
        f"Full tables, sources and dataset revisions: `{p['file'].replace('.json', '.md')}`.", "",
        "| task | metric | n-shot | ours | published | gap |", "|---|---|---:|---:|---:|---:|",
        *p["table"], "",
    ]


def _h2_section(r: dict) -> list[str]:
    if r["profile"] == "quick":
        return []
    h2 = r.get("h2_controlled")
    if h2 is None:
        return ["## CPU fp32 vs bf16, controlled (H2b)", "", "Not run yet: `make h2`.", ""]
    lines = [
        "## CPU fp32 vs bf16, controlled (H2b)", "",
        "The CPU rows above run fp32 and bf16 minutes apart, so machine load can differ between them. "
        f"The H2 verdict comes from `make h2` instead: both dtypes interleaved in one session, {h2['repeats']} "
        f"runs per cell, quiet-machine gate. Full tables: `{h2['file'].replace('.json', '.md')}` "
        f"(run {h2['started']}, code `{h2['code']['commit'][:7]}`).", "",
        "| dtype | prompt tok | n | e2e median s | IQR (Q1–Q3) s |", "|---|---:|---:|---:|---|",
    ]
    for key, s in h2["e2e_s"].items():
        d, p = key.split("/")
        lines.append(f"| {d} | {p} | {s['n']} | {s['median']:.3f} | {s['q1']:.3f}–{s['q3']:.3f} |")
    per = ", ".join(f"{p} tok: {v}" for p, v in h2["verdict_per_length"].items())
    verdict = h2["verdict"] if h2["verdict"].startswith("length-dependent") else f"{h2['verdict']} ({per})"
    return lines + ["", f"H2 (bf16 slower than fp32 on CPU): **{verdict}**; quiet during run: "
                    f"{h2['quiet_during_run']}.", ""]


def _capture_section(r: dict) -> list[str]:
    a = r["activations"]
    stats = ", ".join(f"{k}: max|x| {v['max_abs']:.1f}, >fp16 {v['over_fp16']}, non-finite {v['nonfinite']}"
                      for k, v in a["layer_stats"].items())
    return [
        "## FFN activation capture", "",
        "| item | value |", "|---|---|",
        f"| tensor | {a['tensor']} |",
        f"| layers | {a['layers']} ({a['layer_indexing']}) |",
        f"| compute | {a['compute_device']} / {a['compute_dtype']}, stored as {a['store_dtype']} |",
        f"| calibration | {a['n_items']} items, {a['n_tokens']} tokens ({a['n_assistant_tokens']} assistant-answer tokens), teacher-forced |",
        f"| size | {_mib(a['bytes_activations'])} MiB activations, {_mib(a['disk_bytes'])} MiB on disk in {len(a['chunks'])} chunk(s); cap {_mib(a['max_bytes'])} MiB; truncated: {a['truncated_by_cap']} |",
        f"| location | `{a['dir']}/` (gitignored; manifest.json has hashes and metadata) |",
        f"| value stats | {stats} |",
        "",
    ]


def write(results: dict, out_dir: Path) -> None:
    (out_dir / "baseline.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(out_dir / "baseline_perf.csv", perf_rows(results))
    _write_csv(out_dir / "baseline_eval.csv", eval_rows(results))
    lines = [
        f"# ORIGAMI Phase 0 baseline — Qwen3-0.6B ({results['profile']} profile)", "",
        "Generated by `uv run origami-baseline" + (" --quick" if results["profile"] == "quick" else "") + "`. "
        "Do not edit by hand. Method: `docs/methodology.md`.", "",
        *_env_section(results), *_perf_section(results), *_h2_section(results), *_public_section(results), *_eval_section(results), *_capture_section(results),
        "## Wall times (s)", "", "| step | seconds |", "|---|---:|",
        *[f"| {k} | {v:.0f} |" for k, v in results["wall_times_s"].items()], "",
        "## Not measured", "", "| quantity | reason |", "|---|---|",
        *[f"| {q} | {why} |" for q, why in NOT_MEASURED], "",
    ]
    (out_dir / "baseline.md").write_text("\n".join(lines), encoding="utf-8")
