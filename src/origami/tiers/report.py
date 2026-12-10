"""Tier picks, verdicts and the Markdown report for E01 per tier and E19."""

from __future__ import annotations

from origami.ffn.report import wilson
from origami.tiers import plan, verdicts

MB = 1e6


def fit_rss(m: dict) -> int:
    return int(m["fit"]["process"]["max_rss_bytes"])


def tier_picks(cfg: dict, models: dict) -> dict[str, str | None]:
    rows = {k: {"max_rss_bytes": fit_rss(m), "own_mean": plan.own_eval_mean(m["own"]["summary"]),
                "public_avg": m["public"]["acc_mean"]} for k, m in models.items()}
    frac = cfg["settings"]["headroom_fraction"]
    return {tier: plan.pick(gib, frac, rows) for tier, gib in cfg["tiers"].items()}


def _ts(bench: dict, n_prompt: int, n_gen: int) -> float | None:
    for t in bench["tests"]:
        if t["n_prompt"] == n_prompt and t["n_gen"] == n_gen:
            return float(t["avg_ts"])
    return None


def _conv(summary: dict) -> dict:
    """{"n", "pass_rate", "loops"} of a conversation summary."""
    c = summary["conversation"]
    return {"n": c["n"], "pass_rate": c["pass_rate"], "loops": round(c["n"] * (1 - c["check_rates"]["no_loop"]))}


def model_row(m: dict, s: dict) -> dict:
    own = m["own"]["summary"]
    speed = {}
    for backend in ("metal", "cpu"):
        b = m["speed"][backend]
        pp, tg = _ts(b, s["ttft_prompt"], 0), _ts(b, 0, s["bench_gen"])
        speed[backend] = {"tg_ts": tg, "pp_ts": pp,
                          "ttft_s": plan.ttft_seconds(s["ttft_prompt"], pp, tg) if pp and tg else None}
    rates = {}
    for cat, metric in plan.PRIMARY.items():
        n = own[cat]["n"]
        rates[cat] = {"rate": own[cat][metric], "n": n, "wilson95": wilson(own[cat][metric], n)}
    ratio = m["ppl_q4"]["ppl"] / m["ppl_bf16"]["ppl"]
    return {"file_bytes": m["files"]["q4"]["bytes"], "max_rss_bytes": fit_rss(m),
            "peak_footprint_bytes": m["fit"]["process"].get("peak_footprint_bytes"), "speed": speed,
            "own": rates, "own_mean": plan.own_eval_mean(own), "public_avg": m["public"]["acc_mean"],
            "ppl_q4": m["ppl_q4"]["ppl"], "ppl_bf16": m["ppl_bf16"]["ppl"], "ppl_ratio": ratio,
            "loops_base": _conv(own), "errors": sum(own[c].get("errors", 0) for c in own)}


def _e19(base: dict, runs: dict, cfg: dict) -> dict:
    arms = {name: _conv(r["summary"]) for name, r in runs.items() if name != "none"}
    o = cfg["e19_original"]
    return verdicts.e19(base, arms, o["min_baseline_loops"], o["kill_removal"])


def build(cfg: dict, models: dict, picks: dict) -> dict:
    s, frac = cfg["settings"], cfg["settings"]["headroom_fraction"]
    rows = {k: model_row(m, s) for k, m in models.items()}
    preds = {c.key: c.predicted_fit for c in cfg["candidates"]}
    fit_v = {k: {"predicted": preds[k], "measured": plan.smallest_fit(r["max_rss_bytes"], cfg["tiers"], frac)}
             for k, r in rows.items()}
    for v in fit_v.values():
        v["verdict"] = "pass" if v["predicted"] == v["measured"] else "fail"
    tier_v = {t: {"predicted": cfg["predicted_picks"].get(t), "pick": p,
                  "budget_bytes": plan.budget_bytes(cfg["tiers"][t], frac),
                  "verdict": "pass" if p is not None and p == cfg["predicted_picks"].get(t) else "fail"}
              for t, p in picks.items()}
    ordered = [(picks[t], models[picks[t]]["own"]["summary"]) for t in sorted(cfg["tiers"], key=cfg["tiers"].get)
               if picks[t]]
    ppl_v = {k: {"ratio": r["ppl_ratio"], "predicted_within": k in cfg["predicted_ppl_within"],
                 "within": verdicts.ppl_within(r["ppl_ratio"])} for k, r in rows.items()}
    for v in ppl_v.values():
        v["verdict"] = "pass" if v["predicted_within"] == v["within"] else "fail"
    e19_picks = {k: _e19(rows[k]["loops_base"], models[k]["e19_q4"], cfg) for k in sorted({p for p in picks.values() if p})
                 if "e19_q4" in models[k]}
    orig = cfg["e19_original"]["model"]
    e19_orig = None
    if orig in models and "e19_bf16" in models[orig]:
        runs = models[orig]["e19_bf16"]
        e19_orig = {"model": orig, "format": "bf16", **_e19(_conv(runs["none"]["summary"]), runs, cfg)}
    return {"settings": s, "tiers": cfg["tiers"], "picks": picks, "models": rows,
            "download_bytes": sum(m["files"].get("download_bytes", 0) for m in models.values()),
            "verdicts": {"E01-F": fit_v, "E01-T": tier_v, "E01-S": verdicts.scaling(ordered), "E01-Q": ppl_v,
                         "E19-1": e19_orig, "E19-2": e19_picks}}


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f}"


def _loop_cell(e: dict | None, arm: str | None) -> str:
    if e is None:
        return "—"
    b = e["base"] if arm is None else e["arms"][arm]
    return f"{b['loops']}/{b['n']}"


def _rate_cell(r: dict) -> str:
    return f"{_pct(r['rate'])} (≥{_pct(r['wilson95'][0])})"


def _row_cells(key: str, r: dict, e19: dict | None) -> list[str]:
    metal, cpu = r["speed"]["metal"], r["speed"]["cpu"]
    loops = [f"{r['loops_base']['loops']}/{r['loops_base']['n']}"]
    loops += [_loop_cell(e19, a) for a in ("repeat", "dry")]
    return [key, f"{r['file_bytes'] / MB:.0f}", f"{r['max_rss_bytes'] / MB:.0f}",
            f"{1000 * metal['ttft_s']:.0f} / {1000 * cpu['ttft_s']:.0f}" if metal["ttft_s"] and cpu["ttft_s"] else "—",
            f"{metal['tg_ts']:.1f} / {cpu['tg_ts']:.1f}" if metal["tg_ts"] and cpu["tg_ts"] else "—",
            *[_rate_cell(r["own"][c]) for c in plan.PRIMARY], _pct(r["public_avg"]),
            f"{r['ppl_q4']:.2f} ({r['ppl_ratio']:.3f}×)", *loops]


HEADER = ("| model | file MB | peak RSS MB (CPU, 2k ctx) | TTFT ms p512 (Metal / CPU) | decode tok/s (Metal / CPU) "
          "| conversation % (Wilson LB) | extraction % (LB) | tool % (LB) | public avg % | WikiText-2 PPL Q4 (÷BF16) "
          "| loops none | loops +repeat | loops +DRY |")
SEP = "|---|" + "---:|" * 12


def render(res: dict) -> str:
    v = res["verdicts"]
    lines = ["# E01 per RAM tier (plain Q4_K_M, llama.cpp " + res["llama_cpp"]["tag"] + ") and E19", "",
             f"Machine: {res['env']['machine']}, macOS {res['env']['macos']}. Budget = "
             f"{res['settings']['headroom_fraction']} × tier RAM (GiB). Own eval {res['settings']['eval_set']}, greedy, "
             "thinking off. Loops = conversation items failing `no_loop`, out of n. Peak memory with load-time "
             "conversion: not applicable (stock GGUF, no conversion step). Peak RSS: CPU, weights read into "
             "process memory (`-lm none`), one 2048-token context, f16 KV.", "", "## Per tier", "",
             "| tier | budget MB |" + HEADER[1:], "|---|---:" + SEP]
    for t, tv in v["E01-T"].items():
        k = tv["pick"]
        if k is None:
            lines.append(f"| {t} | {tv['budget_bytes'] / MB:.0f} | no candidate fits |" + " |" * 12)
            continue
        lines.append(f"| {t} | {tv['budget_bytes'] / MB:.0f} | " + " | ".join(
            _row_cells(k, res["models"][k], v["E19-2"].get(k))) + " |")
    lines += ["", "## All candidates", "", HEADER, SEP]
    for k, r in res["models"].items():
        lines.append("| " + " | ".join(_row_cells(k, r, v["E19-2"].get(k))) + " |")
    lines += ["", "## Verdicts", ""]
    for k, f in v["E01-F"].items():
        lines.append(f"- E01-F {k}: predicted smallest fit {f['predicted']}, measured {f['measured']} → **{f['verdict']}**")
    for t, tv in v["E01-T"].items():
        lines.append(f"- E01-T {t}: predicted pick {tv['predicted']}, measured {tv['pick']} → **{tv['verdict']}**")
    lines.append(f"- E01-S scaling: {v['E01-S']['pairs']} → **{v['E01-S']['verdict']}**")
    for k, q in v["E01-Q"].items():
        lines.append(f"- E01-Q {k}: PPL ratio {q['ratio']:.4f}, predicted ≤ 1.05: {q['predicted_within']} → **{q['verdict']}**")
    for name, e in ([("E19-1 (R22, original BF16)", v["E19-1"])] if v["E19-1"] else []) + \
            [(f"E19-2 {k}", e) for k, e in v["E19-2"].items()]:
        arms = ", ".join(f"{a}: {x['loops']} loops, pass {_pct(x['pass_rate'])} %, no-harm {x['no_harm']}"
                         for a, x in e["arms"].items())
        lines.append(f"- {name}: base {e['base']['loops']} loops, pass {_pct(e['base']['pass_rate'])} %; {arms}; "
                     f"best {e['best_arm']} → **{e['verdict']}**")
    lines += ["", f"Total HF download: {res['download_bytes'] / 1e9:.2f} GB."]
    return "\n".join(lines) + "\n"
