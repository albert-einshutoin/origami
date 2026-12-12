"""Pareto plot for the Phase 1 report: quality against model size and against kept FFN fraction.

Top row: every row, x = stored model size (bf16 parameters, or the GGUF file for E01). Bottom
row: FFN rows only, x = keep ratio, with E00 and E01 as reference lines, because every reduced
row sits within ~6 % of the original size and would overlap in the top row. Color = neuron
selection (categorical slots 1-3 of the dataviz reference palette); line style = recovery.
"""

from __future__ import annotations

from pathlib import Path

SELECTION_COLORS = {"magnitude": "#257de0", "activation": "#f47230", "deim": "#00b894"}
RECOVERY_STYLE = {"none": ("--", "o"), "ls": ("-", "s")}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
DODGE = 0.006  # bottom row: small x offset per series so equal-keep points do not hide each other


def _style(ax, ylabel: str, xlabel: str, log_y: bool) -> None:
    ax.set_ylabel(ylabel, color=INK)
    ax.set_xlabel(xlabel, color=INK)
    if log_y:
        ax.set_yscale("log")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2)


def pareto(rows: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scored = [r for r in rows if "ppl" in r]
    base = next((r for r in scored if r["variant"] == "orig"), None)
    e01 = next((r for r in scored if r["variant"].startswith("gguf:")), None)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    metrics = [("ppl", "WikiText-2 PPL (log, lower is better)", True),
               ("acc_mean", "mean 0-shot acc, 6 tasks (%)", False)]
    for col, (key, label, log_y) in enumerate(metrics):
        top, bottom = axes[0][col], axes[1][col]
        for s_i, (sel, color) in enumerate(SELECTION_COLORS.items()):
            for r_i, (rec, (ls, marker)) in enumerate(RECOVERY_STYLE.items()):
                dodge = (2 * s_i + r_i - 2.5) * DODGE
                pts = sorted((r for r in scored if r["selection"] == sel and r["recovery"] == rec),
                             key=lambda r: r["keep"])
                if not pts:
                    continue
                name = f"{sel} + {'LS' if rec == 'ls' else 'slice' if sel != 'deim' else 'DEIM map'}"
                for ax, xs in ((top, [r["size_bytes"] / 1e6 for r in pts]), (bottom, [r["keep"] + dodge for r in pts])):
                    ax.plot(xs, [r[key] for r in pts], ls=ls, marker=marker, color=color, lw=2, ms=8,
                            mec="white", mew=1.5, label=name)
        for r, marker, text in ((base, "*", "E00 original"), (e01, "D", "E01 Q4_K_M")):
            if r is None:
                continue
            top.plot([r["size_bytes"] / 1e6], [r[key]], marker=marker, color=INK, ms=12, ls="none",
                     mec="white", mew=1.5)
            top.annotate(text, (r["size_bytes"] / 1e6, r[key]), textcoords="offset points", xytext=(8, 6),
                         color=INK, fontsize=9)
            bottom.axhline(r[key], color=INK if r is base else INK_2, lw=1, ls=":" if r is e01 else "-")
            above = (r is base) == (key == "acc_mean")  # keep the two reference labels apart
            bottom.annotate(text, (1.0, r[key]), xycoords=("axes fraction", "data"), textcoords="offset points",
                            xytext=(-4, 4 if above else -12), ha="right", color=INK_2, fontsize=9)
        removed = next((r for r in scored if r["variant"] == "ffn:none:none:0"), None)
        if removed:
            bottom.plot([0], [removed[key]], marker="X", color=INK_2, ms=10, ls="none")
            bottom.annotate("FFN removed", (0, removed[key]), textcoords="offset points", xytext=(8, -4),
                            color=INK_2, fontsize=9)
        _style(top, label, "stored model size (MB): bf16 params, or GGUF file for E01", log_y)
        _style(bottom, label, "kept FFN neurons per layer, layers 12–15 (fraction of 3072; series offset slightly)",
               log_y)
    handles, labels = axes[1][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, labelcolor=INK)
    limit = base.get("limit") if base else None
    fig.suptitle(f"Qwen3-0.6B, FFN of layers 12–15 reduced: quality vs size "
                 f"(public subset: first {limit} items/task, cpu/fp32)", color=INK)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
