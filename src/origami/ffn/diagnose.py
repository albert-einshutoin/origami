"""Per-layer output error of every reduction, on the calibration set and on a held-out split.

For each layer, method and keep ratio: the relative FFN output error
    sqrt(sum ||M h[S] - W_down h||^2 / sum ||W_down h||^2)
in-sample (fit and measured on all calibration tokens) and held out (fit on 4/5 of the items,
measured on the other 1/5; see ``calib.VAL_EVERY``). No model forward passes: everything comes
from the Gram matrices, so this runs in seconds and is the cheap screen before quality rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from origami.ffn import calib, reduce
from origami.modeling import model_dir


def ffn_weights(layers: list[int]) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    from safetensors import safe_open

    out = {}
    with safe_open(str(model_dir() / "model.safetensors"), framework="pt") as f:
        for i in layers:
            p = f"model.layers.{i}.mlp."
            out[i] = tuple(f.get_tensor(p + n + ".weight").double() for n in ("gate_proj", "up_proj", "down_proj"))
    return out


def run(layers: list[int], keeps: list[float], ridges: list[float], gram_dir: Path) -> list[dict]:
    g_all, g_val, _ = calib.load_grams(gram_dir, layers)
    weights = ffn_weights(layers)
    rows = []
    for i in layers:
        gate, up, down = weights[i]
        n = gate.shape[0]
        g_fit = g_all[i] - g_val[i]
        for keep in keeps:
            k = round(keep * n)
            for sel in reduce.SELECTIONS:
                for rec, ridge in [("none", 0.0)] + [("ls", r) for r in ridges]:
                    red = reduce.reduce_layer(gate, up, down, g_all[i], k, sel, rec, ridge)
                    held = reduce.reduce_layer(gate, up, down, g_fit, k, sel, rec, ridge)
                    rows.append({
                        "layer": i, "keep": keep, "k": k, "selection": sel, "recovery": rec, "ridge": ridge,
                        "in_sample": reduce.output_error(down, g_all[i], red.index, red.down),
                        "held_out": reduce.output_error(down, g_val[i], held.index, held.down),
                    })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layers", default="12,13,14,15")
    parser.add_argument("--keeps", default="0.75,0.5,0.25,0.125")
    parser.add_argument("--ridges", default="1e-2")
    parser.add_argument("--gram-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = run([int(x) for x in args.layers.split(",")], [float(x) for x in args.keeps.split(",")],
               [float(x) for x in args.ridges.split(",")], args.gram_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
