# ORIGAMI

> **Status: concept, not spec.** The vision below summarizes `docs/concept-v0.1.md`
> (Concept v0.1, a proposal), with the hardware target updated by `docs/concept-v0.7-sida.md` (v0.7 §2–3, §13). Nothing in it is a committed design. This repository
> contains **Phase 0** (a research foundation and a reproducible, measured baseline) and
> **Phase 1** (FFN reduction of layers 12–15, results in `results/ffn/`; no reduced row met the
> quality gate of `docs/success-criteria.md`). Lean 4 formalization is not started.

## ビジョン（概要・構想段階）

ORIGAMI は、知能を表現するために必要な情報量・記憶容量・計算量を、数学・物理学・情報科学に
基づいて最小化する研究プロジェクトの構想です。専用 GPU を推論の前提にせず、一般的な個人用コンピューターで
高性能なローカル AI を動かすことを目指します。「知能を大きくするのではなく、知能の密度を高くする」。
主要な推論環境は Unified Memory / System RAM 12〜32GB 級の Apple Silicon Mac と一般的な PC（Personal 12〜16GB・
Workstation 24〜32GB）です。1〜8GB（Nano 1〜4GB・Edge 4〜8GB）は追加研究、64GB 以上（Extended）は将来の拡張対象です。
研究対象は小型モデルに限らず、30〜120B 級の大型モデルの圧縮も含みます（v0.7 §5）。
最初の研究対象は Qwen3-0.6B で、最初の独自研究は流体力学の縮約モデル（POD/SVD/DEIM など）に
着想を得た FFN 縮約です（Phase 1、結果は `results/ffn/ffn.md`）。詳細は `docs/concept-v0.1.md`（確定仕様ではありません）。

## Vision (summary, concept stage)

ORIGAMI is a proposed research project on minimizing the information, memory and
compute needed to represent useful intelligence, so that capable local AI runs on ordinary
personal computers without a dedicated GPU. "Increase the density of intelligence, not its size."

Hardware target (v0.7 §2–3):
- **Main inference target:** Apple Silicon Macs and ordinary PCs with 12–32 GB of unified or system memory
  (Personal 12–16 GB, Workstation 24–32 GB), on CPU (the baseline comparison) and Metal; ARM64 and x86-64.
  A dedicated GPU is not required for inference. Dedicated-GPU VRAM is counted apart from system memory.
- **Extra research:** Nano (1–4 GB) and Edge (4–8 GB). **Future extension:** Extended (≥ 64 GB).
- The development machine is a Mac mini M4 with 32 GB of unified memory. Resources for conversion and training
  are reported apart from those for inference. v0.7 does not prohibit external GPUs or cloud for offline work.
  Owner decision 2026-12-14: Google Colab on the owner's existing Google AI Pro plan (no extra purchases) may be
  used for training/distillation and quality evals only; speed and memory stay on the Mac mini M4, and Colab
  numbers are never mixed with Mac numbers (`docs/success-criteria.md`, "Compute location"). Any other cloud or
  purchase needs the owner, and DeepSeek needs the owner's approval.
- Model scale is not limited to small models: 30–120B models are in scope for compression research (v0.7 §5).

*Note (2026-12-11):* Main target changed on 2026-12-11 to 12–32 GB PCs and Apple Silicon Macs (Personal /
Workstation); 1–8 GB is extra research (Nano / Edge); applied going forward only. Past results, the E01 per-RAM-tier
results, the RAM tiers in `docs/success-criteria.md`, Gates 1–3, the plain 4-bit comparator, the QR procedure, the
own-eval floors and the R01 pre-registration are unchanged. Impact on earlier decisions: `docs/concept-v0.7-impact.md`.
The first research target is Qwen3-0.6B; the first original study is planned to be
FFN reduction inspired by reduced-order models from fluid dynamics (POD/SVD/DEIM),
which is Phase 1 (results: `results/ffn/ffn.md`). See `docs/concept-v0.1.md` (Japanese, not a spec).

## Phase 0 contents

| path | what |
|---|---|
| `src/origami/` | baseline harness: loading, perf, memory, eval runner + scoring, activation capture, report |
| `experiments/baseline.toml` | the baseline definition (rows, lengths, repeats, capture settings), `full` and `quick` |
| `experiments/h2_cpu_dtype.toml` | the controlled CPU fp32 vs bf16 run (H2b) |
| `evals/eval/` | self-written eval set: conversation (25), extraction (25), tool calling (28) |
| `evals/calibration/` | separate self-written calibration set (15 per category) with reference answers |
| `results/` | generated baseline: `baseline.md`, `baseline.json`, `baseline_perf.csv`, `baseline_eval.csv`, per-item outputs; `h2_cpu_dtype/` (controlled CPU dtype run); `rescore.md` |
| `experiments/public_bench.toml` | public benchmarks (WikiText-2, lm-eval zero-shot tasks, JMMLU), `full` and `quick` |
| `docs/` | concept copies (v0.1–v0.7), methodology, decisions, experiment log (incl. failed hypotheses) |

Model: `Qwen/Qwen3-0.6B` pinned to commit `c1899de289a04d12100db370d81485cdf75e47ca`
(`src/origami/paths.py`). Python 3.12.13 (`.python-version`), dependencies locked in `uv.lock`.

## Reproduce

```sh
uv sync                    # creates .venv from uv.lock
make results               # everything: `make h2`, `make public-bench`, then `make baseline` (sequential, also under -j)
make baseline              # full baseline -> results/baseline.{md,json} + CSVs (~21 min; downloads ~1.4 GiB once)
make h2                    # controlled CPU fp32 vs bf16 -> results/h2_cpu_dtype/ (~25 min; waits up to 45 min for a quiet machine)
make public-bench          # WikiText-2 PPL, zero-shot ARC-e/ARC-c/HellaSwag/PIQA/WinoGrande, JMMLU (cpu/fp32, ~1 h 45 min) -> results/public_bench/
make public-bench-quick    # same on a subset (100 items per task, 8 PPL windows), ~2.5 min -> results/quick/public_bench/
make rescore               # re-score saved eval outputs with the current scorer, no model run -> results/rescore.md
make quick                 # ~2 min smoke test -> results/quick/
make phase1                # Phase 1 from scratch: FFN sweep + E01 in llama.cpp (~8 h) -> results/ffn/
make ffn GROUPS=E04,E05     # one or more sweep groups; existing rows are kept (resume)
make e01                   # E01 native: llama.cpp Q4_K_M vs BF16 -> results/ffn/e01/
make test                  # unit tests (scoring, H2 rule, FFN reduction, Gate 2)
```

`results/baseline.md` links the latest `make h2` result; run `make h2` first (or `make results`)
so the report includes it. All paths in code and results are relative to the repository root.

The Hugging Face cache lives in `.cache/hf/` and activations in `artifacts/`
(both gitignored; `make clean-cache clean-artifacts` removes them).
