# Research backlog

Sources: `concept-v0.1.md` (R01–R10), `concept-update-v0.2.md` (R11–R16, E00–E09), `concept-update-v0.3.md` (R17–R21, E10–E17) and `concept-update-v0.4.md` (R22–R26, E18–E28). These concept docs are proposals, not specs.

Priorities follow v0.4 §11:
- P0: reproducible environment and measurement.
- P1: FFN reduction, dimension compression, reproducing existing weight editing.
- P2: Capability Recovery, OPD, Next-Token Diff, Cross-Compute Self-Distillation.
- P3: Hardware-in-the-Loop, Learnable Architecture, Token-Level Speculation, state sharing.
- P4: Adaptive Branching Looped Intelligence, Reasoning-Level Speculation, Patch Codec.
- P5: Latent-Level Speculation, large MoE, integrated runtime.

§11 names only some items. Priorities marked * are our own mapping by closest §11 item.

Status is one of: done, in progress, not started. Coverage cites the commit or result file.

## Research pillars

| ID | Name | One line | Priority | Status | Covered by |
|---|---|---|---|---|---|
| R01 | Semantic Compression | Smaller vocabulary, tokenizer, embedding and LM head; keeping meaning rather than rare wording | P4* | not started | — |
| R02 | Geometric Compression | Find the subspace that hidden states actually use (SVD/PCA/intrinsic dimension) and reduce in that basis | P1 | in progress | Phase 1 activation SVD/POD in E04/E05 |
| R03 | Structural Folding | Fold shared structure: FFN reduction, shared bases, tensor decomposition, expert pruning | P1 | in progress | Phase 1 E02–E05 (`results/ffn/`) |
| R04 | Stochastic Computing | Randomized linear algebra, stochastic rounding and Monte Carlo approximations where they beat exact math | P4* | not started | — |
| R05 | Progressive Neural Codec | Model format that restores precision or capability in stages (bases plus diffs, mixed precision, entropy coding) | P4* | not started | — |
| R06 | Adaptive Computation | Spend compute by input difficulty: dynamic width, precision, routing, KV policy | P3* | not started | — |
| R07 | Personalized Adaptive Optimization | Re-optimize structure from local usage statistics, with rollback | P4* | not started | — |
| R08 | Cognitive Architecture | Split responsibilities across a classifier, task SLMs, tools and memory instead of one model | P4* | not started | — |
| R09 | Adaptive Runtime | Expert cache, prefetch, SSD offload, CPU/GPU/NPU cooperation, kernels | P5 (integrated runtime) | not started | — |
| R10 | Formal Verification | Prove compression/equivalence/error-bound properties in Lean 4 | P5* | not started | — |
| R11 | Adaptive Capability Recovery | Recover lost capability by focusing training on where the compressed model fails most (OPD-style) | P2 | not started | — |
| R12 | Hardware-in-the-Loop Optimization | Choose architecture by measured device cost, not FLOPs or parameter counts | P3 | not started | — |
| R13 | Learnable Architecture | Treat structure (ranks, widths, kept neurons) as learnable parameters | P3 | not started | — |
| R14 | Adaptive Looped Intelligence | Reuse shared weights across loops; choose the loop count per input | P4* | not started | — |
| R15 | Adaptive Weight Memory | Combine external memory with weight-based memory (for example documents to LoRA) | P4* | not started | — |
| R16 | Non-Autoregressive Decision Architecture | Make decisions (classify, route, choose a tool) without token-by-token generation | P3* | not started | — |
| R17 | Adaptive Generation Architecture | Block diffusion plus looped generation (Basil-style) as an alternative to AR decoding | P4* | not started | — |
| R18 | Cross-Compute Self-Distillation | Distil a model's high-compute setting into its own low-compute setting | P2 | not started | — |
| R19 | Recurrent State Compression & Reuse | Carry over and compress internal state between iterations | P3 (state sharing) | not started | — |
| R20 | Task-Aware Structural Merging | Merge task-specific models through shared singular vectors | P4* | not started | — |
| R21 | Resource-Efficient Training | Training recipes that fit a personal PC budget | P3* | not started | — |
| R22 | Transferable Intelligence Patch | Port weight edits, SFT or RL gains between models (Weight Edit Files, Rotation Editing) | P1 (weight editing reproduction) | not started | — |
| R23 | Intelligence Patch Codec | Store capability changes as inspectable, mergeable diff files | P4 | not started | — |
| R24 | Adaptive Speculative Reasoning | Generate and verify candidates speculatively at the token, reasoning or latent level | P3 (token) / P4 (reasoning) / P5 (latent) | not started | — |
| R25 | Adaptive Branching Looped Intelligence | Vary the number of reasoning paths along with depth, precision and width | P4 | not started | — |
| R26 | Risk-Bounded Compute Scheduling | Allocate compute under an explicit risk/quality bound | P4* | not started | — |

## Experiments

| ID | One line | Priority | Status | Covered by |
|---|---|---|---|---|
| E00 | Original model (Qwen3-0.6B at c1899de2) on the Phase 0 harness | P0 | done | `phase0/foundation` 259e500; `results/baseline.md`, `results/public_bench/public_bench.md` |
| E01 | Plain 4-bit quantization of the original model | P1 | in progress | Phase 1 |
| E02 | Structured FFN pruning (magnitude and activation importance) | P1 | in progress | Phase 1 |
| E03 | E02 + least-squares output recovery | P1 | in progress | Phase 1 |
| E04 | DEIM-type FFN reduction (activation SVD/POD + DEIM neuron selection) | P1 | in progress | Phase 1 |
| E05 | E04 + least-squares output recovery | P1 | in progress | Phase 1 |
| E06 | E05 + quantization | P1 | not started (out of Phase 1 scope) | — |
| E07 | Best compressed model + plain distillation | P2 | not started | — |
| E08 | Capability-Aware Recovery at E07's training budget | P2 | not started | — |
| E09 | Best compressed model + learnable structure parameters | P3 | not started | — |
| E10 | Reproduce Basil's published inference results | P4* | not started | — |
| E11 | Stepwise vs Parallel Commit | P4* | not started | — |
| E12 | Basil vs Basil-TSD | P4* | not started | — |
| E13 | Loop count vs quality and compute | P4* | not started | — |
| E14 | With vs without recurrent state reuse | P3 (state sharing) | not started | — |
| E15 | Self-distillation from a high-compute to a low-compute setting | P2 | not started | — |
| E16 | Shared basis and diff compression for task adapters | P4* | not started | — |
| E17 | CPU vs GPU efficiency per generation method | P3* | not started | — |
| E18 | Reproduce an existing Loop Fix on a small Qwen | P1 | not started | — |
| E19 | Weight edit vs generation control without weight changes | P1 | not started | — |
| E20 | Port a capability gain with Rotation Editing | P1 | not started | — |
| E21 | Next-Token Diff vs plain knowledge distillation | P2 | not started | — |
| E22 | Port a diff between pre- and post-compression models | P4 (Patch Codec)* | not started | — |
| E23 | Plain generation vs Token-Level Speculation | P3 | not started | — |
| E24 | Sequential vs parallel search with early rejection | P4 | not started | — |
| E25 | Memory saving from shared prefix and copy-on-write KV | P3 (state sharing) | not started | — |
| E26 | Search over branch count, loop count, precision and internal dimension | P4 | not started | — |
| E27 | Distil high-compute search into a low-compute setting | P2* | not started | — |
| E28 | Proof of concept for Latent-Level Speculation | P5 | not started | — |

Phase 1 covers E01–E05. The statuses above are updated when Phase 1 results are committed.
