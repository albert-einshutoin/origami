# Research backlog

Sources: `concept-v0.1.md` (R01–R10), `concept-update-v0.2.md` (R11–R16, E00–E09), `concept-update-v0.3.md` (R17–R21, E10–E17), `concept-update-v0.4.md` (R22–R26, E18–E28) and `concept-update-v0.5.md` (R27–R32, E29–E42). These concept docs are proposals, not specs.

Priorities follow v0.4 §11:
- P0: reproducible environment and measurement.
- P1: FFN reduction, dimension compression, reproducing existing weight editing.
- P2: Capability Recovery, OPD, Next-Token Diff, Cross-Compute Self-Distillation.
- P3: Hardware-in-the-Loop, Learnable Architecture, Token-Level Speculation, state sharing.
- P4: Adaptive Branching Looped Intelligence, Reasoning-Level Speculation, Patch Codec.
- P5: Latent-Level Speculation, large MoE, integrated runtime. ("Large MoE" means **30–35B-class quality,
  compressed**: MOE30, kill-test-first. Only the raw 30–35B weights at 4-bit in 1–8 GB is dropped; see
  [Dropped](#dropped-proven-wrong).)

§11 names only some items. Priorities marked * are our own mapping by closest §11 item.

R27–R32 and E29–E42 take their priority from v0.5 §15 instead (P0 foundation; P1 geometric analysis and structural compression; P2 geometric representation and recovery; P3 direct geometric computation; P4 compositional and personalized intelligence; P5 advanced representation). * again marks our mapping by closest §15 item.

Status is one of: done, in progress, not started. Coverage cites the commit or result file. Status tracks work
progress only. Whether an area may get work at all is its **State** (dropped / kill-test-first / active), given with
a reason in [Kill tests and review verdicts](#kill-tests-and-review-verdicts-r01r32).

**Scheduling rule:** agents may work in parallel, but only one timing- or memory-sensitive job runs on the Mac mini at a time. Analysis, literature and code work can run alongside it.

## Research pillars

| ID | Name | One line | Priority | Status | Covered by |
|---|---|---|---|---|---|
| R01 | Semantic Compression | Smaller vocabulary, tokenizer, embedding and LM head; keeping meaning rather than rare wording | P4* (owner: next after Phase 1) | not started | — |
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
| R27 | Geometric Knowledge Representation | Hypothesis: hold concepts as geometric regions and relations (points, hyperspheres, boxes, cones) instead of independent vectors | P2* (Geometric Representation) | not started | — |
| R28 | Procedural Weight Encoding | Hypothesis: weights ≈ primitive + shared basis + local coordinates + transformation + residual, to cut storage and memory traffic | P2 | not started | — |
| R29 | Compositional Intelligence | Hypothesis: concept = base concept + transformation + relations + exceptions, removing redundancy | P4 | not started | — |
| R30 | Geometric Intelligence Codec | Hypothesis: a model codec (GIC) that stores primitives, shared bases, rules and residuals rather than plain tensors | P3* (Progressive Geometric Codec) | not started | — |
| R31 | Geometric Computing | Hypothesis: compute directly on the factorized form (e.g. W ≈ AB + R) without full reconstruction | P3 | not started | — |
| R32 | Geometric Logic Verification | Hypothesis: check logical relations (subclass, disjointness) as geometric ones, formalized in Lean | P3 | not started | — |

## Kill tests and review verdicts (R01–R32)

Owner decisions (2026-12-11):
- No freeze to ≤ 8 areas. All of R01–R32 stay in the backlog.
- Each area must pass its **kill test** before it gets real experiment time.
- R01 is the next research step, after the Phase 1 close-out and the E01-per-RAM-tier measurement.
- Drop only what is already proven wrong. Everything else stays, each with a kill test of ≤ ½ day.
- E29–E42 stay not started.

**Kill test:** the cheapest experiment that could falsify the area's central claim. Each takes ≤ ½ day on the Mac mini
and has a pass/fail rule written before it runs. No kill test has been run yet. Each one is a proposal, and its
thresholds are proposed defaults that the owner may adjust.

Quality checks use the gates in [`success-criteria.md`](success-criteria.md). "Gate 2" means:
- mean public-set drop ≤ 1 pt;
- no task drop > 2 pts;
- WikiText-2 PPL ≤ +5 %;
- own-eval pass rate ≥ the original's 95 % Wilson lower bound.

**Review verdicts:** the independent reviews of concept v0.1–v0.5 (`dev-loop/origami/reviews/`), given as Fable /
Astra / Gemini, where P = plausible, D = doubtful, W = wrong. Fable is claude-fable-5-2, Astra is gpt-6.2-astra and
Gemini is gemini-4-neon. **Source** names the falsifying experiment in a review's §4 that the kill test is taken from:
- F = Fable A1–A10;
- A = Astra ①–⑦;
- G = Gemini A1–A9.

**State** (every area has exactly one, with a reason):
- **dropped:** proven wrong by arithmetic or a published bound. No work.
  See [Dropped](#dropped-proven-wrong).
- **kill-test-first:** not proven wrong. It gets no experiment time until its kill test passes. "After Rxx" means the
  kill test waits on that area's result.
- **active:** being measured now (Phase 1) or chosen by the owner as the next step.

Areas that only Gemini called wrong (R25, R26, R27, R29, R30, R32) are kill-test-first, not dropped. Their kill
test is a desk or arithmetic check of **Gemini's specific objection** (`review-gemini-neon.md`, rows R25–R32 and the
cut list at lines 187–188). If the objection holds, the area is dropped. If it is refuted, the area keeps its
original experiment as the next step. None of these checks has been run.

| ID | State: reason | F / A / G | Kill test (≤ ½ day) | Pass / fail rule | Source |
|---|---|---|---|---|---|
| R01 | active: owner's next step after Phase 1 and E01-per-tier; its kill test runs first | P P P | Trim the vocabulary to tokens seen in a JA+EN corpus (32k and 48k), remap the embedding and the tied head, no training. | **Pass:** ≥ 18 % of params removed, Gate 2 met, token count on own-eval prompts up ≤ 5 %. **Fail:** otherwise. | G A4; F R01 |
| R02 | active: Phase 1 activation-SVD/DEIM rows are being measured | D P D | Activation-whitened SVD of the FFN matrices in layers 12–15 at the rank that keeps 80 % of their bytes, then Q4_K_M, vs plain Q4_K_M at equal file bytes. | **Pass:** better PPL or own-eval mean than plain Q4 by > 2 SE at equal bytes. **Fail:** never better. | A ③; F A3 |
| R03 | active: Phase 1 E02–E05 rows are being measured | P P D | Phase 1 E02–E05 (run), plus a random-selection + LS control at keep 0.5, plus reduction + Q4_K_M vs Q4_K_M at equal bytes. | **Pass:** some reduction + quant point beats plain quant by > 2 SE at equal bytes. DEIM survives only if DEIM + LS beats activation + LS by > 1.5 pts own-eval or > 5 % PPL at keep ≤ 0.5. **Fail:** otherwise; DEIM is dropped. | F A3, A4; A ①; G A1 |
| R04 | **dropped:** proven wrong (1/√s error; Fable W, Gemini W). See Dropped | W D W | None. Dropped as a runtime speed-up. Randomized SVD may stay as an **offline** analysis tool inside R02 / R28 (basis estimation), never on the inference path. | — | F R04; G R04; Drineas et al. 2006 |
| R05 | kill-test-first: no review says W | P P D | Entropy-code (zstd -19) the Q4_K_M GGUF; measure size and the added cold-load time. | **Pass:** ≥ 10 % smaller with ≤ 1 s added load on M4, *and* cold start is a measured problem in E01-per-tier. **Fail:** otherwise. | F R05; G R05 |
| R06 | kill-test-first: no review says W | D P P | Oracle router between two existing configs (original and keep-0.5 activation + LS) on the own eval: the upper bound of per-request routing. | **Pass:** the oracle saves ≥ 15 % time at equal own-eval pass rate. **Fail:** even the oracle saves less. | A R06; G R06 |
| R07 | kill-test-first: no review says W | D D D | Time-split personal calibration: calibrate the LS map on one own-eval category, test on held-out items of it and on the others. | **Pass:** target set + > 5 pts while other sets and PPL meet Gate 2, and break-even is < 5,000 queries. **Fail:** otherwise. Prior evidence: LS on JA task text raised own-eval in 8/8 and worsened PPL in 6/8 baseline pairs. | F A6; G A5 |
| R08 | kill-test-first: no review says W | P P P | Schema validator + constrained retry around the original model on the tool-calling eval. | **Pass:** tool exact match + ≥ 10 pts with ≤ 100 MB extra RAM. **Fail:** otherwise. | F R08; G R08 |
| R09 | kill-test-first: no review says W | P P P | Record expert traces of a small MoE (OLMoE-1B-7B class) on the own eval; replay through an LRU cache holding 25 % of experts. Its hit rates also feed MOE30's SSD-streaming route. | **Pass:** ≥ 90 % per-token hit rate. **Fail:** < 70 %. In between: measure p95 latency. | F A7; G A9 |
| R10 | kill-test-first: no review says W | P P D | Time-box ½ day to prove, in Lean 4, one property the code relies on (ridge-LS map optimality or the DEIM-map identity). | **Pass:** the proof surfaces an assumption the numeric tests miss. **Fail:** nothing new, so park R10. | F R10; G R10 |
| R11 | kill-test-first: no review says W | P P P | 30-min self-distillation LoRA on the keep-0.5 activation + LS row from the original 0.6B; measure tokens/s. | **Pass:** recovers ≥ 50 % of the own-eval gap with PPL not worse. **Fail:** < 50 %, or 50M tokens would take > 1 week. | F A9; F R11 |
| R12 | kill-test-first: no review says W | P P P | Measure decode time and peak memory for ≥ 3 candidates (Q4_K_M, Q3_K_M, keep-0.5 + Q4) at 2 thread counts on the M4, vs their bytes and FLOPs ranking. | **Pass:** measured ranking differs from the bytes/FLOPs ranking, so measurement changes a decision. **Fail:** same ranking. | A R12; F A1 |
| R13 | kill-test-first: no review says W | P D D | L0 / learned gates over FFN neurons in layers 12–15, 2 h of training, vs activation + LS at the same keep, and vs fixed structure + same-budget LoRA. | **Pass:** beats both by > 2 SE on PPL. **Fail:** otherwise. | A R13 |
| R14 | kill-test-first: no review says W | D D D | Tie layer 13 to layer 12's weights (one pair looped) in pretrained Qwen3-0.6B, no training. | **Pass:** PPL ≤ 1.25×. **Fail:** worse, which means retrofitting loops needs training beyond budget. | G R14; F R14 |
| R15 | kill-test-first: no review says W | D D D | Teach 50 facts by a 30-min LoRA vs the same facts by retrieval into the prompt; then update 10 and delete 10. | **Pass:** LoRA recall ≥ retrieval recall and no stale values reappear. **Fail:** otherwise. | A R15; G R15 |
| R16 | kill-test-first: no review says W | P P P | Pick the tool by one forward pass (log-prob of each tool name) vs generation, on the tool-calling eval. | **Pass:** tool-name accuracy ≥ generated (71.4 %) at ≤ ⅕ the latency. **Fail:** otherwise. | A R16; G R16 |
| R17 | kill-test-first: no review says W | D D D | On the M4 CPU, time a 32-token batched forward vs 32 sequential decode steps (llama.cpp). | **Pass:** ≥ 1.2× faster per token. **Fail:** < 1.2×, so block generation cannot pay on CPU. | F A8; G R17 |
| R18 | kill-test-first: no review says W | P P P | From existing outputs: count own-eval items where the original is right and the keep-0.5 row is wrong. | **Pass:** ≥ 15 % of items, enough teacher signal. **Fail:** fewer. | A R18 |
| R19 | kill-test-first: no review says W; after R14, R17 | D D D | For one layer, compare the linearized delta update f(h) + JΔ to f(h + Δ) across consecutive tokens. | **Pass:** < 1 % relative error at < 50 % FLOPs. **Fail:** otherwise. Also killed if R14 and R17 both fail. | G R19; A R19 |
| R20 | kill-test-first: no review says W | P P P | Train two LoRAs (extraction, tool calling), 1 h each; TSV-merge them. | **Pass:** the merge is within 2 pts of each separate LoRA on its task. **Fail:** otherwise. | A R20 |
| R21 | kill-test-first: no review says W | P P P | 30-min LoRA throughput run for 0.6B and 1.7B on the M4. | **Pass:** 50M tokens fit in ≤ 1 week. **Fail:** > 1 week. | F A9 |
| R22 | kill-test-first: no review says W | D D D | E19 decode penalties (repetition / no-repeat-n-gram) on the original model's conversation eval. | **Fail (R22 killed):** penalties remove ≥ 80 % of loops, so no weight patch is needed. **Pass:** otherwise; then rotation edit vs direct LoRA. | G A8; F R22 |
| R23 | kill-test-first: no review says W; after R22 | D P D | Bytes of a rotation-edit diff vs a LoRA delta for the same behavior change. | **Pass:** < 50 % of LoRA bytes at equal effect. **Fail:** otherwise. | A R23; G R23 |
| R24 | kill-test-first: no review says W | D P D | Same timing as R17, plus a draft-model run (llama.cpp speculative) on the M4 CPU. | **Pass:** ≥ 1.2× speed-up at ≤ 1.5× RAM. **Fail:** slower or > 1.5× RAM. | F A8; G A7 |
| R25 | kill-test-first: only Gemini says W | D D W | Desk check of Gemini's objection (per-branch depth / width / dimension breaks SIMD batching across branches and the shared prefix KV cache). For each of the 9 axes, decide on paper whether varying it per branch (i) changes the prompt-prefix KV (Qwen3-0.6B: 28 layers × 2 × 8 KV heads × 128 × 2 B = 112 KiB per token) or (ii) changes the matmul shapes, so branches can no longer share one batched GEMM. | **Objection holds → drop R25:** every axis changes the prefix KV or the matmul shape. **Refuted → keep:** ≥ 2 axes keep both shared; R25 narrows to them and the next step is best-of-N (N = 4) vs one branch at equal wall time on the own eval. | G R25; A ⑥ |
| R26 | kill-test-first: only Gemini says W | D P W | Desk check of Gemini's objection (branch-and-bound needs an admissible upper bound; none exists for language generation). Per own-eval category, write the best bound on a partial output's final score that never underestimates it. Then count, on existing E00 outputs, how many failing generations that bound would prune before the end. | **Objection holds → drop R26:** no admissible bound exists, or the only one is a schema / grammar check, which is R08's constrained decoding. **Refuted → keep:** a non-schema admissible bound prunes ≥ 30 % of failing generations early; next step is R26's false-prune test on R25's branches. | G R26; A R26 |
| R27 | kill-test-first: only Gemini says W | D D W | Desk check of Gemini's objection (box / hyperbolic embeddings represent explicit KGs and ontologies, not weights; LLM concept studies use SAEs, which *expand* dimension). Literature search, ≤ ½ day: any published method that stores transformer weights or activations as box / hyperbolic regions and reports fewer weight bytes at measured LM quality. | **Objection holds → drop R27 (and R32):** no such method. **Refuted → keep:** ≥ 1 such result; next step is box embeddings vs relation table + retrieval at equal bytes on one ontology QA. | G R27; A ⑦ |
| R28 | kill-test-first: no review says W | D P D | One embedding and one FFN matrix at 3.0 bpw: local basis + coordinates + residual vs Q3_K and k-means AQ, real bytes including indices. | **Pass:** lower output error than both at equal bytes. **Fail:** otherwise. | F A5; A ④; G A3 |
| R29 | kill-test-first: only Gemini says W | D D W | Desk check of Gemini's objection (GOFAI-style concept algebra with no bridge to the weights). Literature search, ≤ ½ day: any published method where composing concept primitives reconstructs a transformer's weights or activations and removes weight bytes. SAE / dictionary methods count only if they shrink bytes. | **Objection holds → drop R29:** no such method. **Refuted → keep:** next step is a testable definition (what a primitive is, how reconstruction is scored, which bytes it removes). | G R29; F R29; A R29 |
| R30 | kill-test-first: only Gemini says W; after R28 | D D W | Arithmetic check of Gemini's objection (pointer-chasing across 10 tables destroys sequential bandwidth; progressive levels need training at every truncation). For one 1024 × 3072 matrix at 3 bpw: count bytes read and dependent table lookups per GEMV for a 10-table layout, vs Q4_K_M's sequential block read. Use the M4's measured sequential bandwidth and its cache sizes (`sysctl hw`). The training half is checked by running R28 at two bit rates. | **Objection holds → drop R30:** the tables do not fit in cache, so the estimate is slower than Q4_K_M at equal bytes, or R28 needs separate training per level. **Refuted → keep:** tables fit in L2 and the estimate is ≤ Q4_K_M time. | G R30; F R30 |
| R31 | kill-test-first: no review says W | D P D | Time A(Bx) + Rx vs Q4_K_M GEMV for one 1024 × 3072 matrix on the M4, at the rank that gives equal output error. | **Pass:** faster at equal error. **Fail:** otherwise (break-even needs r ≤ 216 in fp16). | A ④; G R31 |
| R32 | kill-test-first: only Gemini says W; after R27 | D P W | Desk check of Gemini's objection (proving ball containment is trivial and says nothing about the LLM). Write the property R32 would prove in Lean and check, on paper, whether it implies any bound on the model's outputs. | **Objection holds → drop R32:** the property implies nothing about outputs. Also dropped if R27 is dropped. **Refuted → keep:** an output-level implication exists. | G R32 |
| MOE30 | kill-test-first: not proven wrong; only raw 4-bit 30–35B weights in 1–8 GB is impossible | — | Desk estimate from published expert pruning / merging and 2–3 bit MoE quantization results: smallest size per RAM tier at which a 30–35B MoE stays within the pass line. Routes: REAP-style pruning, ≈ 2-bit quant, SSD expert streaming, distillation. See [MOE30](#moe30-3035b-class-quality-compressed-kill-test-first). | **Pass:** ≥ 1 tier fits within the Gate 2 tolerances on published evidence. **Fail → drop MOE30:** no tier does. | owner 2026-12-11; A (15.25 GB) |

### Dropped (proven wrong)

Dropped means: proven wrong by arithmetic or a published bound. Nothing else is dropped.

1. **The raw 30–35B weights at 4-bit in 1–8 GB RAM.** Only this single statement is dropped. The arithmetic:
   - 30.5B params × 4 bit ÷ 8 = **15.25 GB** at plain 4-bit (Astra). At Q4_K_M (≈ 4.85 bpw) it is ≈ 18.5 GB.
   - 35B × 4 bit ÷ 8 = 17.5 GB.
   - Both exceed the 8 GB tier before the KV cache, the runtime and the OS.
   - The owner's actual goal, **30–35B-class quality compressed to a much smaller size**, is *not* dropped. It is
     MOE30 below, kill-test-first.
2. **R04 Stochastic computing as a runtime speed-up.** Monte Carlo matrix multiplication with s samples has error
   ∝ 1/√s (Drineas, Kannan & Mahoney 2006, "Fast Monte Carlo Algorithms for Matrices I"). Halving the error needs
   4× the samples, so reaching quantization-level error costs about as much as the exact GEMV, and random sampling
   also loses SIMD and cache locality. Fable and Gemini both say W; Astra says D. Randomized SVD may stay as an
   **offline** tool inside other areas (for example basis estimation in R02 / R28), never on the inference path.
3. **The "10.6×" framing in v0.5** (not an area). The v0.5 capacity model stores 10,000 × 1,024 weights in 3.87 MB,
   which is 3.87 × 10⁶ × 8 ÷ 10,240,000 = **3.02 bits per weight**.
   - Against plain 4-bit (5.12 MB) that is **≈ 1.32×** (Astra). This is the comparison that counts.
   - Against Q4_K_M as built (≈ 4.5–4.85 bpw, 5.76–6.21 MB) it is ≈ 1.5–1.6×.
   - *Comparison only, not a claim:* against fp32 (40.96 MB) it is 10.6×.
   - All three numbers are unmeasured: they assume a 5 % residual is enough.
   - The concept file `concept-update-v0.5.md` is kept byte-identical. This restatement replaces its framing everywhere
     else.

### MOE30: 30–35B-class quality, compressed (kill-test-first)

Owner's intent (2026-12-11 correction): a model with the quality of a 30–35B-class MoE, compressed to a much smaller
size. It is not the raw 30–35B weights in 1–8 GB. "MOE30" is our label; v0.4 §11 lists it only as P5 "large MoE".

- **State:** kill-test-first. Reason: not proven wrong. Only the raw 4-bit version is impossible (Dropped, item 1).
- **Possible routes** (any mix):
  - expert pruning or merging (REAP-style);
  - about 2-bit quantization;
  - streaming experts from SSD ("LLM in a flash" style; R09 measures cache hit rates on a small MoE);
  - distillation into a smaller dense model.
- **Kill test (desk estimate, ≤ ½ day; not run):** from published results on MoE expert pruning / merging and on
  2–3 bit MoE quantization, estimate the smallest size at which a 30–35B MoE keeps quality within the pass line
  (Gate 2 tolerances in `success-criteria.md`, as far as the published metrics allow). Do this for each RAM tier
  (≤ 1 GB, 2 GB, 4–8 GB), counting weights plus KV cache plus runtime, and cite every source number.
  - **Pass:** at least one tier has a published configuration (or a direct combination of two) that fits and stays
    within the tolerances. MOE30 then gets experiment time, starting at that tier.
  - **Fail → drop MOE30:** no tier fits within the tolerances on published evidence, with or without distillation.
- **PA's rough arithmetic, unverified:**
  - 30B weights at 2 bits ≈ 7.5 GB; with half the experts removed ≈ 4 GB.
  - So the 8 GB tier looks possible, and the 1–2 GB tier looks unlikely without distillation.
  - The kill test replaces these guesses with sourced numbers.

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
| E29 | Hypothesis test: intrinsic dimension of the Qwen embedding space | P1 | not started | — |
| E30 | Hypothesis test: geometric distribution of FFN weights | P1* (local subspace analysis) | not started | — |
| E31 | Hypothesis test: geometric structure of activations per task | P1* (local subspace analysis) | not started | — |
| E32 | Hypothesis test: PCA vs SVD vs local PCA compression | P1 | not started | — |
| E33 | Hypothesis test: approximation by spheres, ellipsoids and local subspaces | P1* (local subspace analysis) | not started | — |
| E34 | Hypothesis test: weight compression with shared bases and transformation rules | P2 | not started | — |
| E35 | Hypothesis test: recovering quality by adding residuals in stages | P2 | not started | — |
| E36 | Hypothesis test: matrix ops directly on the compressed form | P3 | not started | — |
| E37 | Hypothesis test: geometric knowledge representation vs plain embeddings | P2* (Geometric Representation) | not started | — |
| E38 | Hypothesis test: reconstructing unseen concepts by composing known ones | P4 | not started | — |
| E39 | Hypothesis test: subspace tuned to one user's activation distribution | P4 | not started | — |
| E40 | Hypothesis test: geometric structure combined with Next-Token Diff | P2* (distillation / Capability-Aware Recovery) | not started | — |
| E41 | Hypothesis test: reusing shared geometric computations | P3 | not started | — |
| E42 | Hypothesis test: formal verification of geometric ops in Lean | P3 | not started | — |

Phase 1 covers E01–E05. The statuses above are updated when Phase 1 results are committed.

## v0.5 additions (R27–R32, E29–E42): hypotheses only

- Every v0.5 item above is a research hypothesis. v0.5 itself says no existing implementation has been checked and no experiment has been run for R27–R32. None of E29–E42 is started, and none is part of Phase 1. Starting any of them needs the user's decision after the Phase 1 results.
- v0.5 §15: do not interrupt the FFN reduction work. The geometric work extends R02 Geometric Compression and R03 Structural Folding.
- **Assumption, not a measurement:** the v0.5 "theoretical capacity model" (10,000 × 1,024 vectors, 3.87 MB, which is 3.02 bits per weight) assumes that shared bases and local coordinates approximate the vectors with a 5 % residual. v0.5 says itself that it is not measured. **Against plain 4-bit (5.12 MB) it is ≈ 1.32× smaller** (Astra); against Q4_K_M as built it is ≈ 1.5–1.6×. *Comparison only:* v0.5's "10.6×" (90.5 % smaller) is relative to fp32 storage (40.96 MB) and is not a claim this project makes. See [Dropped](#dropped-proven-wrong), item 3.
- Plain 4-bit already gives about 8× against fp32 by bit count alone (32 / 4 bits per weight). Measured E01 file: Q4_K_M is 484,219,840 B. Against fp32 (596,049,920 params × 4 B = 2,384 MB) that is 4.9×, and against the BF16 GGUF it is 3.1×. The ratios are lower because Q4_K_M uses about 4.5–5 bits per weight and keeps some tensors at higher precision. Any future geometric or procedural codec must therefore beat **E01 at equal size and quality** (v0.5 §13 baselines), not fp32. Its total size must also count bases, rules, coordinates, residuals and metadata (v0.5 §17).

