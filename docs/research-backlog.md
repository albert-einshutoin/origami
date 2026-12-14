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
| R02 | Geometric Compression | Find the subspace that hidden states actually use (SVD/PCA/intrinsic dimension) and reduce in that basis | P1 | in progress | Phase 1 done: activation SVD/POD in E04/E05 (`results/ffn/`); no row met Gate 2 |
| R03 | Structural Folding | Fold shared structure: FFN reduction, shared bases, tensor decomposition, expert pruning | P1 | in progress | Phase 1 done: E02–E05 (`results/ffn/`); no row met Gate 2; DEIM dropped |
| R04 | Stochastic Computing | Randomized linear algebra, stochastic rounding and Monte Carlo approximations where they beat exact math | P4* | not started | — |
| R05 | Progressive Neural Codec | Model format that restores precision or capability in stages (bases plus diffs, mixed precision, entropy coding) | P4* | dropped: kill test failed (zstd -19 saves 3.18 % of the Q4_K_M GGUF < 10 %; cold start not evaluated in E01-per-tier; 2026-12-13; this file and the registered zstd settings only) | R05 kill test (`experiment-log.md`, "R05 kill test results") |
| R06 | Adaptive Computation | Spend compute by input difficulty: dynamic width, precision, routing, KV policy | P3* | not started | — |
| R07 | Personalized Adaptive Optimization | Re-optimize structure from local usage statistics, with rollback | P4* | not started; LS refit parked until R11 reports (owner decision 2026-12-14) | — |
| R08 | Cognitive Architecture | Split responsibilities across a classifier, task SLMs, tools and memory instead of one model | P4* | measured 2026-12-13 (Q8 control, no verdict): validator never triggered, no effect on the tool-calling set | Q8 (`experiment-log.md`, "Q8 results") |
| R09 | Adaptive Runtime | Expert cache, prefetch, SSD offload, CPU/GPU/NPU cooperation, kernels | P5 (integrated runtime) | not started | — |
| R10 | Formal Verification | Prove compression/equivalence/error-bound properties in Lean 4 | P5* | not started | — |
| R11 | Adaptive Capability Recovery | Recover lost capability by focusing training on where the compressed model fails most (OPD-style) | P2 | not started; LS (least-squares refit) is kept as R11's initialisation (owner decision 2026-12-14, 「単独は閉じてR11に回す (Recommended)」) | — |
| R12 | Hardware-in-the-Loop Optimization | Choose architecture by measured device cost, not FLOPs or parameter counts | P3 | not started | — |
| R13 | Learnable Architecture | Treat structure (ranks, widths, kept neurons) as learnable parameters | P3 | not started | — |
| R14 | Adaptive Looped Intelligence | Reuse shared weights across loops; choose the loop count per input | P4* | ended (FAIL, owner decision 2026-12-14): looping layer 12 is worse than removing layer 13 (step 1, 9f0c57b); the kill-test PASS came from layer 13 being removable, not from looping | R14 (`experiment-log.md`, "R14 kill test results", "Owner decisions on R14", "R14 closed: ended as FAIL") |
| R15 | Adaptive Weight Memory | Combine external memory with weight-based memory (for example documents to LoRA) | P4* | not started | — |
| R16 | Non-Autoregressive Decision Architecture | Make decisions (classify, route, choose a tool) without token-by-token generation | P3* | dropped: killed by Q8 (FAIL on E00 and E01, 2026-12-13) | Q8 (`experiment-log.md`, "Q8 results") |
| R17 | Adaptive Generation Architecture | Block diffusion plus looped generation (Basil-style) as an alternative to AR decoding | P4* | not started | — |
| R18 | Cross-Compute Self-Distillation | Distil a model's high-compute setting into its own low-compute setting | P2 | dropped: kill test failed (teacher signal 6/78 = 7.7 % < 15 %, 2026-12-13; this student row and own eval only) | R18 kill test (`experiment-log.md`, "R18 kill test results") |
| R19 | Recurrent State Compression & Reuse | Carry over and compress internal state between iterations | P3 (state sharing) | not started | — |
| R20 | Task-Aware Structural Merging | Merge task-specific models through shared singular vectors | P4* | not started | — |
| R21 | Resource-Efficient Training | Training recipes that fit a personal PC budget | P3* | not started | — |
| R22 | Transferable Intelligence Patch | Port weight edits, SFT or RL gains between models (Weight Edit Files, Rotation Editing) | P1 (weight editing reproduction) | dropped: killed by E19-1 (2026-12-11) | E19-1 (`results/e01_tiers/`) |
| R23 | Intelligence Patch Codec | Store capability changes as inspectable, mergeable diff files | P4 | not started | — |
| R24 | Adaptive Speculative Reasoning | Generate and verify candidates speculatively at the token, reasoning or latent level | P3 (token) / P4 (reasoning) / P5 (latent) | not started | — |
| R25 | Adaptive Branching Looped Intelligence | Vary the number of reasoning paths along with depth, precision and width | P4 | dropped: kill test failed at step 0 (0/17 = 0 % of the original's tool + extraction failures validator-detectable < 20 %, 2026-12-13; this model and own eval only) | R25 step 0 (`experiment-log.md`, "R25 step 0 results") |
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
- Phase 1 post-mortem (2026-12-11, verbatim: 「現段階で2者一致のところはやめるでいいよ それ以外は進めたいかな」): end the items where Fable and Astra agree; keep the rest going. See [Phase 1 post-mortem](#phase-1-post-mortem-owner-decision-2026-12-11) for the ended list, what stays open and the queue.
- Gate 2 follow-up (2026-12-11, prospective): Fable P7 decided as "the Gate 1 size reference is the smallest existing quantization that passes Gate 2" (found by QR; E01 Q4_K_M stays the comparator with its Gate 2 FAIL shown). Astra's own-eval rule decided: absolute floors per category + 5 pp paired non-inferiority margin, ≥ 200 items per category; the floor values are frozen 2026-12-11 (conversation 30 %, extraction 60 %, tool calls 35 %; eval v2 baseline of the original BF16, no QR candidate scored before the freeze). R11's carried-over "≥ half" is replaced. See `experiment-log.md`, "Owner decision 2".
- Gate 2 per-task correction (owner decision 2026-12-14, verbatim 「補正を入れる (Recommended)」; forward-only, no finished verdict is re-scored): a public task FAILs Gate 2's per-task rule only when its drop is significantly above 2.0 pts after a Holm-Bonferroni step-down over the six public tasks of one verdict (one-sided 2.5 % family-wise; strictest step 0.025/6 = 0.004167, z 2.638). Pre-registered in `experiment-log.md`, "Gate 2 per-task multiple-comparison correction", before any verdict uses it.

**Kill test:** the cheapest experiment that could falsify the area's central claim. Each takes ≤ ½ day on the Mac mini
and has a pass/fail rule written before it runs. No kill test has been run yet. Each one is a proposal, and its
thresholds are proposed defaults that the owner may adjust.

Quality checks use the gates in [`success-criteria.md`](success-criteria.md). "Gate 2" means:
- mean public-set drop ≤ 1 pt;
- no task drop > 2 pts (from 2026-12-14, forward-only: a task FAILs only when its drop is significantly above 2 pts after Holm over the six public tasks; `experiment-log.md`, "Gate 2 per-task multiple-comparison correction");
- WikiText-2 PPL ≤ +5 %;
- own-eval pass rate ≥ the original's 95 % Wilson lower bound.

**Review verdicts:** the independent reviews of concept v0.1–v0.5 (`dev-loop/origami/reviews/`), given as Fable /
Astra / Gemini, where P = plausible, D = doubtful, W = wrong. Fable is claude-fable-5-2, Astra is gpt-6.2-astra and
Gemini is gemini-4-neon. **Source** names the falsifying experiment in a review's §4 that the kill test is taken from:
- F = Fable A1–A10;
- A = Astra ①–⑦;
- G = Gemini A1–A9.

**State** (every area has exactly one, with a reason):
- **dropped:** proven wrong by arithmetic, a published bound or a failed kill test. No work.
  See [Dropped](#dropped-proven-wrong).
- **kill-test-first:** not proven wrong. It gets no experiment time until its kill test passes. "After Rxx" means the
  kill test waits on that area's result.
- **active:** being measured now or chosen by the owner as the next step.

**Re-review of the questioned items (2026-12-11).** R25, R26, R27, R29, R30, R32 (first called W only by Gemini)
and MOE30 (MoE-Q) were re-reviewed by Fable, Astra and Gemini, each without seeing the others' answers
(`dev-loop/origami/reviews/rereview-questioned.md` and `reviews/rereview/`). **No reviewer now rates any of them
wrong**; Gemini withdrew all its W verdicts. As of 2026-12-11, all seven stayed **kill-test-first** (R25 was dropped later, on 2026-12-13; see its row). For these seven rows:
- the F / A / G column shows the **re-review** verdicts;
- the kill test is one concrete ≤ ½-day proposal from a re-review, cited in the Source column, and it replaces the
  earlier desk check of Gemini's objection;
- only the sub-claims settled by arithmetic are dropped (see [Dropped](#dropped-proven-wrong), item 4).

**Candidate merges, only after the kill test passes:** R29 → R01, R30 → R05 (lapsed: R05's kill test failed on 2026-12-13), R32 → R10. Until then they are notes,
not changes; each area keeps its own row.

Kill tests run so far: R01 (Q3, failed 2026-12-12, 48aaf11; ended), R16 (Q8, failed 2026-12-13; dropped), R18 (failed 2026-12-13; dropped), R25 (step 0, failed 2026-12-13; dropped), R05 (failed 2026-12-13; dropped), R14 (kill test passed 2026-12-14; step 1 loop vs skip failed, 9f0c57b; ended) and R22 (E19-1, failed 2026-12-11; dropped). R03's kill test ran in part: the Phase 1 rows (E02–E05) ran and its DEIM part was dropped by its rule; its random control and equal-bytes test have not run, and it stays kill-test-first. R08 was measured as a Q8 control, with no verdict. R02 was parked (owner decision 2026-12-13); its kill test (Q7) was not run. R04 was dropped by a published bound, not by a kill test. The others have not been run.

| ID | State: reason | F / A / G | Kill test (≤ ½ day) | Pass / fail rule | Source |
|---|---|---|---|---|---|
| R01 | **ended (FAIL; `experiment-log.md`, "Q3 results", 48aaf11)**: owner pick 2 A, 2026-12-12 ("Owner picks: 1a A, 1b A, 1c A, 2 A."); nothing re-run. Before: active, the owner's next step after Phase 1 and E01-per-tier; its kill test ran first | P P P | Trim the vocabulary to tokens seen in a JA+EN corpus (32k and 47,161; 47,161 replaces 48k by owner decision 2026-12-11), remap the embedding and the tied head, no training. | **Pass:** ≥ 18 % of params removed, Gate 2 met, token count on own-eval prompts up ≤ 5 %. **Fail:** otherwise. **Wording (Q1(c) confirmed 2026-12-11; not a new target):** a 48k vocabulary removes 17.855965 % of the weights, below the 18 % here (Fable); the largest vocabulary reaching 18 % is 47,161. 48k misses 18 % by arithmetic; reported to the owner; not ended or re-targeted. **Owner decision 2026-12-11:** the 18 % target stays and the 48k arm runs at 47,161 tokens; the 32k arm and every other condition are unchanged; Fable's restatement is ≤ 47,161 tokens or a file-bytes rule, and Astra's is raw-text NLL per byte if the tokenizer changes. The 18 % target is unchanged; if R01 fails by arithmetic, report to the owner first. Q2 (E01-R step 0 + arm T) runs before R01: Q1(a) confirmed the duplicate vocabulary matrix (Q2 not yet run). **Pre-registration:** `experiment-log.md`, "Q3 pre-registration (owner decisions 2026-12-11)" (owner decisions 2026-12-11 on corpus, cut/fill, always-kept tokens, prompt-token counting and base file; for R01 only, Gate 2's WikiText-2 check uses NLL per byte at the unchanged 1.05× on byte-level PPL: exp(c − b) ≤ 1.05, not c ≤ 1.05 × b). | G A4; F R01 |
| R02 | **parked** (owner decision 2026-12-13, Q7 not run): not testable as pre-registered; best-case shrink 0.26–1.5 %. kill-test-first: Phase 1 done, no row met Gate 2; the equal-bytes test vs Q4_K_M is not run | D P D | Activation-whitened SVD of the FFN matrices in layers 12–15 at the rank that keeps 80 % of their bytes, then Q4_K_M, vs plain Q4_K_M at equal file bytes. | **Pass:** better PPL or own-eval mean than plain Q4 by > 2 SE at equal bytes. **Fail:** never better. **Queue:** Fable's SVD check from the saved Gram ran as Q1(e) (2026-12-11): unclear, not closed. Rank-614 `down_proj` error 12.0–13.0 % (all) / 14.2–15.8 % (held-out); weights cut 0.4233 % (down only) or 1.2699 % (all three FFN matrices); the byte-matched LS keep points (0.933 / 0.799) lie outside the saved 0.125–0.75, so SVD vs LS is undecided. Q7 is not run, so this kill test is not queued. Fable (END by arithmetic: ceiling 1.27 % of the weights) and Astra (CONTINUE) disagree, so R02 is not ended. | A ③; F A3 |
| R03 | kill-test-first: Phase 1 done, no row met Gate 2; DEIM part dropped by its rule (that drop and the DEIM map, DEIM + LS and magnitude slice as FFN candidates: ended per owner 2026-12-11 (Fable+Astra agree)); random control and equal-bytes test not run; equal-bytes question queued as Q4 (slope check) and Q6 (test A); Q6 ran Untested and is closed (INCONCLUSIVE-closed, owner decision 2026-12-14, no rerun), so the equal-bytes question stays open with no test queued | P P D | Phase 1 E02–E05 (run), plus a random-selection + LS control at keep 0.5, plus reduction + Q4_K_M vs Q4_K_M at equal bytes. | **Pass:** some reduction + quant point beats plain quant by > 2 SE at equal bytes. DEIM survives only if DEIM + LS beats activation + LS by > 1.5 pts own-eval or > 5 % PPL at keep ≤ 0.5. **Fail:** otherwise; DEIM is dropped. | F A3, A4; A ①; G A1 |
| R04 | **dropped:** proven wrong (1/√s error; Fable W, Gemini W). See Dropped | W D W | None. Dropped as a runtime speed-up. Randomized SVD may stay as an **offline** analysis tool inside R02 / R28 (basis estimation), never on the inference path. | — | F R04; G R04; Drineas et al. 2006 |
| R05 | **dropped: kill test failed, 2026-12-13 (`experiment-log.md`, "R05 kill test results")**: `zstd -19 -T1` gives 468,834,264 B from 484,219,840 B (ratio 0.96823, 3.18 % smaller), below the 10 % bar (clause A fails); the added load, warm page cache only, is a median 0.516 s ≤ 1 s (clause B passes); E01-per-tier has no independent load-time metric (its llama-server logs hold load start/end lines, but the cache state cannot be told from them), so whether cold start is a problem was not evaluated and clause C fails. The hypothesis was not supported. Shown only for this one file: the registered `zstd -19 -T1` (and the reference `--long=27`) did not reach 10 %; other coders and representations were not tested. Before: kill-test-first: no review says W | P P D | Entropy-code (zstd -19) the Q4_K_M GGUF; measure size and the added cold-load time. | **Pass:** ≥ 10 % smaller with ≤ 1 s added load on M4, *and* cold start is a measured problem in E01-per-tier. **Fail:** otherwise. | F R05; G R05 |
| R06 | kill-test-first: no review says W | D P P | Oracle router between two existing configs (original and keep-0.5 activation + LS) on the own eval: the upper bound of per-request routing. | **Pass:** the oracle saves ≥ 15 % time at equal own-eval pass rate. **Fail:** even the oracle saves less. **Wording (Q1(d) unclear 2026-12-11; not a new target):** Fable's arithmetic says the router can save at most 2.3 % of decode time. Q1 found ≤ 1.69 % decode / 1.938 % e2e on the saved fixed inputs, but the own-eval outputs have no per-request timing, so neither the 2.3 % bound nor the 15 % shortfall is established. Rule unchanged; R06 stays open; if a later check confirms a shortfall, report to the owner before closing. | A R06; G R06 |
| R07 | kill-test-first: no review says W. **LS refit parked until R11 reports** (owner decision 2026-12-14, verbatim 「Bは残しR07は保留 (Recommended)」) | D D D | Time-split personal calibration: calibrate the LS map on one own-eval category, test on held-out items of it and on the others. | **Pass:** target set + > 5 pts while other sets and PPL meet Gate 2, and break-even is < 5,000 queries. **Fail:** otherwise. Prior evidence: LS on JA task text raised own-eval in 8/8 and worsened PPL in 6/8 baseline pairs. | F A6; G A5 |
| R08 | **measured (Q8 control, no verdict; `experiment-log.md`, "Q8 results")**: 2026-12-13, 200/200 first outputs passed V1–V7 on E00 and E01, 0 retries, exact change 0; no effect on this set, since the failures are missing calls. Extra RAM (≈ 417 / 397 MiB) is the peak-RSS difference of two verbose paths, not a validator cost. Before: kill-test-first, no review says W | P P P | Schema validator + constrained retry around the original model on the tool-calling eval. | **Pass:** tool exact match + ≥ 10 pts with ≤ 100 MB extra RAM. **Fail:** otherwise. **Post-mortem note:** both reviews find the real weakness is the **missed call** (no call where one is expected: original 8 of 24, E01 18 of 24; Fable), not format. Fable: a validator can repair at most 1 item (+3.6 pts) on the Phase 1 eval. Runs as Q8 with R16. | F R08; G R08 |
| R09 | kill-test-first: no review says W | P P P | Record expert traces of a small MoE (OLMoE-1B-7B class) on the own eval; replay through an LRU cache holding 25 % of experts. Its hit rates also feed MOE30's SSD-streaming route. | **Pass:** ≥ 90 % per-token hit rate. **Fail:** < 70 %. In between: measure p95 latency. | F A7; G A9 |
| R10 | kill-test-first: no review says W | P P D | Time-box ½ day to prove, in Lean 4, one property the code relies on (ridge-LS map optimality or the DEIM-map identity). | **Pass:** the proof surfaces an assumption the numeric tests miss. **Fail:** nothing new, so park R10. | F R10; G R10 |
| R11 | kill-test-first: no review says W. **LS kept as R11's initialisation** (owner decision 2026-12-14, verbatim 「単独は閉じてR11に回す (Recommended)」; forward-only): the standalone LS line (1e, H11′, Q5) and Q6 are closed INCONCLUSIVE with no rerun (`experiment-log.md`, "LS standalone line closed"); R11 is not ended. Test B keeps its LS refit only as a recovery control inside R11, and R07's LS refit is parked until R11 reports (owner decision 2026-12-14, verbatim 「Bは残しR07は保留 (Recommended)」) | P P P | 30-min self-distillation LoRA on the keep-0.5 activation + LS row from the original 0.6B; measure tokens/s. Control: plain quantization at equal bytes. Gated on R21's throughput. Astra's test B (one LS refit as the recovery control, no LoRA; the LS refit is a control inside R11 only, owner decision 2026-12-14) runs inside R11 only on a reproducible tool deficit ≥ 10 pp. | **Target restated 2026-12-11 (Fable's restatement):** the old target ("recovers ≥ 50 % of the own-eval gap") had no gap to recover on this row (49 vs 47 of 78). **Rule fixed 2026-12-11 under the prospective procedure** (Fable §7 R11 endpoints and control; Astra 1e precondition; the carried-over "recover ≥ half of the drop" is dropped). **Precondition:** a PPL deficit is confirmed on development windows disjoint from the scoring windows: the paired 95 % lower bound of the PPL ratio vs E00 is above ×1.045 (×1.092 is the saved sweep's observed value, not a value to reproduce). Upper bound ≤ ×1.045: target already met, stop. Lower bound ≤ ×1.045 < upper bound: stop, deficit not confirmed (INCONCLUSIVE). **Pass:** PPL ≤ ×1.045 of E00 (paired per-window upper bound); paired public-mean drop vs E00 PASSes (1.0-pt margin, stage A → B); against the plain-quant control at equal bytes, paired mean NLL lower and public mean not worse by a FAIL; R21 ≤ 1 week for 50M tokens. **Fail:** any of these FAILs (including "no recovery advantage" over the control), or R21 > 1 week. **Inconclusive:** otherwise. Full text: `experiment-log.md`, "Owner decision 2". | F A9; F R11; Fable post-mortem §7 |
| R12 | kill-test-first: no review says W | P P P | Measure decode time and peak memory for ≥ 3 candidates (Q4_K_M, Q3_K_M, keep-0.5 + Q4) at 2 thread counts on the M4, vs their bytes and FLOPs ranking. | **Pass:** measured ranking differs from the bytes/FLOPs ranking, so measurement changes a decision. **Fail:** same ranking. | A R12; F A1 |
| R13 | kill-test-first: no review says W | P D D | L0 / learned gates over FFN neurons in layers 12–15, 2 h of training, vs activation + LS at the same keep, and vs fixed structure + same-budget LoRA. | **Pass:** beats both by > 2 SE on PPL. **Fail:** otherwise. **Owner decision 2026-12-14:** the "2 h of training" is replaced by an equal budget of 4,194,304 training tokens per trained arm, the 2 SE margin is judged on the mean NLL per window, and the first session's GPU and CUDA/torch versions are fixed (`experiment-log.md`, "R13 pre-run amendment 3: Owner decisions (2026-12-14)"). | A R13 |
| R14 | **ended (FAIL, final; `experiment-log.md`, "R14 closed: ended as FAIL", 9f0c57b)**: owner decision 2026-12-14 to stop R14, after an independent review found no realistic prospect of improvement. Reason: step 1 (pre-registered 3380504) found 「層13を削除すると元モデルよりPPLが8.22%上昇、層12を2回通すと削除時よりさらに7.40%上昇、繰り返しによる改善は認められなかった」 (NLL_tied − NLL_skip paired 95 % [+0.0665, +0.0763] nats per token > 0). Nothing re-run. R19's "R14 and R17 both fail" clause also needs R17, which has not run; R19 is unchanged. Before: active: owner decision 2026-12-14 (`experiment-log.md`, "Owner decisions on R14"), Q-A 「次の段階に進める (Recommended)」: the next step is scoped and pre-registered before anything runs (a draft proposal with 3 options is in that entry, not adopted). Q-B 「注意として記録だけ (Recommended)」: the norms-untied control (ratio 10.05, paired 95 % [9.05, 11.15]) is a caution only, its cause not investigated unless norm handling matters for the next step. Before: **kill test passed, 2026-12-14 (`experiment-log.md`, "R14 kill test results")**: every block weight of layer 13 tied to layer 12 in pretrained Qwen3-0.6B, no training, cpu/fp32, first 40 WikiText-2 windows: PPL 22.720 vs the committed original 19.546, ratio 1.162 ≤ 1.25 (paired 95 % [1.154, 1.171]). Descriptive, flagged for the owner: keeping layer 13's own norm vectors while tying only the projections gives 10.0× (PPL 196). One pair, one model, PPL only; 1.16× is outside Gate 2's 1.05×. Since R14 passed, R19's "R14 and R17 both fail" clause cannot trigger. Before: kill-test-first, no review says W | D D D | Tie layer 13 to layer 12's weights (one pair looped) in pretrained Qwen3-0.6B, no training. | **Pass:** PPL ≤ 1.25×. **Fail:** worse, which means retrofitting loops needs training beyond budget. | G R14; F R14 |
| R15 | kill-test-first: no review says W | D D D | Teach 50 facts by a 30-min LoRA vs the same facts by retrieval into the prompt; then update 10 and delete 10. | **Pass:** LoRA recall ≥ retrieval recall and no stale values reappear. **Fail:** otherwise. | A R15; G R15 |
| R16 | **dropped: kill test failed 2026-12-13 (Q8, FAIL on E00 and on E01; `experiment-log.md`, "Q8 results")**: the pick is slower than generation (time ratio 1.38× / 1.85×, bar 0.2×) and every discordant pair favours generation (10–0 / 16–0). Before: kill-test-first, no review says W | P P P | Pick the tool by one forward pass (log-prob of each tool name) vs generation, on the tool-calling eval. | **Pass:** tool-name accuracy ≥ generated (71.4 %) at ≤ ⅕ the latency. **Fail:** otherwise. **Post-mortem note:** the failure is the missed call (original 8 of 24, E01 18 of 24), not the tool name. "Always call" already meets the bar (24/28); a second condition on no-call items is an open owner question. Runs as Q8: score call / no-call, tool name and arguments separately, on E00 and E01, with no-call items. | A R16; G R16 |
| R17 | kill-test-first: no review says W | D D D | On the M4 CPU, time a 32-token batched forward vs 32 sequential decode steps (llama.cpp). | **Pass:** ≥ 1.2× faster per token. **Fail:** < 1.2×, so block generation cannot pay on CPU. | F A8; G R17 |
| R18 | **dropped: kill test failed 2026-12-13 (`experiment-log.md`, "R18 kill test results")**: original right and the keep-0.5 activation + LS row wrong on 6/78 = 7.7 % of own-eval items (6/47 = 12.8 % of the original's right items), below the 15 % bar; the hypothesis of enough teacher signal (≥ 15 % of items) was not supported. This rules out R18 only for this student row and this own eval, not distillation in general. Fable's 6/78 and 16/78 (no-LS slice, descriptive) reproduce. Before: kill-test-first, no review says W | P P P | From existing outputs: count own-eval items where the original is right and the keep-0.5 row is wrong. | **Pass:** ≥ 15 % of items, enough teacher signal. **Fail:** fewer. **Row (named 2026-12-11):** keep-0.5 activation + LS, the R11 student. | A R18 |
| R19 | kill-test-first: no review says W; after R14, R17 | D D D | For one layer, compare the linearized delta update f(h) + JΔ to f(h + Δ) across consecutive tokens. | **Pass:** < 1 % relative error at < 50 % FLOPs. **Fail:** otherwise. Also killed if R14 and R17 both fail. | G R19; A R19 |
| R20 | kill-test-first: no review says W | P P P | Train two LoRAs (extraction, tool calling), 1 h each; TSV-merge them. | **Pass:** the merge is within 2 pts of each separate LoRA on its task. **Fail:** otherwise. | A R20 |
| R21 | kill-test-first: no review says W | P P P | 30-min LoRA throughput run for 0.6B and 1.7B on the M4. | **Pass:** 50M tokens fit in ≤ 1 week. **Fail:** > 1 week. | F A9 |
| R22 | dropped: kill test failed 2026-12-11 (E19-1: DRY removes 91 % of the original BF16's conversation loops, 89 → 8 in 200, with no harm) | D D D | E19 decode penalties (repetition / no-repeat-n-gram) on the original model's conversation eval. | **Fail (R22 killed):** penalties remove ≥ 80 % of loops, so no weight patch is needed. **Pass:** otherwise; then rotation edit vs direct LoRA. | G A8; F R22 |
| R23 | kill-test-first: no review says W; after R22 | D P D | Bytes of a rotation-edit diff vs a LoRA delta for the same behavior change. | **Pass:** < 50 % of LoRA bytes at equal effect. **Fail:** otherwise. | A R23; G R23 |
| R24 | kill-test-first: no review says W | D P D | Same timing as R17, plus a draft-model run (llama.cpp speculative) on the M4 CPU. | **Pass:** ≥ 1.2× speed-up at ≤ 1.5× RAM. **Fail:** slower or > 1.5× RAM. | F A8; G A7 |
| R25 | **dropped: kill test failed at step 0, 2026-12-13 (`experiment-log.md`, "R25 step 0 results")**: 0 of the original's 17 failed tool + extraction items (Phase 0 cpu/fp32, saved greedy outputs) are flagged by the registered output + schema validator (R08's V1–V7 + extraction X1–X4), below the 20 % bar; every failed output parses and fits its schema (6 wrong extraction values, 8 missed calls, 3 wrong arguments). The hypothesis was not supported; by the pre-registered rule R25 stopped at step 0, and N = 4 was not measured. This rules out R25's narrow version only for this model and own eval. Before: kill-test-first: re-review 0 W; exact prefix-KV sharing across differing branches dropped (Dropped, item 4) | D D D | Narrow version: a fixed shared prefix, branches differ only after the fork. **Step 0** (10 min, no model run): in the Phase 0 per-item outputs, count the failed tool-calling and extraction items that are unparseable or schema-invalid. **Step 1:** Qwen3-0.6B on the 53 tool + extraction items: N = 1 greedy vs N = 4 (temperature 0.7) with validator filter and majority vote; also stock Qwen3-1.7B Q4_K_M greedy on the same items, since N = 4 costs ≈ 4× decode tokens. Extra KV for 4 branches × 128 tokens is ≈ 59 MB. About 3 h. | **Fail at step 0:** < 20 % of the failures are detectable by a validator. **Pass:** paired gain significant (exact McNemar p < 0.05, ≈ 6 net fixes on 53 items) **and** N = 4 on the 0.6B scores ≥ the 1.7B. **Fail:** anything else. | Fable re-review (R25) |
| R26 | kill-test-first: re-review 0 W | D P P | Narrow version: constraint pruning plus a risk-controlled escalate / abstain threshold (no bound on semantic correctness; all three agree). ≥ 1,000 items with per-item correctness and a confidence score from the 0.6B: the Phase 0 public multiple-choice set, confidence = margin between the top two answer logits (re-run one benchmark if not stored). 100 random 50/50 calibration / test splits. e₀ = error when answering everything; α = 0.3·e₀ on the loss "answered and wrong"; choose the smallest λ with (n/(n+1))·R̂(λ) + 1/(n+1) ≤ α. About 3 h. | **Pass:** averaged over splits, test loss ≤ α, the model answers ≥ 50 % of test items, and its error on them is ≤ 0.6·e₀. **Fail:** coverage < 50 % at that α; the confidence signal is too weak to schedule on. | Fable re-review (R26) |
| R27 | kill-test-first: re-review 0 W | D D D | Narrow version: box / hyperbolic embeddings only in external structured memory (R08 M3) or R16 routing, never weight compression (all three agree). Build a 500–1,000-node Japanese concept / note / tool hierarchy (or a Japanese WordNet subset). Train 8- and 16-dim Poincaré / box embeddings; compare with 64- and 128-dim INT8 Euclidean embeddings and a SQLite adjacency + FTS5 table. Measure index RAM, median query latency, and held-out parent / child / sibling MRR and Hits@3 on seen and unseen links. About 1–2 h. | **Pass:** geometric ≥ Euclidean accuracy at ≤ 0.25× its memory **and** beats SQLite + FTS5 by ≥ 5 pts on incomplete-link queries. **Fail:** SQLite + FTS5 or small INT8 Euclidean embeddings match or beat it on both memory and accuracy, or geometric queries are slower with no quality gain. | Gemini re-review (R27) |
| R28 | kill-test-first: no review says W | D P D | One embedding and one FFN matrix at 3.0 bpw: local basis + coordinates + residual vs Q3_K and k-means AQ, real bytes including indices. | **Pass:** lower output error than both at equal bytes. **Fail:** otherwise. | F A5; A ④; G A3 |
| R29 | kill-test-first: re-review 0 W | D D D | Narrow version: codebook plus sparse-exception coding of the embedding matrix (151,936 × 1,024). Product-residual VQ: groups of 8 dims, 256 codewords per group, S stages fitted greedily by k-means (S = 2, 3 → 2, 3 bpw; codebooks < 2 MB). Keep the worst-reconstructed 1 % of rows at 8 bits as exceptions and count their bytes. Baseline: 4-bit scalar quantization of the same matrix. Measure PPL with only this matrix swapped, on the Phase 0 harness. About 4 h CPU, no training. | **Pass:** S = 3 plus exceptions (≈ 25 % fewer bytes) gives PPL ≤ 1.01 × the baseline's; then candidate merge into R01. **Fail:** anything else; drop R29 as an area (nothing is left that R01 does not cover). | Fable re-review (R29) |
| R30 | kill-test-first: re-review 0 W | D D D | Narrow version: a progressive weight format inside GGUF (BitStack / Any-Precision style), not the 10-table format. In the existing container, lay out one FFN matrix as a coarse quantized block followed by an extra residual block, and evaluate only those 2 levels. Control: a standalone quantization with the same total bytes at each level. Measure, on 256 unseen activations, relative squared output error, median batch-1 time, and which blocks were actually read; count metadata and indices. About 4 h. | **Pass:** the coarse level reads 0 residual bytes, the extra level lowers the error, and both levels are within 1.05 × the matched control's error and 1.10 × its time; then candidate merge into R05. **Fail:** anything else. A pass does not yet justify a new format or 5 levels. | Astra re-review (R30) |
| R31 | kill-test-first: no review says W | D P D | Time A(Bx) + Rx vs Q4_K_M GEMV for one 1024 × 3072 matrix on the M4, at the rank that gives equal output error. | **Pass:** faster at equal error. **Fail:** otherwise (break-even needs r ≤ 216 in fp16). | A ④; G R31 |
| R32 | kill-test-first: re-review 0 W | D P D | Narrow version: machine-checked verification of exact algebraic transforms (fold into R10); EL++ / ontology checks only if R27 passes for an external M3 KB. Take one transform already in the code: the Gram-matrix output-error identity in `origami.ffn` (‖M H_Sᵀ − W_d Hᵀ‖²_F = tr(W G Wᵀ − 2 M G_S Wᵀ + M G_SS Mᵀ)). Time-box 2 h to formalize it in Lean 4 and 1 h to write a randomized property test of the Python implementation in fp64 / fp32 / bf16. Compare defects and missing preconditions found (singular G_SS, NaN, bf16 drift, byte-count off-by-one). About 3 h. | **Pass:** the Lean formalization finishes within 2 h and surfaces ≥ 1 real precondition or bug that the unit / property tests missed; then candidate merge into R10. **Fail:** Lean takes > 2 h to restate textbook linear algebra with no defect found, while the property test finds real float / conditioning failures; Lean stays deferred until a compression pass wins. | Gemini re-review (R32) |
| MOE30 | kill-test-first: re-review 0 W; fully resident on 1–4 GB and full 2-bit resident at 8 GB dropped (Dropped, item 4) | D D P | Narrow version: 8 GB tier with NVMe, REAP 50 % + ≈ 2.3–2.5 bit (all three). Existing GGUF files, no training: Qwen3-30B-A3B IQ2_XXS (8.15 GB, the published file closest to 2.0 bits) vs stock Qwen3-8B Q4_K_M (≈ 5 GB) and Qwen3-4B Q4_K_M (≈ 2.5 GB). Same llama.cpp harness, thinking off, greedy. Run the own eval (78 items) and a 500-item subset of the Phase 0 Japanese multiple-choice benchmark. The Mac mini's 32 GB holds every file, so this measures quality, not paging. About ½ day including downloads. See [MOE30](#moe30-3035b-class-quality-compressed-kill-test-first). | **Pass:** the 2-bit 30B beats the 8B on the 500 items by > 2 standard errors of the paired difference (≈ 5 pts) and is not worse on the own eval. **Fail:** a tie or a loss; drop the "2-bit" and "pruning + 2-bit" routes (removing experts on top can only lower quality); only streaming a 4-bit model remains. | Fable re-review (MoE-Q, T1) |

### Dropped (proven wrong)

Dropped means: proven wrong by arithmetic, a published bound or a failed kill test. Nothing else is dropped.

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
3. **The "10.6×" framing in v0.5** (not an area; it is ≈ 1.32× vs plain 4-bit). The v0.5 capacity model stores 10,000 × 1,024 weights in 3.87 MB,
   which is 3.87 × 10⁶ × 8 ÷ 10,240,000 = **3.02 bits per weight**.
   - Against plain 4-bit (5.12 MB) that is **≈ 1.32×** (Astra). This is the comparison that counts.
   - Against Q4_K_M as built (≈ 4.5–4.85 bpw, 5.76–6.21 MB) it is ≈ 1.5–1.6×.
   - *Comparison only, not a claim:* against fp32 (40.96 MB) it is 10.6×.
   - All three numbers are unmeasured: they assume a 5 % residual is enough.
   - The owner's text in `concept-update-v0.5.md` is unchanged. Two marked editor's notes (2026-12-11, owner
     approved) point from its "10.6倍" and from its §0 to this restatement (≈ 1.32× vs plain 4-bit).
4. **Settled sub-claims from the re-review** (the areas themselves stay kill-test-first):
   - **R25: exact prefix-KV sharing across branches that differ in width, dimension or precision.** A prefix's K/V
     are a function of the weights, width, dimension and precision that computed them. A branch with a different
     one computes different K/V for the same tokens (different shapes when the dimension differs), so reusing the
     stored cache is not exact. Fable, Astra and Gemini all accept this part of Gemini's objection. Sharing one
     prefix computed at a fixed configuration, with branches differing only after the fork, is not affected.
   - **MOE30: a fully resident MoE on the 1–4 GB tiers.** The smallest candidate, 50 % REAP + ≈ 2.3 bit, needs
     ≈ 4.6–5.2 GB (Gemini; embeddings, attention and routers are not halved and stay at 4–6 bits). Even the pure
     2.0-bit payload is ≈ 4.0 GB (Fable). A 4 GB device has ≈ 2.5–3.0 GB free after the OS, runtime and KV cache.
   - **MOE30: the full (unpruned) 2-bit model fully resident at 8 GB.** ≈ 8.5–10 GB (Gemini, same reason). The
     published 2-bit-class files are 8.15 GB (IQ2_XXS) and 10.9–11.3 GB (Q2_K) (Fable). Either is at or above the
     tier's total RAM before the OS and KV cache.
5. **R22 Transferable Intelligence Patch.** Its kill test E19-1 failed on 2026-12-11: on the original Qwen3-0.6B
   (BF16), the DRY decode penalty cut the conversation loops from 89 to 8 in 200 items (−91.01 %, above the 80 %
   kill line) with no harm (pass rate 61.5 % vs 39.0 %, E19-3), so no weight patch is needed for it. See
   `experiment-log.md`, "E01 per RAM tier and E19", Results.
6. **R16 Non-Autoregressive Decision Architecture.** Its kill test, Q8, failed on 2026-12-13 on both arms (E00
   and E01). Picking the tool by K + 1 prefill scoring took 1.38× (E00) and 1.85× (E01) the wall time of
   generation, against a bar of 0.2×. It also lost accuracy: every discordant pair favoured generation (10–0 and
   16–0). See `experiment-log.md`, "Q8 results".
7. **R18 Cross-Compute Self-Distillation.** Its kill test failed on 2026-12-13 (committed records only, no model
   run). On the 78-item own eval, the original is right where the keep-0.5 activation + LS row (the R11 student)
   is wrong on 6 items (7.7 %), so the hypothesis of enough teacher signal (≥ 15 % of items) was not supported;
   the student is right on more items than the original (49 vs 47). This rules out R18 only for this student row
   and this own eval, not distillation in general. See `experiment-log.md`, "R18 kill test results".
8. **R25 Adaptive Branching Looped Intelligence.** Its kill test failed at step 0 on 2026-12-13 (committed
   records only, no model run). On the 17 failures in the saved greedy outputs of the original Qwen3-0.6B
   (tool calling and extraction, own eval), the registered output + schema validator flagged none (bar: ≥ 20 %);
   the failures are wrong values, wrong arguments and missed calls. By the pre-registered rule R25 stopped at
   step 0, and N = 4 was not measured. This rules out R25's narrow version only for this model and this own eval,
   not branching in general. See `experiment-log.md`, "R25 step 0 results".
9. **R05 Progressive Neural Codec.** Its kill test failed on 2026-12-13. `zstd -19` made the stock Q4_K_M GGUF of
   Qwen3-0.6B only 3.18 % smaller (468,834,264 of 484,219,840 B; bar: ≥ 10 %), and E01-per-tier never measured
   cold start (no independent load-time metric), so the "cold start is a measured problem" clause was unmet.
   The added warm load (median 0.516 s) was within 1 s, but that does not rescue it. Shown only for this one
   file and the registered `zstd -19 -T1` (and the reference `--long=27`); other coders and representations,
   such as staged precision or bases plus diffs, were not tested. See `experiment-log.md`, "R05 kill test results".

### MOE30: 30–35B-class quality, compressed (kill-test-first)

Owner's intent (2026-12-11 correction): a model with the quality of a 30–35B-class MoE, compressed to a much smaller
size. It is not the raw 30–35B weights in 1–8 GB. "MOE30" is our label (the re-reviews call it MoE-Q); v0.4 §11
lists it only as P5 "large MoE".

- **State:** kill-test-first. Reason: not proven wrong; re-review D / D / P (Fable / Astra / Gemini). Dropped
  parts: the raw 4-bit version (Dropped, item 1), full residency on 1–4 GB, and the full 2-bit model resident at
  8 GB (Dropped, item 4).
- **Possible routes** (any mix):
  - expert pruning or merging (REAP-style);
  - about 2-bit quantization;
  - streaming experts from SSD ("LLM in a flash" style; R09 measures cache hit rates on a small MoE);
  - distillation into a smaller dense model.
- **What survives (re-review):** the 8 GB tier with NVMe storage, as 50 % REAP + ≈ 2.3–2.5 bit resident (all
  three) or a streamed model with an expert cache. Gemini also keeps task-scoped distillation into a 1.7B–4B model
  for 2–8 GB. Fable rates distillation unfavourable on current evidence (best published result far below a stock
  model). That disagreement is not settled, so distillation is not dropped.
- **Kill test (≤ ½ day; not run):** Fable's T1, in the MOE30 row of the kill-test table: does a 2-bit 30B beat a
  stock 8B at Q4? It replaces the earlier desk estimate.
- **Footprint arithmetic:**
  - PA's numbers (30B at 2 bits ≈ 7.5 GB; ≈ 4 GB with half the experts removed) are the bare weight payload at exactly
    2.0 bits. Fable confirms them as payload: 7.6 GB and 4.0 GB.
  - Realistic footprints are larger, because embeddings, attention and routers are not halved and stay at 4–6 bits
    (Gemini): **≈ 8.5–10 GB unpruned** and **≈ 4.6–5.2 GB with 50 % REAP**. These are the numbers used here. They
    are reviewer arithmetic, not measurements.

## Phase 1 post-mortem: owner decision (2026-12-11)

Reviews: Fable (claude-fable-5-2) and Astra (gpt-6.2-astra), each without the other's answer
(`dev-loop/origami/reviews/phase1-postmortem.md`, `reviews/postmortem/`). Gemini (gemini-4-neon) is out of quota
until 2026-12-13 and will still review; its answer goes to the owner. Ended items reopen only by owner decision.

Owner (verbatim): 「現段階で2者一致のところはやめるでいいよ それ以外は進めたいかな」 (for now, end what the two
reviewers agree on; keep the rest going).

**Ended** means: the owner closed this method, claim or spending line because Fable and Astra agree. It is not
"proven wrong"; the [Dropped](#dropped-proven-wrong) list is unchanged. No area changes state: R02 and R03 stay
kill-test-first.

| Ended item | Reason |
|---|---|
| DEIM interpolation map, as an FFN candidate (E04) | ended per owner 2026-12-11 (Fable+Astra agree) |
| DEIM + LS, as an FFN candidate (E05 DEIM rows) | ended per owner 2026-12-11 (Fable+Astra agree) |
| Magnitude slice, as a candidate. The code stays, only as a negative control | ended per owner 2026-12-11 (Fable+Astra agree) |
| E04 | ended per owner 2026-12-11 (Fable+Astra agree) |
| R03's DEIM drop (confirmed correct, not premature) | ended per owner 2026-12-11 (Fable+Astra agree) |
| H10 | ended per owner 2026-12-11 (Fable+Astra agree) |
| H12 | ended per owner 2026-12-11 (Fable+Astra agree) |
| H14 (corrected wording kept; reading notes added in the log) | ended per owner 2026-12-11 (Fable+Astra agree) |
| H15 (corrected wording kept; Fable's rewording added in the log) | ended per owner 2026-12-11 (Fable+Astra agree) |
| The standalone re-measurement of the FFN decode speed-up | ended per owner 2026-12-11 (Fable+Astra agree) |
| LS (least-squares refit) as a standalone method (post-mortem 1e) and H11′ | **INCONCLUSIVE-closed**, owner decision 2026-12-14 (「単独は閉じてR11に回す (Recommended)」; forward-only): Q5 was INCONCLUSIVE; no further spend, no rerun; LS kept as R11's initialisation |
| Q5 (Fable's LS-1) | **INCONCLUSIVE-closed**, owner decision 2026-12-14: recorded verdict INCONCLUSIVE stands; no rerun |
| Q6 (Astra's test A) | **INCONCLUSIVE-closed**, owner decision 2026-12-14: recorded verdict Untested stands; no rerun, no loader change |

**Not ended** (as of 2026-12-11: the reviewers disagree, or the owner keeps it; later closures are marked *Update* per line):
- **H11** stays open (as of 2026-12-11) as **H11′**, re-tested by Fable's LS-1 (Q5). *Update 2026-12-14:* Q5 was INCONCLUSIVE; H11′ is closed without a verdict (INCONCLUSIVE-closed, owner decision 2026-12-14; see the table above).
- **H13** stays, as a descriptive diagnostic only (Astra). It decides nothing; Gate 2 decides quality.
- **E01** stays the size/runtime comparator. Its Gate 2 failure stands; no waiver.
- Activation slice, LS as a technique, SVD (R02), and everything else in the backlog keep their states (as of 2026-12-11). *Update 2026-12-14:* LS as a standalone technique is closed (table above); LS is kept as R11's initialisation.
- Decided 2026-12-14 (forward-only), on "Do R07 and R11 test B keep their LS refit, given the 2026-12-14 decision?": owner pick, verbatim, 「Bは残しR07は保留 (Recommended)」. R11's test B keeps its LS refit, only as a recovery control inside R11; R07's LS refit is parked until R11 reports. R07 and R11 are not ended.

**Queue** (one heavy job at a time; each test is pre-registered in `experiment-log.md`, "Phase 1 post-mortem", before
it runs; Q0, Q1 and Q2 are done (Q2: step 0 PASS, arm T PASS, recorded in ee35f2d); none of Q3–Q8 or test B has
started; QR is under way (candidate 1, T, Q2's tied Q4_K_M: FAIL at stage A; the next candidate is not started), then Q3 (R01) per
the owner decision 2026-12-11 on the Gate 1 reference (`experiment-log.md`, "Owner decision on the Gate 1 reference after
Q2"); Q3's five open points are settled in `experiment-log.md`, "Q3 pre-registration (owner decisions 2026-12-11)"):

| # | What | Runs when | Cost |
|---|---|---|---|
| Q0 | E01 per RAM tier + E19: done 2026-12-11 (results in `experiment-log.md`, "E01 per RAM tier and E19", Results). Codex verification at 37f7dd1 found that loops were counted on 20 characters, not the pre-registered 20 tokens. Owner decision 2026-12-13: the 20-character count is the official E19 loop definition, and the E19 verdicts and the R22 conclusion stand (`experiment-log.md`, "Owner decision on the E19 loop definition") | done | — |
| Q1 | Codex read-only fact checks: done 2026-12-11 (results in `experiment-log.md`, "Q1 results"). (a) duplicate vocabulary matrix: confirmed → Q2; (b) JMMLU first 200 = 2 subjects, 23.50 % vs 34.04 % full: confirmed → owner decided a 56-subject stratified sample (JB); (c) R01 48k = 17.855965 % < 18 %: confirmed → reported to the owner, R01 not ended or re-targeted; (d) R06 router bound: unclear → R06 stays open; (e) SVD vs LS at equal bytes: unclear → R02 stays a Q7 candidate (R02 parked 2026-12-13, Q7 not run) | after Q0 | minutes; no model run |
| QR | Reference quant search (Fable P7, decided): Qwen3-0.6B stock quants in size order, starting at Q4_K_M: Q4_K_M, Q5_K_S, Q5_K_M, Q6_K, Q8_0, all scored vs BF16 under the prospective procedure (E01's Phase 1 FAIL stays a past verdict). No candidate is scored before the owner freezes the own-eval floors (frozen 2026-12-11: 30 / 60 / 35 %; step 0, the original's extraction and tool-call baseline, done). Stop at the first confirmed PASS; the smallest confirmed PASS is the Gate 1 size reference. INCONCLUSIVE → next candidate, listed separately as "unresolved, may be smaller", not a PASS. No confirmed PASS → "no PASS confirmed among the searched candidates", report to the owner. If Q1(a) confirms the duplicate vocabulary, each file gets the Q2 tied-vocab fix, and the stock Q4_K_M is also scored . Candidate 1, T (tied Q4_K_M, 396,704,640 B): **FAIL at stage A**, 2026-12-11 (six-task paired mean drop 37/1200 = 3.083 pts, 95 % [1.196, 4.971] > 1.0; own eval also FAILs: conversation 51/200 and tool calls 52/200 below their floors; `experiment-log.md`, "QR candidate 1 results: T"). Next (recorded before scoring, owner kept the earlier decision): candidate 2 = the stock-layout Q4_K_M (E01 file, 484,219,840 B, sha256 `5a66c1be5dc3196aa33dc1bed397aaee85042362d46298bc56ec7c2c4c1e3f75`), then the tied Q5_K_S, Q5_K_M, Q6_K, Q8_0 (already built; `experiment-log.md`, "QR candidate order after T"), stopping at the first confirmed PASS. Candidate 2, the stock Q4_K_M: **FAIL at stage A**, 2026-12-11 (six-task paired mean drop 3/100 = 3.000 pts, 95 % [1.025, 4.975] > 1.0; own eval not run; `experiment-log.md`, "QR candidate 2 results: stock Q4_K_M"). Candidate 3, the tied Q5_K_S (436,616,064 B): **FAIL at stage B**, 2026-12-12 (stage A not FAIL, mean drop 11/1200, 95 % [−0.572, 2.405]; stage B on the full task vs BF16 re-scored: six-task mean 0.881 pts, 95 % [0.412, 1.349], INCONCLUSIVE; per-task rule applies to all six, ARC-Easy and JMMLU INCONCLUSIVE, the rest PASS; PPL 40-window NLL diff 95 % [0.0279, 0.0358] ≤ ln 1.05, PASS; own eval: extraction 112/200 below its 60 % floor and drop 95 % [6.35, 16.54] pp, FAIL; conversation and tool calls PASS; `experiment-log.md`, "QR candidate 3 results: tied Q5_K_S"). Candidate 4, the tied Q5_K_M (444,414,848 B): **INCONCLUSIVE at stage B**, 2026-12-12, listed as "unresolved, may be smaller", not a PASS (stage A not FAIL, mean drop 1/75, 95 % [−0.033, 2.699]; stage B six-task mean 0.698 pts, 95 % [0.265, 1.132], INCONCLUSIVE; per-task rule applies to all six, WinoGrande and JMMLU INCONCLUSIVE, the rest PASS; PPL NLL diff 95 % [0.0245, 0.0303] ≤ ln 1.05, PASS; own eval: every floor met, conversation and extraction INCONCLUSIVE (upper bounds 5.65 and 11.38 pp), tool calls PASS; `experiment-log.md`, "QR candidate 4 results: tied Q5_K_M"). Candidate 5, the tied Q6_K (495,106,944 B): **INCONCLUSIVE at stage B**, 2026-12-12, listed as "unresolved, may be smaller", not a PASS (stage A not FAIL, mean drop −1/150, 95 % [−1.774, 0.441]; stage B six-task mean −0.218 pts, 95 % [−0.548, 0.112], PASS; per-task rule applies to all six, all six PASS; PPL NLL diff 95 % [−0.0060, −0.0021] ≤ ln 1.05, PASS; own eval: every floor met, extraction and tool calls PASS, conversation INCONCLUSIVE (95 % [−8.82, 6.84] pp, upper bound above 5 pp); `experiment-log.md`, "QR candidate 5 results: tied Q6_K"). Candidate 6, the tied Q8_0 (639,446,912 B), the last in the order: **INCONCLUSIVE at stage B**, 2026-12-12, not a PASS (stage A not FAIL, mean drop −1/600, 95 % [−0.821, 0.488]; stage B six-task mean 0.071 pts, 95 % [−0.129, 0.270], PASS; per-task rule applies to all six, all six PASS; PPL NLL diff 95 % [−0.0022, −0.0010] ≤ ln 1.05, PASS; own eval: every floor met, extraction and tool calls PASS, conversation INCONCLUSIVE (95 % [−1.52, 12.44] pp, upper bound above 5 pp); `experiment-log.md`, "QR candidate 6 results: tied Q8_0"). The order ended with no PASS; per the registered rule above: **"no PASS confirmed among the searched candidates"**, reported to the owner, no further candidates run. QR noise check (owner decision option B, 2026-12-12): one BF16 conversation re-run, same runtime and settings as the reference, gave 0 flips in 200 and 200/200 byte-identical outputs, so run-to-run noise does not explain the Q6_K / Q8_0 conversation INCONCLUSIVE (registered reading (a)); no verdict changed (`experiment-log.md`, "QR noise check results"). **Q6_K conversation: pending option C (owner-authorized 2026-12-12)**: the tied Q6_K conversation endpoint only, with registered looks at 300 → 400 → 500 (the cap) and 100 new private items per batch. The items are generated locally by the eval_v2 recipe, frozen before either model runs, and never published. The BF16 reference is scored on them under the same runtime. Everything else keeps its recorded verdict (`experiment-log.md`, "Owner decision on QR: option C") | after Q0 / Q1 (and Q2 if it runs) and after the floor freeze; while it waits the queue moves on; one heavy job at a time | per candidate: minutes to quantize + stage A, stage B if not failed |
| QE | Own-eval v2 (≥ 200 / category): already built (91e231e, local items). The original's eval v2 baseline comes from Q0's plain arm; if a category is missing, it runs as QR step 0. Items past 200 need new items: source is an open owner question | baseline: when Q0 ends; extension: only on INCONCLUSIVE at 200, after the owner answers | none now |
| JB | JMMLU BF16 re-measure on the stratified screen sample: done 2026-12-11, 71/200 = 35.50 % (Wilson 95 % 29.20–42.35 %; results in `experiment-log.md`, "JB results") (owner decision 2026-12-11; `evals/jmmlu_screen/items.tsv`, seed 20261211): the original BF16 GGUF through `llama-score`, before any comparison uses the sample. Items that score JMMLU, each screening on this sample against this baseline: Q2 (public subset), QR (stage A, then B), R01 / Q3 (Gate 2), Q6 (full Gate 2 confirmation, only after a PASS), R11 (public mean vs E00 and vs the control, stage A then B). Q4, Q5, Q7, Q8 and test B score no public set (`experiment-log.md`, "Owner decisions on Q1") | after Q1, just before Q2 (the first of them); its own heavy job | minutes |
| Q2 | Fable's E01-R step 0 + arm T (tied rebuild), as R01 step 0. E01 stays the comparator until then | Q1(a) confirmed the duplicate (2026-12-11); done 2026-12-11: step 0 PASS (byte-identical), arm T PASS (396,704,640 B; llama-perplexity 18.4295; own eval 36/78); JMMLU screen 63/200 vs JB 71/200, no threshold (`experiment-log.md`, "Q2 results"). T's PASS stands as a build/sanity verdict; the "T becomes the Gate 1 reference" clause is superseded, forward only (owner decision 2026-12-11); T is QR's first candidate and is the reference only if it passes Gate 2 | ≤ 1–2 h |
| Q3 | R01 kill test (32k and 47,161 arms; owner decision 2026-12-11). Its 18 % target and R06's rule are unchanged; a failure by arithmetic is reported to the owner first. Pre-registered in `experiment-log.md`, "Q3 pre-registration (owner decisions 2026-12-11)" (corpus, cut/fill, always-kept tokens, prompt-token counting, base file; NLL per byte for R01's WikiText-2 check) | after Q1 (and Q2 if it runs) | ≤ ½ day |
| Q4 | Fable's frontier-slope check (Q4_K_S, Q3_K_M), plus E01-R arm I (imatrix) if Q2 ran: done 2026-12-12, slope_q Q4_K_S 0.013069, Q3_K_M 0.018915, both **in between** (owner's call; reported, nothing started or ended). Ordering deviation: the slope part ran before the LS-1 text mix was built and hashed, which the registration does not allow; whether the slope result stands is an owner question. Arm I was **not run at Q4 time**: the LS-1 text mix sources and "the better of the two layouts" are not fixed by any registered line (open owner questions; `experiment-log.md`, "Q4 pre-registration addendum", "Q4 results"). Owner decision 2026-12-12: "Q4 slope result stands as recorded (deviation noted; no re-run)"; the LS-1 text mix is NOT to be built; arm I and Q5 stay blocked (`experiment-log.md`, "Owner decisions after Q4"). Arm I ran later as pre-registered at 52f2df5 (8739d64 in old history): **FAIL**, own 33/78, llama-perplexity 17.8569 (2b96752, "results(q4): arm I FAIL, own 33/78, PPL 17.8569"; `results/armI/`) | after R01 | ~10 min (+ arm I) |
| Q5 | Fable's LS-1; it also decides H11′. The LS-1 text mix is built and hashed (owner decision 2026-12-12). History: the first mix had fit part 204,576 tokens, sha256 `d32f25d5…7fd94`, hold-out 51,512 tokens, sha256 `f67160d2…1bf0aed3` (`experiment-log.md`, "LS-1 text mix recipe" and "LS-1 text mix results"). Q5 used mix v3: fit 229,192 tokens, sha256 `d1aeb392…316f`, hold-out 63,049 tokens, sha256 `b5277576…f0` (`experiment-log.md`, "LS-1 v3 build results"). Q5 ran as pre-registered at 52f2df5 (8739d64 in old history): LS-1 arm C **INCONCLUSIVE**, PPL 20.321, own 44/78 (bd1e310, "results(q5): LS-1 arm C INCONCLUSIVE, PPL 20.321, own 44/78"; `results/q5/`); Q4 arm I ran too (FAIL, 2b96752; Q4 row) **INCONCLUSIVE-closed** (owner decision 2026-12-14, verbatim 「単独は閉じてR11に回す (Recommended)」; forward-only): no further spend, no rerun; H11′ gets no verdict; LS kept as R11's initialisation (`experiment-log.md`, "LS standalone line closed") | closed 2026-12-14 | ~1 h |
| Q6 | Astra's test A (byte-matched keep 0.75 + Q4). Owner decision 2026-12-12: "Run Q6 (Astra test A, keep 0.75 + Q4, ≤ 4 h). Pre-register per docs/success-criteria.md, codex-verify after." (`experiment-log.md`, "Owner decisions after Q4"). Pre-registered 2026-12-12 (acd9dde; owner answer on the four inputs quoted there). Run 2026-12-12: **Untested**. Stock export and quantize accepted the uneven widths. The byte-matched file (7 `ffn_down` blocks Q4_K→Q6_K, 484,182,944 B) met the byte rule. But llama.cpp b13151 does not load it (`blk.12.ffn_gate.weight` wrong shape: 3,072 expected, 2,304 got), so no measure ran (`experiment-log.md`, "Q6 results"). **INCONCLUSIVE-closed** (owner decision 2026-12-14, verbatim 「単独は閉じてR11に回す (Recommended)」; forward-only): the recorded verdict Untested stands; no rerun, no loader change, no further spend (`experiment-log.md`, "LS standalone line closed") | closed 2026-12-14 | ≤ 4 h |
| Q7 | R02 kill test. **Parked** (owner decision 2026-12-13): not testable as pre-registered; best-case shrink 0.26–1.5 %. Not run, not a FAIL (`experiment-log.md`, "Q7 not run") | parked | — |
| Q8 | R08 / R16 tool calling, focused on missed calls. Pre-registered 2026-12-13 (`experiment-log.md`, "Q8 pre-registration"). Done 2026-12-13 (`experiment-log.md`, "Q8 results"): R16 FAIL on E00 and E01; R08 control, no effect | after Q5 and Q6 (Q6 ran 2026-12-12, Untested); before Q7, which is parked (owner decisions 2026-12-13) | ≤ ½ day |
| cond. | Astra's test B, inside R11 as the LS recovery control | only on a reproducible tool deficit ≥ 10 pp | ≤ 3 h |

## Experiments

| ID | One line | Priority | Status | Covered by |
|---|---|---|---|---|
| E00 | Original model (Qwen3-0.6B at c1899de2) on the Phase 0 harness | P0 | done | `phase0/foundation` 259e500; `results/baseline.md`, `results/public_bench/public_bench.md` |
| E01 | Plain 4-bit quantization of the original model | P1 | done; per RAM tier done 2026-12-11 (picks T1/T2 lfm2.5-230m, T4/T8 lfm3-1.7b; E01-F 5/7, E01-T 1/4, E01-S pass, E01-Q 3/7 predictions hold); stays the size/runtime comparator, its Gate 2 failure stands (no waiver) | Phase 1; `results/ffn/e01/`, row `gguf-qwen3-0.6b-q4_k_m`. Per tier: `results/e01_tiers/tiers.md`; `experiment-log.md`, "E01 per RAM tier and E19" |
| E02 | Structured FFN pruning (magnitude and activation importance) | P1 | done | Phase 1; `results/ffn/ffn.md` |
| E03 | E02 + least-squares output recovery | P1 | done | Phase 1; `results/ffn/ffn.md` |
| E04 | DEIM-type FFN reduction (activation SVD/POD + DEIM neuron selection) | P1 | done; ended per owner 2026-12-11 (Fable+Astra agree) | Phase 1; `results/ffn/ffn.md` (collapsed) |
| E05 | E04 + least-squares output recovery | P1 | done | Phase 1; `results/ffn/ffn.md` |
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
| E19 | Weight edit vs generation control without weight changes | P1 | decode-penalty part done 2026-12-11: E19-1 R22 killed (DRY 89 → 8 loops, no harm); E19-2 killed for lfm2.5-230m, survives for lfm3-1.7b (12 → 4 loops, 67 %); E19-3 all arms no harm | `results/e01_tiers/tiers.md`; `experiment-log.md`, "E01 per RAM tier and E19" |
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

Phase 1 covers E01–E05, all done; verdicts are in `experiment-log.md` (Phase 1 results).

## v0.5 additions (R27–R32, E29–E42): hypotheses only

- Every v0.5 item above is a research hypothesis. v0.5 itself says no existing implementation has been checked and no experiment has been run for R27–R32. None of E29–E42 is started, and none is part of Phase 1. Starting any of them needs the user's decision after the Phase 1 results.
- v0.5 §15: do not interrupt the FFN reduction work. The geometric work extends R02 Geometric Compression and R03 Structural Folding.
- **Assumption, not a measurement:** the v0.5 "theoretical capacity model" (10,000 × 1,024 vectors, 3.87 MB, which is 3.02 bits per weight) assumes that shared bases and local coordinates approximate the vectors with a 5 % residual. v0.5 says itself that it is not measured. **Against plain 4-bit (5.12 MB) it is ≈ 1.32× smaller** (Astra); against Q4_K_M as built it is ≈ 1.5–1.6×. *Comparison only:* v0.5's "10.6×" (90.5 % smaller) is relative to fp32 storage (40.96 MB) and is not a claim this project makes. See [Dropped](#dropped-proven-wrong), item 3.
- Plain 4-bit already gives about 8× against fp32 by bit count alone (32 / 4 bits per weight). Measured E01 file: Q4_K_M is 484,219,840 B. Against fp32 (596,049,920 params × 4 B = 2,384 MB) that is 4.9×, and against the BF16 GGUF it is 3.1×. The ratios are lower because Q4_K_M uses about 4.5–5 bits per weight and keeps some tensors at higher precision. Any future geometric or procedural codec must therefore beat **E01 at equal size and quality** (v0.5 §13 baselines), not fp32. Its total size must also count bases, rules, coordinates, residuals and metadata (v0.5 §17).

