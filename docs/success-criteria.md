# Success criteria

Written 2026-12-11, **before any Phase 1 verdict was computed** (the Phase 1 report cites this file's commit SHA).
It replaces the Phase 1 pre-registered "holds" band (H13: PPL ≤ 1.25× and mean public-accuracy drop ≤ 3 pts) as the
rule that decides whether a reduction *keeps quality*. H13's collapse band stays as the descriptive "where does it
break" marker, but it no longer decides "quality holds".

Why: under H13, magnitude-slice at keep 0.75 counted as "holds" while its own-eval conversation pass rate fell from
44 % to 8 % (review finding, Fable). A rule that lets that through cannot back the owner's pass line.

**Every number below is a proposed default, owner may adjust.** Each is tagged *(proposed default, owner may
adjust)* where it appears.

## The owner's pass line (verbatim intent)

The model becomes smaller than anything that exists, while accuracy and benchmark scores barely change, and many
models can be converted to this architecture. The three gates below turn that into checks. A method passes only when it
passes all three.

## Gate 1: size (Pareto)

- The reference frontier is **llama.cpp Q4_K_M** (E01), plus **one public 3-bit or 2-bit method**. The proposed choice
  is llama.cpp **Q3_K_M**, with **IQ2_M** as the 2-bit point. Both are local, free and use the same runtime as E01
  *(proposed default, owner may adjust)*.
- **Pass:** at least one point is Pareto-better than that frontier on (file bytes, quality). That means smaller at
  equal quality, or better quality at equal size. "Equal" is defined by the Gate 2 tolerances below.
- Bytes are the real on-disk weight file that the runtime loads. That includes every basis, index, residual, scale
  and metadata (v0.5 §17). No nominal bit counts.
- Compare at equal precision. Reduction plus 4-bit is compared to 4-bit, never to fp32. The v0.5 capacity model
  (3.02 bits per weight, unmeasured) is **≈ 1.32× smaller than plain 4-bit**, and ≈ 1.5–1.6× smaller than Q4_K_M as
  built. *Comparison only:* v0.5's "10.6×" is relative to fp32 and does not count here.

## Gate 2: quality vs the original fp model

All comparisons are against the original model in the same dtype and on the same eval items.

| check | rule | tag |
|---|---|---|
| Public set, mean | mean accuracy drop ≤ **1.0 pt** over the public tasks | proposed default, owner may adjust |
| Public set, per task | no single task drops by > **2.0 pts** | proposed default, owner may adjust |
| WikiText-2 | PPL ≤ **1.05 ×** original (+5 %) | proposed default, owner may adjust |
| Own eval, floors | for each own-eval category (conversation, extraction, tool calling), the pass rate must be ≥ the **lower bound of the original's 95 % Wilson interval** on the same items (prospectively replaced; see "Prospective procedure", item 5) | proposed default, owner may adjust |

A row **meets Gate 2** only when all four checks pass. Any single failing check means the row **fails Gate 2**.

### Noise, stated, not hidden

- The pass/fail call uses point estimates for the public set and PPL, and the Wilson floor for the own eval. Each
  verdict also reports the 95 % CI of every difference.
- If a public-set check passes or fails by less than its CI half-width, the verdict carries a **"noise-limited"**
  flag.
- Public-set sample size in the current eval is n = 200 per task. The SE of one accuracy is about 3.5 pts. The 95 %
  CI of the difference between two rows is about ±9.6 pts per task and about ±4 pts on the 6-task mean.
  - So the per-task 2-pt rule and the 1-pt mean rule cannot be resolved at n = 200.
  - On this eval, a "meets" or "fails" on those two checks is a point estimate, not evidence.
  - WikiText-2 PPL is over 81,880 scored tokens and is far more precise. It is the most reliable quality check
    available in Phase 1.
- Own eval at n = 25 / 25 / 28: the Wilson floor sits about 15–20 pts below the original rate. This catches collapses
  (44 % → 8 %), not 1–5 pt regressions.

## Gate 3: generality

- **Pass:** the same pipeline, with the same config file and no per-model hand tuning, converts **≥ 3 models from
  ≥ 2 families**, and each conversion passes Gates 1 and 2 *(proposed default, owner may adjust)*.
- Allowed per-model inputs: the model id, plus quantities the pipeline derives automatically (for example, layer
  count). Not allowed: a hand-picked layer range, keep ratio or ridge per model.

## Which eval applies when

- **Phase 1 (FFN reduction, layers 12–15) is judged on the current eval**, under the Gate 2 rule above, with CIs and
  the small-sample limit stated.
  - Phase 1 rows are not re-run.
  - If a Phase 1 verdict cannot be made meaningfully on the current eval, the worker stops and asks the owner instead
    of re-running.
- **The bigger own eval (`evals/eval_v2/`, 200 items per category) applies from the E01-per-RAM-tier step onward.**
  - With n = 200, the SE of one pass rate is ≤ 3.5 pts, and the Wilson floor sits about 7 pts below the original.
  - The public set should also grow, to n ≥ 500 per task or the full task, before any Gate 2 claim is published
    *(proposed default, owner may adjust)*.
- Gate 1 and Gate 3 are not testable in Phase 1:
  - Phase 1 cuts only ≈ 3 % of the weights, before any quantization.
  - Phase 1 uses one model.
  - Phase 1 reports its size against E01 for context only.

## Prospective procedure (adopted 2026-12-11)

Adopted by the owner on 2026-12-11 after the Phase 1 post-mortem, where Fable and Astra agreed on it
(`dev-loop/origami/reviews/phase1-postmortem.md`). It applies to every test pre-registered from this commit on.
**It does not change any past verdict** (Phase 1, E01, and the E01-per-tier step, which keeps its own pre-registered
rules), and **it does not change any margin**: mean drop ≤ 1.0 pt, per-task drop ≤ 2.0 pts, PPL ≤ 1.05×, and the
own-eval floor all stay as in Gate 2 above. (A later owner decision the same day changes the own-eval floor for
future tests only; see item 5.)

1. **Paired statistics, exact comparisons.**
   - Every quality comparison against the original is per item on the same items: per-item differences, the exact
     McNemar test, and paired 95 % intervals. For the six-task mean, sum the six per-task variances and divide by 36.
   - Boundaries are compared on exact counts or rationals, never floats. Example: 4 more wrong items out of 200 is a
     drop of exactly 2 pts, which meets "no task drops by > 2.0 pts". Phase 1 recorded that case as "2.0 > 2" through
     float rounding (ARC-Challenge, activation slice at keep 0.5 and 0.125); no verdict changed.
2. **Two stages.**
   - **Stage A, screen** (a subset, e.g. 200 items per task): **FAIL** only if the paired 95 % lower bound of the
     public-set **mean** drop is above its 1.0-pt margin (Fable P2). Otherwise the row goes to stage B, or stops as
     UNRESOLVED. Stage A never gives PASS.
   - The per-task rule applies at stage B only, and only on tasks whose paired 95 % half-width is below the
     2.0-pt per-task margin (Fable P3). On other tasks (e.g. WinoGrande on the full bench, ±2.34) a per-task drop
     is a flag, not a FAIL.
   - **Stage B, confirm** (the full task, or a sample sized from the observed disagreement; plan on about 1,000
     items per task or the full bench): candidate, tokenizer, scoring protocol and endpoints are frozen before it
     runs.
3. **PASS / FAIL / INCONCLUSIVE.**
   - **PASS:** every upper bound of a drop is within its margin (for PPL, mean token NLL within log(1.05)).
   - **FAIL:** any lower bound is above its margin. A per-task lower bound counts only on tasks that qualify for
     the per-task rule (stage B, half-width below 2.0 pts); on other tasks it is a flag.
   - **INCONCLUSIVE:** otherwise. The observed point scores stay visible beside the verdict.
4. **Perplexity.** Save per-window NLL, so PPL ratios get a paired interval over windows.
5. **Own eval.** Owner-approved absolute floors per category plus a paired non-inferiority margin of 5 pp per
   category against the original, on ≥ 200 items per category (Astra; decided 2026-12-11, see below). The full
   procedure is in [`experiment-log.md`](experiment-log.md#owner-decision-2-2026-12-11-gate-1-size-reference-own-eval-floors-r11).
   The floor values are **frozen** (2026-12-11): conversation 30 %, extraction 60 %, tool calls 35 %, from the
   original's eval v2 baseline by the registered rule (experiment-log, "Frozen own-eval floors"). No QR candidate was
   scored before the freeze. Verdicts recorded before the freeze keep the floor check they used. The paired interval against the original on the same items is reported beside
   every verdict.

**Decided 2026-12-11 (prospective; no past verdict or existing margin changes):**
- Fable P7: the Gate 1 size reference per model is the smallest existing (stock) quantization that passes Gate 2
  under this procedure. It is found by the QR search (backlog queue), which scores no candidate before the owner
  freezes the own-eval floors. Until QR reports, Gate 1 stays as written above. E01 Q4_K_M stays in reports as the size/runtime comparator, with its Gate 2 FAIL shown.
- Astra: absolute floors per category plus a 5 pp paired non-inferiority margin per category, ≥ 200 items per
  category, enlarged when the bounds overlap the margin. The floor values are **frozen** (2026-12-11):
  30 / 60 / 35 % (conversation / extraction / tool calls).

**Decided 2026-12-14 (forward-only; no finished verdict is re-scored, no margin changes):** the per-task rule
(item 3, "a per-task lower bound counts only on tasks that qualify") gets a multiple-comparison correction. Owner
pick, verbatim: 「補正を入れる (Recommended)」. A task FAILs on its own only when its drop is significantly above
2.0 pts after a Holm-Bonferroni step-down over the six public tasks of one verdict, at the same one-sided 2.5 %
error as the nominal 95 % interval. All six tasks stay in the Holm ranking, but the overall verdict uses only the
tasks that qualify today (stage B, half-width below 2.0 pts); a Holm rejection on a non-qualifying task is a flag
and does not enter the overall verdict. This keeps the current PASS rule unchanged. Full rule, arithmetic
and family: [`experiment-log.md`](experiment-log.md#gate-2-per-task-multiple-comparison-correction-owner-decision-2026-12-14).

**Open owner questions** (not adopted; listed so they are decided before new scores are seen). The own-eval floor values were decided and frozen on 2026-12-11 (above).
- Own-eval items past 200 per category: where the new items come from (local generation as in eval v2, or another
  source). Needed only when a category stays INCONCLUSIVE at 200.
- Multiplicity: Astra asks for simultaneous coverage across endpoints. Until decided, each endpoint uses a nominal
  95 % interval. Decided 2026-12-14 for the six public per-task tests only (Holm, above); across endpoints (public
  mean, per-task family, PPL, own-eval categories) it stays open.
- Screen subset: a seeded, stratified random sample instead of the first 200 items. Decided for JMMLU on 2026-12-11
  (56-subject stratified sample, seed 20261211; experiment-log, "Owner decisions on Q1"); open for the other tasks.
- R16: a second pass condition on the no-call items (Fable), since "always call" already meets the current bar.

## RAM tiers (for the E01-per-tier step)

*Note (2026-12-11):* Main target changed on 2026-12-11 to 12–32 GB PCs and Apple Silicon Macs (Personal /
Workstation); 1–8 GB is extra research (Nano / Edge); applied going forward only (concept v0.7 §2–3). The tiers below
are the ones the E01-per-tier step used and stay as recorded; this note changes no gate, threshold or result.

From concept v0.1:
- initial device check: **2 GB class**, CPU only, limited tasks;
- Personal Agent practical target: **4–8 GB**;
- long-term challenge: **≤ 1 GB** task-specific.

Each tier reports:
- peak memory (with and without load-time conversion);
- decode tok/s;
- absolute quality on the bigger eval;
- the E19 decode-penalty loop check.

## Area states

Every research area (R01–R32) has exactly one state, with its reason, in
[`research-backlog.md`](research-backlog.md#kill-tests-and-review-verdicts-r01r32):
- **dropped:** proven wrong. Currently R04 (stochastic computing as a runtime speed-up), R22 (its kill test E19-1 failed on 2026-12-11: decode penalties remove ≥ 80 % of the loops) and one statement: the raw
  30–35B MoE weights at 4-bit in 1–8 GB RAM (≈ 15 GB). The goal of 30–35B-class quality, compressed (MOE30), is
  kill-test-first. The v0.5 "10.6×" framing is also retired: sizes are compared with plain 4-bit (≈ 1.32×).
  Three sub-claims settled by the 2026-12-11 re-review are also dropped: exact prefix-KV sharing across R25
  branches of different width, dimension or precision; a fully resident MOE30 on the 1–4 GB tiers; and the full
  2-bit MOE30 model resident at 8 GB.
- **kill-test-first:** may not claim a gate result until its ≤ ½-day kill test passes.
- **ended** (2026-12-11): a specific method, claim or spending line inside an area, closed by the owner because
  Fable and Astra agreed. It is not "proven wrong" and the dropped list is unchanged. List and reasons in
  [`research-backlog.md`](research-backlog.md#phase-1-post-mortem-owner-decision-2026-12-11).
- **active:** R01 (next). R02 and R03 became kill-test-first when Phase 1 closed (no row met Gate 2).
- MOE30's narrow target is the 8 GB tier with NVMe storage: 50 % REAP + ≈ 2.3–2.5 bit. Reviewer sizes (Gemini,
  not measured): ≈ 8.5–10 GB at 2-bit unpruned, ≈ 4.6–5.2 GB with 50 % REAP. Its kill test compares a 2-bit 30B
  MoE with a stock 8B at Q4 (Fable's re-review proposal; see the backlog).

States decide which areas get work. They do not change any gate or threshold above. A kill test's pass only earns an
area experiment time; passing the gates is still required for any claim.

## Compute location (owner decision 2026-12-14)

The owner chose 「学習と品質評価だけ使う」 ("use it for training and quality evals only"). It narrows the earlier
no-paid-cloud rule:
- **Allowed:** Google Colab, on the owner's existing Google AI Pro plan only. No extra purchases: no extra compute
  units and no other paid cloud.
- **Scope:** training/distillation and quality evals (PPL, NLL per byte, benchmarks) only. Speed and memory
  measurements stay on the Mac mini M4.
- **Separate numbers:** Colab results are recorded separately and are never mixed with Mac results in the same
  comparison or table column.
- **Who runs it:** the owner runs the notebooks in Colab.
- **Defaults until the owner says otherwise:** `evals/eval_v2` and unpublished code stay on the Mac; they are never
  uploaded to Colab or Drive. Colab jobs do not count toward the Mac's "one memory/timing-heavy job at a time" rule.
- **Still needs the owner:** other clouds, any purchase, speed or memory measured on cloud, and `eval_v2` off the Mac.
- **Pre-registration:** a Colab result must be pre-registered with the GPU type, the CUDA and torch versions and the
  determinism settings, and its baseline must be measured in the same Colab environment.

This is forward-only: no finished result is re-scored, and no gate or threshold above changes.
