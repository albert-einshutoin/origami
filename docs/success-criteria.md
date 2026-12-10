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
| Own eval, floors | for each own-eval category (conversation, extraction, tool calling), the pass rate must be ≥ the **lower bound of the original's 95 % Wilson interval** on the same items | proposed default, owner may adjust |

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

## RAM tiers (for the E01-per-tier step)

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
- **dropped:** proven wrong. Currently R04 (stochastic computing as a runtime speed-up) and one statement: the raw
  30–35B MoE weights at 4-bit in 1–8 GB RAM (≈ 15 GB). The goal of 30–35B-class quality, compressed (MOE30), is
  kill-test-first. The v0.5 "10.6×" framing is also retired: sizes are compared with plain 4-bit (≈ 1.32×).
  Three sub-claims settled by the 2026-12-11 re-review are also dropped: exact prefix-KV sharing across R25
  branches of different width, dimension or precision; a fully resident MOE30 on the 1–4 GB tiers; and the full
  2-bit MOE30 model resident at 8 GB.
- **kill-test-first:** may not claim a gate result until its ≤ ½-day kill test passes.
- **active:** R01 (next). R02 and R03 became kill-test-first when Phase 1 closed (no row met Gate 2).
- MOE30's narrow target is the 8 GB tier with NVMe storage: 50 % REAP + ≈ 2.3–2.5 bit. Reviewer sizes (Gemini,
  not measured): ≈ 8.5–10 GB at 2-bit unpruned, ≈ 4.6–5.2 GB with 50 % REAP. Its kill test compares a 2-bit 30B
  MoE with a stock 8B at Q4 (Fable's re-review proposal; see the backlog).

States decide which areas get work. They do not change any gate or threshold above. A kill test's pass only earns an
area experiment time; passing the gates is still required for any claim.
