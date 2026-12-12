# Concept v0.6 (HRIA): mapping to the backlog

Status: read-only analysis of [`concept-v0.6-hria.md`](concept-v0.6-hria.md), written 2026-12-11. It changes no
gate, threshold, queue item or ended verdict and starts no work. Line numbers refer to the files at commit
cb326fd (backlog, log, criteria) and to `concept-v0.6-hria.md` as added (its body starts at line 3).

## Owner's standing decisions (unchanged)

- All 32 areas stay in the backlog; no freeze, no new R33 (backlog l. 65; HRIA §14, l. 698).
- Plain 4-bit is the comparator: E01 at equal size and quality, not fp32 (backlog l. 323); QR finds the Gate 1
  reference (success-criteria l. 124–126).
- Gates 1–3 are unchanged (HRIA §19).
- Ended items stay ended; they reopen only by owner decision (backlog l. 218).

## a. HRIA kill tests against the existing rows

| HRIA | R row | Relation to that row's kill test | Why |
|---|---|---|---|
| 01 Structural regularity | R02 | EXTENDS | Descriptive spectra, Fourier/DCT energy, co-activation, with random controls. R02's test (whitened SVD + Q4 vs Q4 at equal bytes) is still the falsifier; HRIA-01 has no pass/fail rule. |
| 02 Functional reordering | R03 (equivalence check: R10) | EXTENDS | A permutation is exact, so it cannot fail on its own; it only matters through 03/04. Its random-order control overlaps R03's random-selection control. |
| 03 Geometric encoding | R28 (SVD arms: R02 / Q7) | DUPLICATES | Same question as R28 (local basis + coordinates + residual vs Q3_K / AQ at equal real bytes, one matrix), with more bases listed. The activation-aware SVD arm is R02's Q1(e) / Q7. |
| 04 Oracle refraction | R06 | EXTENDS | Same oracle-upper-bound idea, but per token × per 128-wide block on FFN error and logits, not per request between 2 configs on time. R06's ≥ 15 % time rule does not cover it. |
| 05 Refraction bound | R26 (proof: R10) | EXTENDS | R26 bounds answer-level risk by conformal abstention; HRIA-05 bounds a local FFN block contribution. No overlap in the test itself. |
| 06 Connector | R03 | EXTENDS | Adds inter-block connectors; the doc's own baseline is "no connector" (§6). Nothing in R03's test covers it. |
| 07 Progressive refinement | R30 (merge target R05) | EXTENDS | R30 tests 2 levels (coarse + residual) vs a matched control and says a pass "does not yet justify … 5 levels" (backlog l. 142). HRIA-07's 5 levels + dynamic rank go beyond it, so R30 comes first. |
| 08 Native execution | R31 | EXTENDS | R31's cell (A(Bx) + Rx vs Q4_K_M GEMV at equal error, break-even r ≤ 216 fp16; l. 143) is HRIA-08's "plain low-rank FFN" cell; the selection and block-split cells are new. |
| 09 Cross-model | none (Gate 3) | DUPLICATES Gate 3 | Gate 3 already requires ≥ 3 models from ≥ 2 families with no per-model tuning (success-criteria l. 61–66). |

## b. Flags: ended or already measured

No factual error was found. Rechecked by arithmetic: §3 / §11 sizes (393,216 params, 192 vs 100 KiB, 47.9 %),
FFN share 44.3 % (264,241,152 of 596,049,920), §12 MACs (9,437,184 → 876,544, 90.7 %), the §4 permutation identity
and the §8 bound (|SiLU(z)| ≤ |z|, ‖Qa‖∞ ≤ μ‖a‖, ‖Qb‖₂ = ‖b‖₂).

1. **Q1(e) vs the HRIA example rank (measured, nothing reopened).**
   - Q1(e): activation-whitened rank-614 `down_proj` (614 / 3072 = 20 %), layers 12–15: relative error 12.0–13.0 %
     (all tokens), 14.2–15.8 % (held-out) (log l. 354; backlog l. 114).
   - HRIA §3 / §11: rank 16 per 128-wide block (12.5 %), so the whole `down_proj` has rank ≤ 24 × 16 = 384 < 614.
   - Arithmetic consequence (Eckart–Young, same whitened metric, same data): without residual, the HRIA `down_proj`
     error on layers 12–15 is ≥ the optimal rank-384 error ≥ the measured rank-614 error, i.e. ≥ 12.0–13.0 %.
     Gate/up were not measured. With a residual this lower bound does not apply. R02 stays open (Q7).
2. **E04 / DEIM (ended; backlog l. 229–233).** HRIA-01's Gram eigen-spectrum is the POD half of E04. It is
   descriptive; the DEIM map and DEIM selection stay ended. HRIA uses no DEIM.
3. **Magnitude slice (ended as a candidate, kept as a negative control; l. 231).** HRIA-02's "weight similarity" and
   HRIA-04's static block ranking must not bring magnitude back as a candidate; it may be a control only.
4. **H14 and the standalone FFN decode re-measurement (ended; l. 236, 238).** HRIA-08 must not re-time the Phase 1
   keep rows. Measured context: keep 0.5 removed ≤ 3.17 % of weights for ≤ 3.0 % decode gain (log l. 205–213);
   Fable's ceiling with all four FFNs of layers 12–15 removed is about +5.5 % (reviewer arithmetic, l. 214).
5. **H15 (ended; l. 237).** E01 dominates on bytes against 16-bit FFN rows by construction. HRIA §11 compares against
   ideal 4-bit, which is the right comparator; any measured HRIA row must use real file bytes (HRIA §11 says so).
6. **H10 / H12 (ended).** Not touched by HRIA.
7. **R06 Q1(d) (measured, unclear).** Per-request routing on saved inputs: ≤ 1.69 % decode, 1.938 % e2e (log l. 353).
   HRIA-04 is per token × block, so this does not bound it; R06 stays open.
8. **Dropped item 3, v0.5 "10.6×" (backlog l. 162–170).** HRIA does not repeat it; its 47.9 % / 1.92× is against
   ideal 4-bit, and its 10.8× is a MAC count the doc itself says is not a speed-up (§12).
9. **QR state.** Candidates 1 (tied Q4_K_M) and 2 (stock Q4_K_M) FAILed stage A, so the Gate 1 reference is not
   known yet (backlog l. 256). Any HRIA size claim waits for it.

## c. Queue proposal (proposal, owner decides)

Placed after QR and Q3 (R01). It does not change Q4–Q8 or their order. Every cost is an **estimate**, for the
Mac mini M4, 32 GB. The SSD has about 26 GiB free (checked 2026-12-11).

| # | Item | Reads | Compute (estimate) | Disk (estimate) | Reuses |
|---|---|---|---|---|---|
| H-a | HRIA-01 regularity, weights-only for all 28 layers, plus activations for layers 12–15 | Qwen3-0.6B safetensors (project HF cache, rev c1899de2); `artifacts/ffn/gram/gram.safetensors` (604 MB); `artifacts/activations/baseline/` (235 MB, 9,553 tokens, fp16) | CPU, 15–45 min; no model run | < 200 MB results | Weights, Gram (sha `69c014b7…`), saved activations |
| H-b | HRIA-04a offline oracle: per token, per block, ‖Wd[:, j] h_j‖ and the FFN output error vs blocks kept, layers 12–15 | Same activations + `down_proj` weights | CPU, 10–30 min; no model run (F_j(x) = Wd,j h_j is exact from the saved `down_proj` input) | < 200 MB | Saved activations, weights |
| H-c | HRIA-02 reordering: exactness check, then clustering on the Gram and per-block rank-16 error by ordering vs original / random | Weights, Gram | CPU, 20–60 min | < 100 MB | Gram, weights |
| later | HRIA-04b (logit / task change under masking), HRIA-05 (needs the FFN *input* x, which is not saved) | — | Model runs (MPS / CPU); one heavy job at a time | — | Phase 0 harness |
| later | HRIA-03 | — | Fold into R28's kill test and Q7, not a separate run | — | — |

Limits of H-a / H-b / H-c: activations and Grams exist only for layers 12–15 and come from the 45-item JA
calibration split (9,553 tokens), not the eval items. A capture for other layers or for x is a model run.

**Prior risk (not a decision):** contextual sparsity is usually much weaker in SwiGLU models than in ReLU models;
Deja Vu worked on ReLU-like OPT. Qwen3 FFNs are SwiGLU, so H-b may show few skippable blocks per token. H-b measures
this directly on saved data.

**Thresholds the owner still has to set** (HRIA §19, l. 1005; §24.15, l. 1159). None is proposed here.
- HRIA-01: what margin over the random-matrix / random-order control counts as "regular".
- HRIA-02: the numeric tolerance for "function unchanged" (fp32 / bf16), and what gain in per-block error counts.
- HRIA-03: whether it inherits R28's rule (lower output error than Q3_K and AQ at equal bytes) or gets its own.
- HRIA-04: the FFN-error or logit-KL budget that defines a skippable block, and the minimum skip rate worth continuing.
- HRIA-05: the bound-to-actual ratio, the minimum transmission rate and the cap on screening cost.
- HRIA-06 / 07: the margin over "no connector" and the per-level error / time limits.
- HRIA-08: whether R31's rule (faster at equal error) applies as is.
- The §19 additional metrics (active HIU ratio, screening overhead, energy per task, …): none has a threshold.
