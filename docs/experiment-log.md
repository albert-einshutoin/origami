# Experiment log

Every hypothesis gets an entry, **including failed or abandoned ones** (concept §10).
Format: ID, date, hypothesis, setup (baseline + the one changed variable), result, status.

---

### H0: reproducible baseline (2026-12-10)
* **Hypothesis**: Qwen3-0.6B can be measured on a Mac mini M4 (32 GB) with a single command that regenerates all numbers from pinned code, model revision and data.
* **Setup**: `experiments/baseline.toml` [full]; rows cpu/fp32, cpu/bf16, mps/bf16.
* **Result**: see `results/baseline.md`.
* **Status**: done (Phase 0).

### H1: RSS alone is a sufficient RAM metric (2026-12-10): rejected
* **Hypothesis**: process RSS is enough to compare memory between rows.
* **Observation** (quick profile): mps/bf16 RSS after load ≈ 470 MiB while phys_footprint ≈ 1.6 GiB (Metal buffers are not in RSS). cpu/bf16 is the reverse: footprint ≈ 410 MiB but RSS ≈ 1.1–1.9 GiB, because weights stay as mmap'd clean file pages.
* **Status**: rejected. Both metrics are reported, with a per-row "fair" metric (see `methodology.md`).

### H2: bf16 on CPU is uniformly faster than fp32 (2026-12-10): rejected (quick profile); superseded by H2b
* **Hypothesis**: halving weight bytes speeds up both prefill and decode on CPU.
* **Observation** (quick profile, 32-token prompt): decode improved (≈ 24 → 40 tok/s, memory-bound) but TTFT got worse (≈ 0.08 → 0.24 s). bf16 matmul for prefill is slower than fp32 on this CPU/torch build.
* **Full profile** (`results/baseline.md`, commit a13a221): prefill is much slower in bf16. TTFT at 512 prompt tokens is 6.39 s vs 0.49 s (≈ 13×), and 1.38 s vs 0.155 s at 128. Decode is faster at 512 tokens (31.4 vs 21.7 tok/s). At 128 tokens the bf16 decode median (21.4 tok/s, range 14.2–34.8) is too noisy to call; run 1 gave 32.3 tok/s.
* **Status**: rejected. On this CPU/torch build, bf16 helps memory-bound decode and badly hurts compute-bound prefill. End-to-end, bf16 is slower at both prompt lengths for a 128-token output.

### H3: a 256-token budget is enough for daily-conversation answers (2026-12-10): rejected
* **Hypothesis**: non-thinking Qwen3-0.6B answers everyday questions within 256 tokens.
* **Observation**: in a 4-item smoke run on mps/bf16, all 4 answers hit the limit (long Markdown lists), so `finished` failed for every item and the pass rate was 0.
* **Change**: conversation budget raised to 512 before the baseline (decision D8). This was made before any baseline numbers, so it is not a post-hoc change to a reported metric.
* **Status**: rejected; budget fixed at 512.

### H4: the model calls tools reliably without a system instruction (2026-12-10): rejected
* **Hypothesis**: given `tools=`, Qwen3-0.6B calls `get_weather` for "東京の天気は？".
* **Observation**: with only the template's tool preamble, it produced a fabricated weather answer instead of a tool call.
* **Change**: a fixed system instruction (date + "use tools when they can handle the request") is part of every tool-calling prompt (decision D11). Even so, the model still answered directly for some weather requests in smoke runs, and the baseline score reflects that.
* **Status**: rejected; the prompt is fixed for all rows.

### H5: a single full run gives stable CPU timings on a shared machine (2026-12-10): rejected
* **Hypothesis**: medians of 5 repeats after 2 warmups are stable across separate full runs.
* **Setup**: two full runs on clean trees. Run 1 was commit a28e50c (`results/history/run1-a28e50c.json`); run 2 was commit a13a221 (`results/baseline.json`). Other workloads were active on the machine; the 15-min load average was ≈ 7 during run 1.
* **Observation**: mps/bf16 agreed within 2% on every metric. CPU rows did not. cpu/fp32 decode at 512 tokens was 13.7 tok/s in run 1 and 21.7 in run 2. cpu/bf16 decode at 128 tokens was 32.3 and 21.4. `load_s` varied from 0.5 to 9 s across quick and full runs (page cache plus contention).
* **Change**: the load average (1/5/15 min) is now recorded at row start and after perf (commit a13a221) and printed in the report.
* **Status**: rejected. CPU timings are comparable only with low and similar load averages; read `load_s` as a warm-ish indication, not a benchmark. MPS timings are stable.

### H6: generation and capture are bit-reproducible across runs (2026-12-10): confirmed
* **Setup**: same two full runs as H5.
* **Observation**: eval outputs were byte-identical for 78/78 items on all three rows. The activation chunk sha256 (`b8353ea6…`) was identical.
* **Status**: confirmed. Quality scores and captures are deterministic for a fixed commit, model revision and device/dtype, even when timings are noisy.

### H7: the tool-calling scorer is strict enough (2026-12-10): rejected, fixed, no score changed
* **Hypothesis**: `score_tool_call` never credits malformed output.
* **Observation** (independent verifier, minimal inputs): (a) an output with `<tool_call>` and no `</tool_call>` was scored a correct "no call"; (b) a call whose `arguments` was a JSON array (or any non-object) was coerced to `{}`, so it matched an expectation of empty arguments.
* **Change**: unbalanced/unclosed tool tags and non-object `arguments` now make the item malformed: parse, decision, name and exact all fail (`evals/README.md`). One unit test per gap; both fail on the old scorer and pass on the new one. Eval data and expected answers unchanged.
* **Re-score** (`make rescore`, saved outputs only, no generation; `results/rescore.md`): 0 of 234 items changed (3 configs × 78), every metric identical before/after. Why: each config's 78 outputs contain 16 `<tool_call>` and 16 `</tool_call>` tags, every parsed `arguments` is an object, and no eval item expects empty arguments.
* **Follow-up (after the af8c07a verification)**: `arguments` given as a JSON string (e.g. `"{}"`) was still decoded and accepted, contradicting the rule above. It is now malformed like any other non-object (unit test fails on af8c07a, passes after). `make rescore` again: 0 of 234 items changed, since no saved output passes `arguments` as a string.
* **Status**: scorer fixed; Phase 0 quality numbers stand.

### H2b: bf16 is slower than fp32 on CPU, controlled re-measurement (rule committed in 788db39 at 2026-12-10T11:41:32+09:00; run started 11:41:37)
* **Why**: H2 data conflict. Run 2 (`results/baseline.json`, a13a221) had bf16 slower at both prompt lengths (e2e 7.31 vs 5.46 s at 128, 10.45 vs 6.35 s at 512). The verifier's re-run had bf16 faster at 128 (4.14 vs 5.37 s) and slower at 512 (9.01 vs 6.22 s). Load averages were ≈ 3–4, and fp32 and bf16 ran minutes apart in separate processes; within-run bf16 e2e stdev at 128 was 2.5 s on a 7.3 s median.
* **Setup** (`make h2`, `experiments/h2_cpu_dtype.toml`, `src/origami/dtype_bench.py`): cpu/fp32 and cpu/bf16 loaded in one process; 3 discarded warm-up runs per (dtype, length) cell; then 40 rounds, each running all four cells once, dtype order flipped every round and length order every 2 rounds (drift hits both dtypes). Prompts 128 and 512 tokens, output exactly 128, greedy, torch intra-op threads fixed at 4 with OMP/MKL/VECLIB_MAXIMUM_THREADS=4. A separate monitor process logs load average, total CPU and the busiest other processes every 5 s.
* **Repetitions**: 40 per cell (5 in the baseline). With the baseline's worst within-run spread (CV ≈ 0.34), the standard error of a median at n = 40 is ≈ 1.25 × 0.34 / √40 ≈ 7 %; on a quiet machine the CV should be far lower (fp32 had < 1 %). 40 rounds take ≈ 20 min, which keeps the whole session short enough to stay quiet. Spread is checked, not assumed: see the stability condition.
* **Quiet-machine gate** (`src/origami/quiet.py`): before starting, sample every process for 10 s. A heavy job is a process named like servo-render, RenderSift, ollama, mlx, llama, python or torch using ≥ 10 % of a core, or any non-system process using ≥ 50 %. The name rule applies to every process, including ones whose binary is under a system path (/System, /usr/libexec, /usr/sbin, /sbin, /usr/bin, /Library/Apple), so e.g. `/usr/bin/python` at ≥ 10 % gates the run; only the ≥ 50 % any-process rule skips system-path binaries, which are recorded but do not gate. If a heavy job is present, wait 5 min and re-check; after 45 min, stop and report. Nothing is killed. (Wording corrected after the af8c07a verification; the gate code is unchanged, so run 2's verdict stands.)
* **Decision rule** (per prompt length, on end-to-end seconds; `src/origami/h2stats.py`):
  * **confirmed** (bf16 slower): bf16 median > fp32 median × 1.05 **and** bf16 Q1 > fp32 Q3.
  * **rejected** (bf16 faster): bf16 median < fp32 median × 0.95 **and** bf16 Q3 < fp32 Q1.
  * **inconclusive**: anything else; also if either cell is unstable (median of its first 20 runs differs from the median of all 40 by more than 3 %), or if heavy jobs appear in more than 5 % of the monitor samples during the measured runs.
  * Overall H2 is confirmed (or rejected) only if both lengths are; if the lengths disagree it is reported as length-dependent with each length's verdict.
* **Run 1** (11:41:48–12:01:36, `results/history/h2b-run1-not-quiet/`): **not quiet**, so inconclusive by the rule. Heavy jobs were seen in 23 of 220 monitor samples, above the 5 % limit: a `python3.13` process from 11:50:24 to 11:51:54, then from 12:00:40 a burst of `node` processes that took total CPU to 100 % and the 1-min load average from 36 to 80. None were ours, and none were killed. For the record, the ratios pointed the same way as run 2 (bf16/fp32 e2e median 0.754 at 128, 1.423 at 512). The baseline that ran right after also overlapped the burst, so `make results` was run again in full.
* **Run 2** (gate passed 12:27:04, quiet: 0 of 199 heavy samples; `results/h2_cpu_dtype/h2.md`). Load average 1/5/15: start 4.24/5.86/13.23, middle 4.10/4.68/9.33, end 4.70/4.42/7.12 (the 15-min value was still decaying from run 1's burst). Busiest other process: ApplicationsStorageExtension (system) at 87 % of one core; busiest non-system process: OpenBot Helper (Renderer) at 45 %. Threads: torch 4 intra-op / 10 inter-op (default), OMP/MKL/VECLIB_MAXIMUM_THREADS=4. Code `788db39`; tree dirty only in docs/results.

  | dtype | prompt | n | e2e median s | IQR s | min–max s | stdev | TTFT median s | decode tok/s median |
  |---|---:|---:|---:|---|---|---:|---:|---:|
  | fp32 | 128 | 40 | 5.336 | 5.292–5.633 (0.340) | 5.274–6.933 | 0.377 | 0.149 | 24.5 |
  | bf16 | 128 | 40 | 4.172 | 4.152–4.186 (0.034) | 4.137–4.468 | 0.091 | 0.971 | 39.8 |
  | fp32 | 512 | 40 | 6.174 | 6.153–6.252 (0.099) | 5.864–7.345 | 0.323 | 0.485 | 22.3 |
  | bf16 | 512 | 40 | 9.022 | 8.989–9.147 (0.159) | 8.962–9.658 | 0.215 | 5.372 | 34.8 |

* **Verdict** (rule above): at 128 tokens, bf16/fp32 = 0.782 and bf16 Q3 4.186 < fp32 Q1 5.292 → **rejected** (bf16 faster). At 512, ratio 1.461 and bf16 Q1 8.989 > fp32 Q3 6.252 → **confirmed** (bf16 slower). All four cells were stable. **Overall H2: length-dependent.** bf16 decodes ≈ 1.6× faster (memory-bound), but its prefill is 6.5× (128) to 11× (512) slower, so the prompt length sets the end-to-end winner. With 128 output tokens, the crossover lies between 128 and 512 prompt tokens.
* **Status**: closed for Phase 0. This explains the earlier contradiction: run 2's slower bf16 at 128 tokens (7.31 s) came with a within-run stdev of 2.5 s under load, while the verifier's 4.14 s matches the quiet 4.17 s here. Phase 1 CPU comparisons must state the prompt length and use the interleaved, quiet-gated method.


### H8: public benchmarks are reproducible and affordable on either device; which one to use (2026-12-10)
* **Setup**: before the full run, one subset (first 100 items of arc_easy, hellaswag and jmmlu, plus the first 4 WikiText windows) run twice on mps/bf16 and twice on cpu/fp32, batch 16, lm-eval 0.4.13. A first mps run used lm-eval's default softmax dtype (the model's, bf16), which rounded log-likelihoods to bf16 steps (e.g. -26.75); every later run sets `softmax_dtype=float32`.
* **Observation**: same-device repeats were bit-identical (max |Δ log-likelihood| = 0, 0 changed answers) on both devices. cpu/fp32 vs mps/bf16: max |Δ| 0.83 nats (arc_easy), 0.73 (hellaswag), 0.59 (jmmlu); answers changed on 2 hellaswag items (acc) and 4 (acc_norm), none on arc_easy or jmmlu. 4-window PPL 23.32 (fp32) vs 23.35 (bf16). Time: lm-eval part 50–53 s on cpu/fp32 vs 34 s on mps/bf16; WikiText 13 s vs 7.5 s.
* **Batch size**: the first full run at batch 16 was stopped by the disk guard at the first lm-eval batch: macOS swap on the internal disk grew to ≈ 11 GiB and internal free space fell from 21 to 8 GiB. The first batch holds the longest requests (JMMLU, up to 1,389 tokens), and 16 × 1,389 × 151,936 fp32 logits is ≈ 13.5 GB per copy. At batch 4, the quick profile ran in 125 s (142 s at batch 16), and log-likelihoods differed from batch 16 by at most 8e-5 nats, with no answer changes on any task. The full run uses batch 4; internal free space stayed ≥ 13 GiB.
* **Decision**: cpu/fp32 (D15). Both are reproducible; fp32 costs ≈ 1.5× time, and it avoids the cross-device answer flips seen above, which matters when Phase 1 deltas are a few points.
* **Hypothesis (not tested)**: the cross-device gap comes from bf16 rounding alone. This run changed device and dtype together (cpu/fp32 vs mps/bf16), so it cannot separate bf16 rounding from MPS vs CPU kernel differences. A cpu/bf16 or mps/fp32 run would separate them; none was made.
* **Status**: done.

### H9: our public-benchmark numbers match published Qwen3-0.6B figures (2026-12-10)
* **Setup**: `make public-bench` (full profile, cpu/fp32, batch 4, every item; `results/public_bench/public_bench.md`). Reference: the FP16 row for the post-trained Qwen3-0.6B in "An Empirical Study of Qwen3 Quantization" (https://arxiv.org/html/2505.02214, Table 2; Table 4 is identical). That paper names no harness and does not say acc or acc_norm; WikiText-2 uses seqlen 2048. JMMLU: no published number for the post-trained model was found; the closest is Qwen3-0.6B-**Base** on Swallow leaderboard v1 (https://swallow-llm.github.io/leaderboard-v1/Qwen_Qwen3-0.6B-Base.en.html, JMMLU 0.373; https://swallow-llm.github.io/leaderboard-v1/about.en.html#jmmlu gives "Setting: 5-shot", "Metric: Accuracy", 53 subjects). The current leaderboard (https://swallow-llm.github.io/leaderboard/Qwen_Qwen3-0.6B-Base.en.html) lists 0.334 but its about page states no shot count, so v1 is the reference.
* **Observation** (ours vs published, gap = ours − published): WikiText-2 token PPL 20.95 vs 20.9 (+0.05). Zero-shot `acc`: ARC-e 60.9 vs 60.8 (+0.1), ARC-c 31.3 vs 31.7 (−0.4), HellaSwag 37.6 vs 37.6 (0.0), PIQA 67.7 vs 67.3 (+0.4), WinoGrande 55.8 vs 56.2 (−0.4). Every gap is within one standard error (0.5–1.4 points). `acc_norm` does not match (HellaSwag 47.3, +9.7; ARC-e 56.0, −4.8). The paper does not say which it reports; the closeness of plain `acc` suggests that one. JMMLU 0-shot `acc` 34.0 (micro; macro over 56 subjects also 34.0) vs 37.3 for the Base model, 5-shot (−3.3).
* **Gap explanation**: the small gaps fit the paper's FP16 GPU vs our fp32 CPU, and possibly a different harness version. JMMLU is not a like-for-like comparison: a different model (Base, without post-training), 5-shot on Swallow v1 over 53 subjects (prompt not shown), while ours is 0-shot over 56 subjects with lm-eval's `global_mmlu` ja prompt. MMLU shows the same direction in the same paper: Base 52.3 vs post-trained 47.1, 5-shot. We use no chat template and no thinking mode. The paper states neither its harness nor its prompt format; that it also scored raw text without thinking is an inference from how closely plain `acc` matches, not a stated fact.
* **Status**: confirmed only in the narrow sense: our English task numbers (plain `acc`, WikiText-2 PPL at seqlen 2048) are close to the paper's FP16 row, every gap within one standard error. This does not show that we run the paper's evaluation protocol, which it does not state (harness, prompt format, acc vs acc_norm). Comparing Phase 1 rows against that paper's quantization rows is therefore indicative only; the like-for-like comparison is against our own E00/E01 rows.

---
<!-- Phase 1 entries go below. Each must cite the baseline row it compares against. -->

## Phase 1: FFN reduction vs structured pruning vs plain 4-bit

### Pre-registration (2026-12-10, written before any Phase 1 quality row ran)

Setup for every row: `experiments/ffn_sweep.toml` [full]. Qwen3-0.6B at c1899de2. Only the FFN of layers 12–15 is changed, and each method keeps the same k neurons per layer (decisions D19–D21). Public quality is the D23 subset (first 200 items per task, 40 WikiText-2 windows, cpu/fp32). The own 78q eval, speed and memory run on mps/fp32 (D22). Baseline row: **E00 of the same sweep** (`orig`, same subset, same devices), not the Phase 0 numbers.

Already measured before this was written (diagnostic only, not a quality result): the relative FFN output error from the Gram matrices (`results/ffn/diagnose.json`). With LS, DEIM-selected and activation-selected neurons give about the same error. Without LS, the DEIM interpolation map has a worse held-out error than activation slicing, and it exceeds 1 at keep ≤ 0.5.

**Collapse rule (H13)**. Compare each row with E00:
- **Holds:** PPL ≤ 1.25× E00 and the mean 6-task accuracy drops by ≤ 3 points.
- **Collapsed:** PPL > 2× E00 or the mean accuracy drops by > 10 points.
- **Degraded:** anything in between.

The **collapse point** of a method is the largest keep ratio at which that method is "collapsed".

Hypotheses (verdicts come after the runs, each as supported / not supported / inconclusive):
- **H10**: at keep ≤ 0.5, ORIGAMI (E04: POD + Q-DEIM with the DEIM map) has lower WikiText PPL than both E02 slicing baselines at the same keep.
  - Expectation from the diagnostic: **not supported**, because the DEIM map's held-out error is worse.
  - "Supported" needs a lower PPL at every keep ≤ 0.5 against both selections.
- **H11**: LS recovery lowers WikiText PPL for every selection at every keep (E03 vs E02, E05 vs E04).
  - "Supported" needs all 12 pairs.
  - "Not supported" applies if any pair gets worse by more than run-to-run noise. Rows are deterministic, so any increase counts.
- **H12**: with LS, DEIM selection beats activation selection (E05 vs E03-activation): lower PPL at a majority of keeps and no worse mean accuracy by more than 1 point.
  - Expectation from the diagnostic: **inconclusive**, because the calibration errors are within 0.01.
- **H14**: at keep ≥ 0.5, decode speed and TTFT on mps/fp32 differ from E00 by less than run-to-run spread.
  - Run-to-run spread here means the min–max range over 5 repeats.
  - Reason: layers 12–15 hold 37.7M of about 596M parameters (6.3 %). Even keep 0.5 removes only about 3 % of the weights read per decoded token (18.9M of about 596M: 28 blocks of about 15.7M plus the 155.6M lm_head).
- **H15**: E01 (Q4_K_M, about 3× smaller on disk) has a better quality-for-size than every FFN row.
  - E01 has a lower WikiText PPL than every FFN row with keep ≤ 0.5, and it is smaller than all of them.
  - Arithmetic, not a hypothesis: reducing only layers 12–15 can save at most 6.3 % of parameters (37.7M), even with the FFN removed. 4-bit saves about 68 % of file size.

Out of scope here: reduction plus quantization (E06), all-layer sensitivity, sequential recalibration, small devices.

### Amendment (2026-12-11, before any Phase 1 verdict): success criteria and review findings

**Quality rule.**
- Whether a row *keeps quality* is now decided by Gate 2 of [`success-criteria.md`](success-criteria.md), committed in 956412b before any verdict was computed.
- H13 stays as the descriptive collapse band ("where does it break") and keeps deciding the collapse point.
- Reason (review finding, Fable): under H13, magnitude slice at keep 0.75 counted as "holds" while its own-eval conversation pass rate fell from 44 % to 8 %.
- The verdicts of H10–H12 and H14–H15 are unchanged in wording. The report shows both the H13 band and Gate 2.

**Review findings, and how they are handled:**
- **Results not committed at af2f997.** The Phase 1 rows were run from af2f997, with `results/` excluded from the dirty check. They are committed together with the close-out.
- **E04 changes two variables.** E04 changes the selection (activation → DEIM) and the map (slice → DEIM interpolation) at once, so E04 vs E02 cannot attribute the effect to either one. No new rows are run; the 2 × 2 minus one cell separates them:
  - The **selection effect at a fixed map** is E05 vs E03-activation (both use LS).
  - The **map effect at a fixed selection** is E04 vs E05 (DEIM selection) and E02 vs E03 (activation selection).
  - Only the E04 vs E02 comparison, which is H10 itself, is confounded. H10's verdict is stated with that confound.
  - DEIM selection with the plain slice map is the missing cell. It is not run, because H12 compares selections under LS.
- **Peak memory includes the fp32 build.** Each serve process builds its variant from the fp32 checkpoint, and that lifetime peak (`peak_footprint_bytes`) includes the build.
  - The report now shows both values: `peak w/ build` (that lifetime peak) and `peak serve` (the highest footprint sampled during the speed cases, which excludes the build).
  - It also still shows `after build`.
  - No row is re-run.
- **Gram size.** D19 said 37 MB per layer. `calib.py` keeps two float64 3,072 × 3,072 Grams per layer, which is 144 MiB per layer and 576 MiB for 4 layers. D19 is corrected; the code is unchanged.
- **Small eval.** Phase 1 is judged on the current eval:
  - public n = 200 per task;
  - own eval n = 25 / 25 / 28.
  - Every Gate 2 difference carries a 95 % CI.
  - The per-task 2-pt and mean 1-pt checks cannot be resolved at this n. The bigger own eval (`evals/eval_v2/`) applies from the E01-per-RAM-tier step onward.

<!-- Phase 1 results go below, one entry per run, citing the E00 row they compare against. -->

### Phase 1 results (2026-12-11): verdicts H10–H15 and Gate 2

**Source and baseline.**
- Every row was run from clean code `af2f997` (`dirty = false`; `results/` ignored by the dirty check). The rows and the report are committed with this entry.
- Full table: [`results/ffn/ffn.md`](../results/ffn/ffn.md). Plot: [`results/ffn/pareto.png`](../results/ffn/pareto.png). E01 in llama.cpp: [`results/ffn/e01/e01.md`](../results/ffn/e01/e01.md).
- Baseline: **E00 of the same sweep** (`orig`): PPL 19.55 (40 windows), mean public acc 46.9, own eval 44 / 76 / 61 %.
- The quality rule is Gate 2 of [`success-criteria.md`](success-criteria.md) (956412b), per the amendment above.

**Gate 2: no reduced row and not E01 meets it.**
- The closest rows are `activation:none:0.75` and `deim:ls:0.75` (E05). Both fail only on public-set checks that lie within their CIs, so their fails are *noise-limited*:
  - `activation:none:0.75`: PPL ×1.023, own eval 32 / 76 / 46 % (all above the floors), arc_easy −4.5 ± 9.7.
  - `deim:ls:0.75`: PPL ×1.043, own eval 40 / 76 / 64 %, mean −1.3 ± 3.8, arc_easy −2.5 ± 9.7.
- Every other row fails firmly, on PPL > 1.05× or an own-eval floor, or both.
- **E01 Q4_K_M fails Gate 2 too.**
  - Subset: PPL ×1.083; tool calling 36 % < floor 42 %.
  - Full public bench vs Phase 0 E00 (same windowing, all items): PPL 22.65 vs 20.95 (×1.081). arc_easy 56.2 vs 60.9 (−4.7, outside the full-bench CI). Mean drop over the 6 tasks 1.9 pts.
  - llama.cpp `llama-perplexity` agrees: ×1.078.
  - So on a 0.6B model, the Gate 1 reference point itself does not keep quality by Gate 2's proposed defaults. This is a point for the owner (thresholds are proposed defaults); nothing was changed.

**H13 collapse band (descriptive).**
- E04 (DEIM selection + DEIM map) is **collapsed at every keep** (PPL ×61–357, own eval ≈ 0), so its collapse point is 0.75.
- No other method collapses, even at keep 0.125.
- Removing the FFN of layers 12–15 entirely (keep 0) is only *degraded* (PPL ×1.40, mean −4.7). Its own eval does collapse: conversation 0 %, extraction 20 %.

**H10 (E04 PPL < both E02 slicings at every keep ≤ 0.5): not supported**, as expected from the diagnostic.
- E04 PPL is 3,747 / 6,984 / 1,195 at keep 0.5 / 0.25 / 0.125.
- E02 magnitude: 24.3 / 24.5 / 25.9. E02 activation: 20.8 / 22.4 / 23.4.
- Confound (amendment): E04 vs E02 changes selection and map at once. The unconfounded cells say the **map** causes it: E04 vs E05 (same DEIM selection, DEIM map vs LS) is PPL 3,747 vs 21.5 at keep 0.5. The **selection** is close to activation's (H12).

**H11 (LS lowers PPL for every selection at every keep): not supported.**
- LS lowers PPL in 6 of 12 pairs:
  - all 4 DEIM pairs (E05 vs E04);
  - magnitude at keep 0.75 and 0.5.
- LS **raises** PPL in the other 6 of 12 pairs:
  - magnitude at keep 0.25 and 0.125 (+0.82, +0.58);
  - activation at every keep (+0.60, +0.59, +0.45, +0.59).
- Within the slicing baselines alone (E02 vs E03), LS raised PPL in 6 of the 8 pairs.
- LS does raise the own eval in most pairs, for example activation at keep 0.5: conversation 16 → 56 %. Since PPL is measured on WikiText-2 and the LS map is calibrated on JA task text, this fits LS fitting the calibration distribution (held-out calibration error also rises; see the diagnostic table in `ffn.md`).

**H12 (with LS, DEIM selection beats activation selection): not supported.**
- PPL E05 vs E03-activation: 20.38 vs 20.59 at keep 0.75 (DEIM lower), then 21.51 vs 21.35, 22.98 vs 22.83, 24.46 vs 24.03 (DEIM higher). DEIM is lower at 1 of 4 keeps, not a majority.
- Mean public acc is within 1 pt at every keep.
- **DEIM is dropped** (R03 rule: DEIM survives only if DEIM + LS beats activation + LS by > 1.5 pts own-eval mean or > 5 % PPL at keep ≤ 0.5).
  - Own-eval mean at keep 0.5 / 0.25 / 0.125: DEIM 59.0 / 50.3 / 36.7 vs activation 63.0 / 50.3 / 37.7.
  - PPL is never more than 5 % better.

**H14 (keep ≥ 0.5 speed within E00's run-to-run spread): not supported, in the expected direction.**
- TTFT is within E00's min–max spread in 23 of 24 comparisons. The exception is `magnitude:none:0.5` at 512 tokens, 8.8 ms faster vs a spread of 8.4 ms.
- Decode is *faster* than E00 by more than the spread in 20 of 24 comparisons:
  - +0.3 to +0.5 tok/s at keep 0.75 and +0.5 to +1.0 tok/s at keep 0.5;
  - that is ≤ 3.0 %.
  - The other 4 are within the spread: `activation:ls:0.75` and `deim:none:0.75`, at both prompt lengths. Two of these have slightly lower medians than E00: `activation:ls:0.75` at 128 tokens (37.39 vs 37.46 tok/s) and `deim:none:0.75` at 512 tokens (34.24 vs 34.33).
  - In short: 20/24 faster beyond E00's spread, 4/24 within it, including 2 with lower medians.
  - All of these come from the same sweep, not an independent re-measurement.
- This matches the share of weights removed: at most 3.17 % (keep 0.5: 18,874,368 of 596,049,920; keep 0.75: 1.58 %). E00's 5-repeat decode spread (max − min 0.23–0.24 tok/s) is narrower than this effect, so the effect is real but practically small.
- Reading note (post-mortem, 2026-12-11; wording only, verdict unchanged): read "the effect is real" as "observed in this sweep, not independently re-measured" (Astra). Fable's per-keep reading of the same saved medians, given as reviewer arithmetic and not re-checked here: unresolved at keep 0.75 (+0.7 / +0.9 %), small at keep 0.5 (+2.1 / +2.3 %, 6 of 6 rows faster), ceiling about +5.5 % with all four FFNs removed; rows with identical tensor shapes differ by 0.47–0.63 tok/s, 2–3 times the E00 spread used as the yardstick. The standalone re-measurement is ended (see [Phase 1 post-mortem](#phase-1-post-mortem-owner-decision-2026-12-11)).

**H15 (E01 has lower PPL than every FFN row with keep ≤ 0.5, and is smaller): not supported as worded.**
- For 0 < keep ≤ 0.5, E01's PPL (21.16) is lower than 17 of the 18 rows. The exception is `activation:none:0.5` at 20.76. E01 is also lower than the removed row.
- E01 is far smaller than every FFN row: 484.2 MB vs ≥ 1,116.6 MB (bf16 sizes). Reducing layers 12–15 saves at most 6.3 % of parameters, so no FFN row comes close on size.
- E01 does **not** dominate on quality:
  - Four FFN rows have lower PPL: `activation:none:0.75` 19.99, `deim:ls:0.75` 20.38, `activation:ls:0.75` 20.59 and `activation:none:0.5` 20.76.
  - 12 of the 25 FFN rows have a higher mean public accuracy than E01's 43.75 %.
- Reading note (post-mortem, 2026-12-11; Fable's rewording, wording only, verdict unchanged): E01 dominates on bytes by construction (a 4-bit file against FFN rows counted at 16 bits per weight); the equal-precision comparison was not run.

**Memory (review finding).**
- Every serve process builds its variant from the fp32 checkpoint.
- E00: after build 3,858 MB, peak with build 5,236 MB, peak serve 4,073 MB.
- Reduced rows: peak serve 4,075–4,116 MB.
- E01 in torch is dequantized, so its memory there is not 4-bit memory. llama.cpp Q4_K_M on the CPU: max RSS 1,026 MB, 153 tok/s decode.

**Decisions.**
- DEIM is dropped.
- R02 and R03 go from active to kill-test-first. Their remaining kill-test parts are not run: the random-selection control, and reduction + Q4_K_M vs Q4_K_M at equal bytes.
- Next per the owner: E01 Q4_K_M per RAM tier on eval v2, then R01. Not started.

## E01 per RAM tier and E19 (decode penalties against loops)

### Pre-registration (2026-12-11, written before any download or full run)

**Scope.** For each RAM tier in [`success-criteria.md`](success-criteria.md#ram-tiers-for-the-e01-per-tier-step), the best stock open-weights model at plain Q4_K_M in llama.cpp: peak memory, TTFT, decode tok/s, absolute quality (own eval v2, the 6 public tasks, WikiText-2 PPL) and the conversation loop rate with and without the E19 decode penalties. MOE30 is not part of this step. No gate or threshold is changed.

**Pipeline.** `make e01-tiers` → `origami-e01-tiers` with `experiments/e01_tiers.toml` (its sha256 goes into `tiers.json`). llama.cpp `b13151` (D18). Results go to `results/e01_tiers/`. Every step runs alone, one model at a time; each step's JSON is cached so a stopped run resumes. Before this entry, only the quick profile (`make e01-tiers-quick`: Qwen3-0.6B, the Phase 1 GGUFs, 5 items per category) ran, as a pipeline check. No other candidate was downloaded or measured.

**Tiers and budget.** Tiers T1 = 1 GiB (the ≤ 1 GB challenge), T2 = 2 GiB (initial device check), T4 = 4 GiB and T8 = 8 GiB (the two ends of the 4–8 GB target). A model **fits** a tier when its measured peak RSS is ≤ 0.6 × the tier's RAM: 644 / 1,288 / 2,577 / 5,154 MB. The other 40 % is left to the OS and other apps. This is a working convention, not a gate: iOS and Android give a foreground app roughly half to two thirds of device RAM.

**Models.** Open weights, post-trained chat models, pinned HF commits (config). 7 models from 4 families (Qwen3, Qwen3.5, LFM, Gemma 4), which is more than the generality minimum of ≥ 3 models from ≥ 2 families.

| key | HF repo @ commit | family | predicted smallest fit | why it is in |
|---|---|---|---|---|
| qwen3-0.6b | Qwen/Qwen3-0.6B @ c1899de2 | Qwen3 | T2 | the Phase 0/1 model; its Phase 1 GGUFs are reused |
| lfm2.5-230m | LiquidAI/LFM2.5-230M @ 40cb2ad3 | LFM | T1 | the only sensible candidate for the 1 GiB tier |
| qwen3.5-0.8b | Qwen/Qwen3.5-0.8B @ 2fc06364 | Qwen3.5 | T2 | successor of the 0.6B at about the same size |
| lfm3-1.7b | LiquidAI/LFM3-1.7B @ f382538c | LFM | T2 | the small-device reference in concept v0.2/v0.3 |
| qwen3.5-2b | Qwen/Qwen3.5-2B @ 15852e8c | Qwen3.5 | T4 | mid-size |
| qwen3.5-4b | Qwen/Qwen3.5-4B @ 851bf6e8 | Qwen3.5 | T8 | the T8 fallback |
| gemma-4-e4b-it | google/gemma-4-E4B-it @ 4ecc2ba6 | Gemma 4 | T8 | a third family at the top end; predicted to fit T8, by a small margin |

Not included:
- Qwen3.5-9B: Q4_K_M ≈ 5.5 GB before the KV cache, so it cannot fit T8; and a 19.3 GB download.
- Gemma 4 E2B and a Granite model: no tier needs them, and they would take the total download past ≈ 40 GB.

Total HF download predicted ≈ 35.6 GB (BF16 safetensors), all to Satechi.

**Metrics (per model).**
- File: Q4_K_M GGUF bytes (HF snapshot → BF16 GGUF → `llama-quantize Q4_K_M`, no imatrix, D18).
- Peak memory: `/usr/bin/time -l` max RSS of CPU `llama-bench -pg 1536,512 -lm none -t 4` (one 2,048-token context, f16 KV). `-lm none` reads the weights into process memory. With the default mmap, the clean file pages *and* the CPU repack copy are both counted, which doubles the weights in max RSS (Qwen3-0.6B: 1,160 MB vs a 801 MB peak footprint). Peak footprint is recorded too. "With load-time conversion" does not apply: stock GGUF, no conversion when loading.
- Speed: `llama-bench` on Metal (`-ngl 99`) and CPU (`-ngl 0`, 4 threads); prompts 128 and 512, 128 generated, 5 repetitions. TTFT(512) = 512 / pp512 + 1 / tg128.
- Own eval: eval v2, all 200 items per category, through `llama-server --jinja` with each GGUF's own chat template, greedy (top-k 1, seed 0), thinking off. Primary rates as in Gate 2: conversation pass, extraction exact, tool exact, each with a Wilson 95 % interval. Parsed tool calls are written back as `<tool_call>{json}</tool_call>` for the existing scorer. A category where every request errors stops the run.
- Public: the 6 tasks, first 200 items each, 0-shot (D23 profile, D17 tasks), scored on the Q4_K_M GGUF by `llama-score` (`native/llama_score.cpp`, exact log-likelihoods). Mean accuracy over the 6 tasks.
- WikiText-2 PPL: D16 convention, 40 windows of 2,048, for Q4_K_M and BF16 GGUF; reported as the Q4 / BF16 ratio. Raw PPL is not compared across models (different tokenizers).
- Loops: conversation items failing the scorer's `no_loop` check (a 20-token span repeated ≥ 3 times).

**Pick rule (per tier).** Among measured models that fit, the highest mean of the three primary own-eval rates; ties go to the higher public mean. A tier where nothing fits reports "no candidate".

**E19 arms** (conversation category only, same greedy setup, the penalty applied before top-k 1):
- none: the plain own eval;
- repeat: `repeat_penalty 1.1`, `repeat_last_n 64` (a common setting; 64 is llama.cpp's default window);
- DRY: `dry_multiplier 0.8`, `dry_base 1.75`, `dry_allowed_length 2`, `dry_penalty_last_n 4096` (whole context).
- llama.cpp has no no-repeat-n-gram sampler. DRY (which penalises extending a repeated n-gram) stands in for R22's "no-repeat-n-gram".
- Runs on: each tier pick (Q4_K_M), and the original Qwen3-0.6B (BF16 GGUF) with its own none / repeat / DRY runs. The latter is R22's kill test ("the original model's conversation eval").

**Hypotheses** (each verdict: pass / fail; E19 additionally not testable):
- **E01-F (per model):** the measured smallest fitting tier equals the predicted one (table above).
- **E01-T1, T2, T4, T8:** the tier pick is T1 lfm2.5-230m, T2 lfm3-1.7b, T4 qwen3.5-2b, T8 gemma-4-e4b-it.
- **E01-S (scaling):** each larger tier's pick beats the previous distinct pick in ≥ 2 of the 3 primary categories, where "beats" means the smaller pick's rate is below the larger pick's Wilson 95 % lower bound. Not testable with fewer than 2 distinct picks.
- **E01-Q (per model):** Q4_K_M / BF16 PPL ratio ≤ 1.05 (the Gate 2 PPL check only) for lfm3-1.7b, qwen3.5-2b, qwen3.5-4b and gemma-4-e4b-it; > 1.05 for qwen3-0.6b (Phase 1: 1.08), lfm2.5-230m and qwen3.5-0.8b. The verdict is whether the prediction holds. This is not a Gate 2 claim: the public set is 200 items per task, below the n ≥ 500 the criteria ask for before publishing one.
- **E19-1 (R22 kill test, original Qwen3-0.6B, BF16):** pre-registered rule from the backlog. **R22 killed** if the best no-harm arm removes ≥ 80 % of the baseline loops. **R22 survives** otherwise. **Not testable** if the baseline has < 5 loops in 200 items.
- **E19-2 (per tier pick, Q4_K_M):** the same rule per pick.
- **E19-3 (no harm, every arm):** the arm's conversation pass rate is ≥ the Wilson 95 % lower bound of the no-penalty pass rate. "Best arm" = fewest loops among arms that pass no-harm (fewest loops overall if none does). An arm that removes loops but fails no-harm does not kill R22.

**Expected** (not a hypothesis): decode speed on Metal falls roughly with file size.

### Results (2026-12-11): E01-F, E01-T, E01-S, E01-Q, E19-1/2/3

**Source.** `make e01-tiers`, started 06:27 on code `6649a8d` with the pre-registration `db9c687`; the report was written at 13:14. Only docs commits landed during the run (no change under `src/`, `experiments/`, `native/`, `evals/`, `Makefile` or the lock file since `6649a8d`), so `tiers.json` records the HEAD at report time (`91ac318`, dirty with a docs edit). Config sha256 in `tiers.json`. Full table: [`results/e01_tiers/tiers.md`](../results/e01_tiers/tiers.md). HF download: 35,648,458,474 bytes (predicted ≈ 35.6 GB). In the committed copies of `run.log`, the server logs and `fit.json`, the absolute project-root prefix is stripped (paths are repo-relative); nothing else is changed.

**Per tier** (plain Q4_K_M; peak RSS on CPU with one 2,048-token context; own eval v2, 200 items per category, rate with Wilson 95 % lower bound).

| tier | budget MB | pick | file MB | peak RSS MB | decode tok/s Metal / CPU | conversation | extraction | tool calls | public mean | PPL Q4 ÷ BF16 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T1 | 644 | lfm2.5-230m | 153 | 383 | 420.5 / 420.7 | 49.0 (≥ 42.2) | 50.5 (≥ 43.6) | 48.5 (≥ 41.7) | 45.8 | 1.000 |
| T2 | 1,288 | lfm2.5-230m | 153 | 383 | 420.5 / 420.7 | 49.0 (≥ 42.2) | 50.5 (≥ 43.6) | 48.5 (≥ 41.7) | 45.8 | 1.000 |
| T4 | 2,577 | lfm3-1.7b | 1,100 | 1,580 | 80.8 / 61.9 | 72.5 (≥ 65.9) | 89.0 (≥ 83.9) | 86.5 (≥ 81.1) | 42.2 | 1.066 |
| T8 | 5,154 | lfm3-1.7b | 1,100 | 1,580 | 80.8 / 61.9 | 72.5 (≥ 65.9) | 89.0 (≥ 83.9) | 86.5 (≥ 81.1) | 42.2 | 1.066 |

Peak RSS of the other models: qwen3-0.6b 899, qwen3.5-0.8b 1,021, qwen3.5-2b 1,984, qwen3.5-4b 3,639, gemma-4-e4b-it 6,394 MB (above the T8 budget).

**Verdicts** (pre-registered rules above).
- **E01-F** (smallest fitting tier as predicted): qwen3-0.6b T2 **pass**; lfm2.5-230m T1 **pass**; qwen3.5-0.8b T2 **pass**; lfm3-1.7b predicted T2, measured T4 (1,580 > 1,288 MB) **fail**; qwen3.5-2b T4 **pass**; qwen3.5-4b T8 **pass**; gemma-4-e4b-it predicted T8, fits no tier (6,394 > 5,154 MB) **fail**.
- **E01-T** (tier pick as predicted): T1 lfm2.5-230m **pass**; T2 predicted lfm3-1.7b, picked lfm2.5-230m (lfm3-1.7b does not fit) **fail**; T4 predicted qwen3.5-2b, picked lfm3-1.7b (mean of the three rates 82.7 vs 59.5; qwen3.5-2b conversation 4.5 %) **fail**; T8 predicted gemma-4-e4b-it, picked lfm3-1.7b (gemma does not fit; qwen3.5-4b mean 66.5) **fail**.
- **E01-S** (scaling): one pair of distinct picks, lfm2.5-230m → lfm3-1.7b; lfm3-1.7b beats it in 3 of 3 categories **pass**.
- **E01-Q** (Q4 ÷ BF16 PPL vs the predicted side of 1.05): qwen3-0.6b 1.084 (predicted > 1.05) **pass**; lfm2.5-230m 1.000 **fail**; qwen3.5-0.8b 1.031 **fail**; lfm3-1.7b 1.066 **fail**; qwen3.5-2b 1.050 (1.0495) **pass**; qwen3.5-4b 1.051 **fail**; gemma-4-e4b-it 1.014 **pass**. 3 of 7 predictions hold. Not a Gate 2 claim.
- **E19-1** (R22 kill test, original Qwen3-0.6B, BF16 GGUF, conversation): base 89 loops in 200, pass 39.0 %. repeat 24 loops (removes 73.0 %), pass 66.0 %; DRY 8 loops (removes 91.0 %), pass 61.5 %. Best no-harm arm DRY removes ≥ 80 % → **R22 killed**.
- **E19-2** (per tier pick, Q4_K_M): lfm2.5-230m base 55 → DRY 8 (85.5 %), **killed** for this pick; lfm3-1.7b base 12 → repeat 4 (66.7 %, best arm), **survives** for this pick.
- **E19-3** (no harm, every arm): all six arms pass (each arm's pass rate ≥ the Wilson 95 % lower bound of its no-penalty rate; both arms raise the pass rate on the original and on lfm2.5-230m, and lfm3-1.7b DRY is 70.5 vs base 72.5, above its bound) **pass**.

**Notes.**
- The plain arm here is the Q4_K_M file. The original's BF16 own-eval run in this step covers conversation only (E19 arms); extraction and tool calls in BF16 run as QR step 0 (owner decision 2).
- Expected, not a hypothesis: decode speed on Metal falls with file size (420 → 28 tok/s from 153 MB to 5.3 GB), as expected.

**Owner decision on the E19 loop definition (2026-12-13).** The codex verification of Q0 at `37f7dd1` (`verify-q0-e01-tiers-37f7dd1.md`, outside the repo) found a mismatch between the registration and the scoring.
- **Deviation:** the pre-registration counts a loop as "a 20-token span repeated ≥ 3 times" (Pre-registration above, "Loops"). The scorer counted a **20-character** span repeated ≥ 3 times (`src/origami/evals/scoring.py`: `REPEAT_SPAN = 20`, applied to the text by character in `_has_loop`). Every loop count above (E19-1, E19-2, E19-3) uses 20 characters.
- **Owner decision, verbatim:** "[ORIGAMI Q0 / E19] Owner decision: A. Accept the char-based count (20 chars) as the official E19 loop definition; record the mismatch with the pre-registration (20 tokens). The E19 verdict and the R22 skip conclusion stand."
- The 20-character count is the official E19 loop definition from this decision on. No count, verdict or conclusion above changes, and nothing is re-scored.

## Phase 1 post-mortem: owner decision (2026-12-11)

### Decision record

- Reviews (read-only, no model run; evidence = the saved results at `be38fb5`): Fable (claude-fable-5-2) and Astra (gpt-6.2-astra), each without the other's answer. Synthesis: `dev-loop/origami/reviews/phase1-postmortem.md`; reviews: `reviews/postmortem/postmortem-fable-5.2.md`, `postmortem-astra-6.2.md`. Gemini (gemini-4-neon) is out of quota until 2026-12-13 and will still review.
- Owner (verbatim): 「現段階で2者一致のところはやめるでいいよ それ以外は進めたいかな」.
- **Ended**, each with the reason "ended per owner 2026-12-11 (Fable+Astra agree)":
  - the DEIM interpolation map and DEIM + LS, as FFN candidates;
  - magnitude slice (the code stays only as a negative control);
  - E04;
  - R03's DEIM drop (confirmed correct);
  - H10, H12, H14, H15 (corrected wording kept; reading notes added under [Phase 1 results](#phase-1-results-2026-12-11-verdicts-h10h15-and-gate-2));
  - the standalone re-measurement of the FFN decode speed-up.
- **Not ended (as of 2026-12-11):** H11 stays open as H11′ (Q5; *update 2026-12-14:* closed INCONCLUSIVE, see [LS standalone line closed](#ls-standalone-line-closed-owner-decision-2026-12-14)). H13 stays as a descriptive diagnostic only. E01 stays the size/runtime comparator; its Gate 2 failure stands, no waiver.
- No past verdict changes. The new Gate 2 procedure applies prospectively: [`success-criteria.md`](success-criteria.md#prospective-procedure-adopted-2026-12-11).
- Queue and states: [`research-backlog.md`](research-backlog.md#phase-1-post-mortem-owner-decision-2026-12-11).
- The Q1 tensor check also bears on how to read E01's file size and the Qwen3-0.6B row of the E01-per-tier step. That step keeps its own pre-registered rules.

### Pre-registration of Q1–Q8 and test B (2026-12-11, before any of them runs)

Rules are copied from the reviews; the source is named per test. None has run. Own-eval counts "/78" refer to the Phase 1 eval (25 / 25 / 28 items), as in the reviews; eval v2 rates are reported beside them and do not decide these rules. Every model run saves per-window NLL (prospective procedure, item 4).

**Q1. Read-only fact checks** (codex, sent by the owner; no model run). Each records the fact found and what it settles:
- (a) E01 GGUF tensor list (names, types, hashes; also the BF16 GGUF): is the tied vocabulary matrix stored twice (`token_embd` Q4_K ≈ 87.5 MB and `output` Q6_K ≈ 127.6 MB; Fable)? Yes → Q2 runs. No → E01 stays as it is and Q2 does not run.
- (b) JMMLU first-200 subject coverage (Fable: 2 subjects, abstract algebra and anatomy; 23.5 % vs 34.0 % on the full set). Confirmed → feeds the open owner question on a stratified screen subset.
- (c) R01: does a 48k vocabulary remove 17.86 % of the weights (below the 18 % target)? Confirmed → the R01 wording fix (≤ 47,161 tokens or file bytes) goes to the owner; the target is unchanged until then.
- (d) R06: is the oracle router's maximum saving 2.3 % of decode time against the 15 % rule? Confirmed → report to the owner before closing R06.
- (e) Fable's SVD check (1b) from the saved Gram: the activation-whitened rank-614 truncation error of `down_proj` in layers 12–15 vs the activation + LS error at the same bytes saved (interpolated from `diagnose.json`). If SVD's error is not lower, R02's FFN form would be ended by measurement: report to the owner first. If it is lower, Q7 runs.

**Q1 results (2026-12-11, read-only, checked at e7be88b; no model run).** Source: codex Q1 report, kept outside the repo (with its tensor list, check script and logs). Inputs are files already in the repo or its local caches: the E01 GGUFs, `results/ffn/rows/orig.serve.json`, `results/ffn/rows/ffn-activation-ls-0.5.serve.json`, `results/ffn/eval_outputs/`, `results/ffn/samples/orig/jmmlu.jsonl`, `results/public_bench/samples/jmmlu.jsonl`, `artifacts/ffn/gram/manifest.json`, `results/ffn/diagnose.json`.
- **(a) confirmed:** the vocabulary matrix is stored twice. Both GGUFs (Q4_K_M and BF16) hold 311 tensors and 751,632,384 elements, against the model's 596,049,920. The difference, 155,582,464, is exactly one 1,024 × 151,936 vocabulary matrix. In the Q4_K_M file, `token_embd` is Q4_K (87,515,136 B) and `output` is Q6_K (127,626,240 B). The HF config has `tie_word_embeddings=true`. Tied estimate from the real file size: 396,704,704 B keeping the Q6_K copy, 356,593,600 B keeping the Q4_K copy; header and alignment changes not included. **Triggers Q2.** The byte match of the two BF16 matrices was not checked here; it stays Q2 step 0. Q2 has not run.
- **(b) confirmed:** the first 200 JMMLU items are two subjects: abstract_algebra 24/99 and anatomy 23/101, 47/200 = 23.50 %. Full set: 56 subjects, 2,565/7,536 = 34.04 %. **Triggers:** material for the owner's open question on a stratified screen subset; no decision is recorded here.
- **(c) confirmed:** a 48,000-token vocabulary removes (151,936 − 48,000) × 1,024 = 106,430,464 weights = 17.855965 % (< 18 %). The largest vocabulary that reaches 18 % is 47,161 (18.000103 %; 47,162 gives 17.999931 %). **R01:** 48k misses 18 % by arithmetic; reported to the owner; not ended or re-targeted. The 18 % target is unchanged.
- **(d) unclear:** on the saved fixed inputs, keep-0.5 activation + LS saves at most 1.69 % of decode time (512 → 128 tokens; 1.32 % at 128 → 128) and 1.938 % end to end, so a fixed-input mix is bounded by 1.938 % e2e. The saved own-eval outputs have scores and token counts but no per-request timing, so the oracle router cannot be timed: neither the 2.3 % bound nor the shortfall against the 15 % rule is established. **R06 stays open**; no report-before-close is triggered.
- **(e) unclear:** the saved Gram's SHA256 matches its manifest. Activation-whitened rank-614 relative error of `down_proj` (all / held-out measured): layer 12 12.885 / 15.812 %, layer 13 12.954 / 15.607 %, layer 14 12.343 / 14.773 %, layer 15 11.995 / 14.229 %. Weights cut: down only 2,523,136 (0.4233 % of the model); all three FFN matrices 7,569,408 (1.2699 %). The byte-matched activation + LS keep points are 0.933160 (vs down only) and 0.799479 (vs all three), outside the saved points (0.125–0.75), so the pre-registered equal-bytes comparison cannot be interpolated: SVD vs LS is undecided. **Triggers:** R02 is not closed; it stays a Q7 candidate after R01, and an ending result would be reported to the owner first.

**Owner decisions on Q1 (2026-12-11, pre-registered before any use; nothing uses them until codex has verified this commit).**
- **R01 vocabulary (Q1(c)):** the 18 % target stays. The R01 kill test's 48k arm runs at **47,161 tokens** instead of 48,000 (the largest vocabulary that removes ≥ 18 %: 18.000103 %). The 32k arm is unchanged. Every other R01 condition is unchanged. Source: owner decision 2026-12-11.
- **JMMLU screen sample (Q1(b)):** for all future screening, JMMLU's "first 200 items" is replaced by a sample stratified evenly across all 56 subjects.
  - Rule: 3 items per subject (168), plus a 4th item in 32 subjects chosen by a fixed seed: 200 items. Seed **20261211**, one `random.Random(seed)` generator: first `sample(subjects, 32)` over the subjects in sorted order picks the 32 subjects with a 4th item; then, for each subject in sorted order, `sample(range(n_subject), k)` picks k = 3 or 4 rows of that subject's test CSV, in the order the loader (`origami.public.jmmlu.read_archive`) reads the pinned ZIP. `doc_id` is the item's position in the loader's list (the lm-eval `doc_id`).
  - Script: `scripts/jmmlu_screen_sample.py`. Item list: `evals/jmmlu_screen/items.tsv` (`doc_id`, `subject`, `subject_row`; ids only, no question text), SHA256 `d9c59f2e033fab6836ce130d434ffc399304fa9c1f36c69c143a8b4ba43d2467`. Built twice from the pinned ZIP with identical output (Python 3.12); no model run.
  - Forward only: past verdicts stay as recorded. Disclosure: the earlier first-200 set covered 2 subjects (abstract_algebra 99, anatomy 101) and the original scored 23.50 % on it vs 34.04 % on the full set.
  - The BF16 baseline is re-measured on the new sample before any comparison uses it, as its own heavy job (**JB** in the backlog queue), just before the first queued item that scores JMMLU.
  - Queued items that score JMMLU (public set), with the step and the registered line that sets it:
    - Q2, arm T: "own eval and public subset through the existing harness".
    - QR, every candidate: "stage A screen, then stage B confirm".
    - R01 / Q3: "Gate 2 met" (stage A, then stage B).
    - Q6, only after a PASS: "A pass still needs full Gate 2 confirmation" (stage A, then stage B).
    - R11 (test B sits inside it): "the paired public-mean drop against E00 PASSes under the prospective procedure (1.0-pt margin, stage A then stage B)", and against the control "its public mean is not worse by a FAIL".
  - Each of them screens JMMLU (Q2's public subset, or stage A) on this stratified sample against the JB BF16 baseline. Stage B, where it runs, uses the full task or a sample sized per the prospective procedure (for QR, R01, Q6 and R11: the full task, owner decision 2026-12-11, "Stage B public set").
  - Checked against their registered rules, these score no public set: Q4 (llama-perplexity; arm I: own eval and llama-perplexity), Q5 (PPL, own eval, held-out / in-sample error), Q7 (R02 rule: PPL or own-eval mean vs plain Q4), Q8 (R08: tool exact match and RAM; R16: tool-name accuracy and latency), test B (tool-call exact match and paired NLL).
  - So JB runs after Q1 and before Q2: the original BF16 GGUF through `llama-score`, the runtime Q2 and QR use. If a later item scores JMMLU in a different runtime, the original BF16 is re-measured on the same sample in that runtime as its own heavy job just before it.

**JB results (2026-12-11; the BF16 JMMLU baseline on the stratified screen sample, run as registered above; no pass or fail).**
- Run: the original Qwen3-0.6B BF16 GGUF (`artifacts/e01/qwen3-0.6b-bf16.gguf`, sha256 `b3314af7…51cf6bac`, 1,509,347,264 bytes) through `llama-score`, llama.cpp b13151 (`f7c9e791`). Settings are Q0's public-task settings: lm-eval's JMMLU task (`origami.public.jmmlu`), 0-shot, n_ctx 2,049 (score_ctx 2,048 + 1), 4 threads, all layers on the GPU, seeds 0. Only the items differ: the 200 doc_ids of `evals/jmmlu_screen/items.tsv`, sha256 at run time `d9c59f2e…a4ba43d2467` (the registered value); each doc_id was checked against the loader's subject and subject row before scoring. Driver: `scripts/jb_run.py`, run from 6e75dbf (the tree differed only by that new, untracked script).
- **Result: 71/200 = 35.50 %, Wilson 95 % [29.20 %, 42.35 %].** 56 subjects, 3 or 4 items each; per-subject k/n and per-item records (doc_id, subject, subject row, chosen, gold, correct, the four letter log-likelihoods) are in `results/jb/qwen3-0.6b/jb.json` and `jb_records.jsonl` (per-item files are kept private). The argmax matched lm-eval's `acc` on every item.
- Wall time 42.2 s for scoring (46.4 s for the whole process). Peak RSS: `llama-score` 1,931,214,848 B; driver 567,017,472 B. Raw log, command and disk readings stay outside the repo with a SHA256 list, as for Q0.
- Context only, not a target: the first-200 BF16 score was 47/200 (23.50 %; torch harness) and the full set 2,565/7,536 (34.04 %). Q2 has not started.

**Q2. E01-R step 0 + arm T** (Fable 5.2; only if Q1(a) confirms the duplicate; runs as R01 step 0).
- Step 0: `token_embd.weight` and `output.weight` in the BF16 GGUF are byte-identical. If not, stop; E01 stays.
- Arm T: a GGUF without `output.weight`, quantized to Q4_K_M; llama.cpp b13151 must load it and generate. The loader change it needs is a code change made at that time.
- Measure: file bytes; llama-perplexity on the same 40 chunks; own eval and public subset through the existing harness; tool calls made on the 24 call-expected items (original 16, E01 6).
- **T PASS:** loads and generates; file ≤ 412 MB (≥ 15 % below 484.2 MB); llama-perplexity ≤ 18.53 (E01's 18.44 + 0.5 %); own eval ≥ 30/78 (E01 has 33). Then T becomes the Gate 1 reference and every "% of file" number is restated.
- **T FAIL:** anything else. E01 stays, with the reason recorded.

**Q2 results (2026-12-11; run as registered above; verdict: step 0 PASS, arm T PASS).**
- Step 0: in `artifacts/e01/qwen3-0.6b-bf16.gguf` (sha256 `b3314af7…51cf6bac`), `token_embd.weight` and `output.weight` are both BF16, shape [1024, 151936], 311,164,928 bytes, sha256 `8f29acf5…b410acfb6`: **byte-identical, PASS.** Read with gguf-py's `GGUFReader`; `results/q2/qwen3-0.6b/step0.json`.
- Build: `scripts/q2_tied_gguf.py` copies the BF16 GGUF without `output.weight` (every other tensor and every metadata key unchanged): 1,198,182,272 bytes, 310 tensors. `llama-quantize … Q4_K_M` (b13151, `f7c9e791`) gives the arm T file `artifacts/q2/qwen3-0.6b-tied-q4_k_m.gguf`, sha256 `d3cc1186…2f75f41`. Against E01 the only tensor differences are: `output.weight` (Q6_K) is gone, and `token_embd.weight` is Q6_K (127,626,240 bytes) instead of Q4_K (87,515,136 bytes), because llama-quantize gives a tied embedding the output type.
- Loader change (the registered "code change made at that time"): llama.cpp b13151 needs none, since Qwen3's `output` falls back to `token_embd` when absent. The torch harness that produced E01's own eval (`origami.ffn.row`, weights dequantized from the GGUF) did need one. `origami.ffn.gguf_weights.load_into` now keeps the LM head tied to `token_embd` when the file has no `output.weight`; files that have it load as before. Two tests were added in `tests/test_ffn.py`.
- Arm T, each registered condition:
  - Loads and generates: `llama-perplexity` ran all 40 chunks, and `llama-server` returned a 32-token greedy completion (" Tokyo. The capital of the United States is Washington, D.C. …"), both exit 0. **PASS.**
  - File: **396,704,640 bytes** (396.7 MB), 18.07 % below E01's 484,219,840. Rule ≤ 412 MB: **PASS.**
  - llama-perplexity on the same 40 chunks (ctx 2048, `-ngl 99`, same text file, sha256 `696cca6b…c4dfae83`): **18.4295 ± 0.30086** (E01 18.4397 ± 0.30105). Rule ≤ 18.53: **PASS.**
  - Own eval (Phase 1 eval, 78 items; E01's harness and profile: `origami.ffn.row --stage serve`, MPS fp32, seed 0): **36/78** = conversation pass 9/25 + extraction exact 16/25 + tool exact 11/28 (E01 7 + 16 + 10 = 33). Wilson 95 % [35.5 %, 57.1 %], descriptive. Rule ≥ 30/78: **PASS.** The frozen own-eval floors (30/60/35, eval v2) apply to tests registered after Q2, so they are not a Q2 rule.
  - **Arm T: PASS.**
- Reported beside, deciding nothing:
  - Tool calls made on the 24 call-expected items: T 7, E01 6, original 16. T made no call on the 4 no-call items.
  - Public subset in E01's torch harness (`--stage score`, CPU fp32, E01's score profile, first 200 items per task), acc T vs E01: arc_easy 0.500 / 0.500, arc_challenge 0.255 / 0.245, hellaswag 0.415 / 0.415, piqa 0.675 / 0.670, winogrande 0.580 / 0.590, JMMLU first 200 0.210 / 0.205. Torch WikiText-2 PPL (40 windows): 21.13 vs 21.16. The first-200 JMMLU figure is context only, because the screen sample replaced it.
  - JMMLU screen (stratified sample, `llama-score`, JB's settings and items; `scripts/q2_jmmlu.py`): **T 63/200 = 31.50 %, Wilson 95 % [25.46 %, 38.23 %]**, vs JB BF16 71/200 = 35.50 % [29.20 %, 42.35 %]. Paired: both right 53, T only 10, JB only 18, neither 119. Q2 registers no JMMLU threshold, so this has no verdict.
- Registered consequence of T PASS: "T becomes the Gate 1 reference and every '% of file' number is restated." Owner decision 2 (written later) makes the Gate 1 size reference the smallest stock quantization that passes Gate 2, found by QR (with the same tied-vocabulary fix), and keeps E01 as the size/runtime comparator. These two conflict. Only the verdict is recorded here: no "% of file" number is restated and the comparator is not changed. Which rule applies goes to the owner. Resolved by the owner decision of 2026-12-11 below ("Owner decision on the Gate 1 reference after Q2"): owner decision 2 applies, T's PASS stands as a build/sanity verdict, and the clause is superseded forward only.
- Wall time and peak RSS (`/usr/bin/time -l`):
  - tied BF16 build: 3.8 s, 1,765,834,752 B;
  - quantize: 2.8 s, 1,204,699,136 B;
  - llama-perplexity: 41.4 s, 1,474,527,232 B;
  - own eval: 361.4 s, 6,983,909,376 B;
  - generation check: 3.2 s, 1,026,736,128 B;
  - torch public subset: 288.5 s, 7,572,520,960 B;
  - JMMLU screen: 51.8 s, `llama-score` 817,823,744 B.
- Run from d6156ca. The tree differed only by the loader change, its tests and the two new scripts, all committed with these results. Results are in `results/q2/qwen3-0.6b/` (`q2.json` holds the verdicts). Raw logs, commands and disk readings stay outside the repo with a SHA256 list.

**Owner decision on the Gate 1 reference after Q2 (2026-12-11, relayed by the owner's assistant; forward only).** It
resolves the conflict recorded in "Q2 results" between Q2's registered consequence and owner decision 2. Quoted:
- "owner decision 2 stands. The Gate 1 size reference is the smallest stock quant that gets a confirmed Gate 2 PASS under the prospective procedure."
- "The Q2 tied-vocab fix applies to every QR candidate, as already registered."
- "T (tied Q4_K_M, 396.7 MB) is QR's first candidate. It is not the reference unless it passes Gate 2."
- "T's Q2 PASS stands as a build/sanity verdict."
- "Q2's 'T becomes the Gate 1 reference' clause is superseded, forward only."
- "T scored 63/200 on the JMMLU screen vs JB 71/200. Score it under the registered QR procedure; do not add a new threshold."
- After QR, the queue continues to R01 (Q3) at 47,161 tokens.

What this changes and what it does not:
- No past verdict changes. Q2's step 0 PASS and arm T PASS stand as recorded; no "% of file" number is restated; E01 stays the size/runtime comparator.
- QR is no longer on hold. It runs as registered (candidate order, tied-vocabulary fix, stage A then B, stop rule, INCONCLUSIVE handling and frozen floors 30 / 60 / 35 % all unchanged); T is its first candidate, scored like any other. No new threshold is added.
- Q3 keeps its registration (arms 32k and 47,161; 18 % target). Its open points (corpus, the rule that cuts or fills the seen set to the arm size, always-kept tokens, prompt-token counting for the ≤ 5 % rule, base file) are not settled by this decision.

**QR candidate 1 results: T (2026-12-11; run as registered in "QR. Reference quant search", "Own-eval procedure" and success-criteria.md "Prospective procedure"; verdict: FAIL at stage A).**
- Candidate: T, Q2's tied-vocabulary Q4_K_M (`artifacts/q2/qwen3-0.6b-tied-q4_k_m.gguf`, 396,704,640 bytes, sha256 `d3cc1186…2f75f41`), already built and checked in Q2. Reference: the original BF16 GGUF (sha256 `b3314af7…51cf6bac`). Runtime: Q0's settings (`experiments/e01_tiers.toml`), llama.cpp b13151 (`f7c9e791`): public tasks through `llama-score` (0-shot, n_ctx 2,049, 4 threads, all layers on the GPU, seeds 0), own eval through `llama-server` (eval v2, plain arm).
- Stage A screen, the six public tasks, paired per item against the original on the same items:
  - Items: first 200 of ARC-Easy, ARC-Challenge, HellaSwag, PIQA and WinoGrande, as in Q0 (a stratified sample for these five is still an open owner question); JMMLU on the stratified screen sample (`evals/jmmlu_screen/items.tsv`, seed 20261211) against JB's records.
  - The original had no `llama-score` run on the five non-JMMLU tasks (Q0 scored only Q4_K_M), so it was scored on them first, as the same-runtime reference. T's JMMLU screen re-run matches Q2's records item for item.

  | task (n = 200) | original k | T k | both | original only | T only | neither | drop (pts) | paired 95 % (pts) | McNemar p |
  |---|---|---|---|---|---|---|---|---|---|
  | ARC-Easy | 118 | 101 | 93 | 25 | 8 | 74 | 8.5 | [2.98, 14.02] | 0.0046 |
  | ARC-Challenge | 55 | 51 | 43 | 12 | 8 | 137 | 2.0 | [−2.38, 6.38] | 0.50 |
  | HellaSwag | 87 | 83 | 81 | 6 | 2 | 111 | 2.0 | [−0.76, 4.76] | 0.29 |
  | PIQA | 133 | 135 | 129 | 4 | 6 | 61 | −1.0 | [−4.10, 2.10] | 0.75 |
  | WinoGrande | 122 | 116 | 101 | 21 | 15 | 63 | 3.0 | [−2.88, 8.88] | 0.41 |
  | JMMLU screen | 71 (JB) | 63 | 53 | 18 | 10 | 119 | 4.0 | [−1.17, 9.17] | 0.18 |

  - Six-task mean drop: exactly 37/1200 = **3.083 pts**. Per-task variance of the mean difference is s²/n; the mean's is the sum over 36, as registered. Paired 95 % interval **[1.196, 4.971] pts**.
  - Rule (success-criteria.md, "Prospective procedure", item 2): FAIL only if this lower bound is above the 1.0-pt margin. 1.196 > 1.0: **stage A FAIL.** With the n-denominator variance the lower bound is 1.201, which is the same call. The per-task rule is not applied at stage A.
- Stage B: **not run** (stage A FAIL). No WikiText-2 per-window NLL was scored for T.
- Own eval (eval v2, 200 items per category, paired against the original's records; Newcombe's paired score interval; floors frozen 30 / 60 / 35 %). This is reported per candidate as the QR row asks, and it does not change the stage A verdict:

  | category | original k | T k | both | original only | T only | neither | drop (pp) | paired 95 % (pp) | McNemar p | floor | category |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | conversation (pass) | 78 | 51 (25.5 %) | 33 | 45 | 18 | 104 | 13.5 | [5.82, 20.96] | 0.0009 | 30 %: not met | FAIL |
  | extraction (exact) | 135 | 127 (63.5 %) | 120 | 15 | 7 | 58 | 4.0 | [−0.67, 8.65] | 0.13 | 60 %: met | INCONCLUSIVE |
  | tool calls (exact, 200) | 88 | 52 (26.0 %) | 49 | 39 | 3 | 109 | 18.0 | [12.01, 23.80] | < 0.0001 | 35 %: not met | FAIL |

  - Two categories FAIL, so the own eval is a FAIL. Extraction was not enlarged, because the own eval already FAILs and the source of items past 200 is still an open owner question.
- **Verdict for T: FAIL** (stage A). It is not the Gate 1 size reference. Per the QR row, a FAIL moves to the next candidate (Q5_K_S), which has **not** been started. The stock-layout Q4_K_M has also not yet been scored under this procedure. No registered hypothesis is tested by QR alone, so no failed hypothesis is recorded.
- Wall time (whole process, `/usr/bin/time -l`) and peak RSS, all exit 0:
  - original, five tasks: 123 s, `llama-score` 2,019,016,704 B;
  - T, five tasks: 114 s, 907,968,512 B;
  - T, JMMLU screen: 48 s, 820,707,328 B;
  - T, own eval: 602 s, `llama-server` 5,552,783,360 B.
- Run from 7b06423. The tree differed only by the new driver `scripts/qr_run.py`, `scripts/qr_stats.py`, `src/origami/paired.py` and its tests, all committed with these results. Results: `results/qr/qwen3-0.6b/bf16/stageA/` and `results/qr/qwen3-0.6b/T/`, with the verdict in `qr_T.json`. Raw logs, commands, the server log and disk readings stay outside the repo with a SHA256 list.

**QR candidate order after T (pre-registration, 2026-12-11, written before candidate 2 is scored).** The owner kept the earlier decision: the QR registration's "the stock-layout Q4_K_M (the E01 file) is then also scored" is carried out now, as candidate 2, before Q5_K_S. No rule, threshold, floor, seed or item changes.
- Candidate 2: the stock-layout Q4_K_M, the E01 file `artifacts/e01/qwen3-0.6b-q4_k_m.gguf`, 484,219,840 B, sha256 `5a66c1be5dc3196aa33dc1bed397aaee85042362d46298bc56ec7c2c4c1e3f75`. It is scored exactly as T: the same `llama-score` settings, seeds, items, BF16 reference records and paired statistics (`scripts/qr_stats.py` with exact boundary comparisons, 0811fe9).
- Then the tied builds already made (stock `llama-quantize` b13151 `f7c9e79` from the tied BF16, sha256 `42b83edd…af5b7a962`, no imatrix), in this order:
  - Q5_K_S: 436,616,064 B, sha256 `becdc9efc062f59ea3faf4d4b4a48c65ffe95b26bf2cebe2e221ff23415ed6ea`.
  - Q5_K_M: 444,414,848 B, sha256 `dfb8ccea8a1f9eaea440333706fe7e3c6477e792ec885b8f49e9bf6dfa7c3476`.
  - Q6_K: 495,106,944 B, sha256 `3ef4b8335928452984f74a86855a8648e2d414c67f9b19361027627fc9fe2f22`.
  - Q8_0: 639,446,912 B, sha256 `95954f6b8ec11e5ffa62fb6e50644c68c58af9262d29ea875cc1683d1072792d`.
- Stop at the first confirmed PASS. The Gate 1 size reference stays the smallest existing quantization with a confirmed Gate 2 PASS; the stock Q4_K_M is an existing quantization, so it becomes the reference only with a confirmed PASS. E01's Phase 1 FAIL stays a past verdict and waives nothing either way.
- Stage B and the own eval (eval v2 against the frozen 30 / 60 / 35 % floors, 5 pp Newcombe margin) run only if stage A does not FAIL. T's own eval was reported beside its stage A FAIL; for candidate 2 it is not run after a stage A FAIL, because it cannot change that verdict.

**QR candidate 2 results: stock Q4_K_M (2026-12-11; run as registered in "QR. Reference quant search" and success-criteria.md "Prospective procedure", in the order recorded in "QR candidate order after T"; verdict: FAIL at stage A).**
- Candidate: the stock-layout Q4_K_M, the E01 file (`artifacts/e01/qwen3-0.6b-q4_k_m.gguf`, 484,219,840 bytes, sha256 `5a66c1be5dc3196aa33dc1bed397aaee85042362d46298bc56ec7c2c4c1e3f75`; checked against that value at run time). Reference, runtime, settings, seeds and items exactly as for T: the original BF16's stage A records from candidate 1 (`results/qr/qwen3-0.6b/bf16/stageA/`) and JB's JMMLU screen records, llama.cpp b13151 (`f7c9e791`), `llama-score` 0-shot, n_ctx 2,049, 4 threads, all layers on the GPU, seeds 0.
- Stage A screen, paired per item against the original on the same items:

  | task (n = 200) | original k | stock Q4_K_M k | both | original only | stock only | neither | drop (pts) | paired 95 % (pts) | McNemar p |
  |---|---|---|---|---|---|---|---|---|---|
  | ARC-Easy | 118 | 98 | 90 | 28 | 8 | 74 | 10.0 | [4.27, 15.73] | 0.0012 |
  | ARC-Challenge | 55 | 49 | 41 | 14 | 8 | 137 | 3.0 | [−1.59, 7.59] | 0.29 |
  | HellaSwag | 87 | 83 | 81 | 6 | 2 | 111 | 2.0 | [−0.76, 4.76] | 0.29 |
  | PIQA | 133 | 135 | 128 | 5 | 7 | 60 | −1.0 | [−4.40, 2.40] | 0.77 |
  | WinoGrande | 122 | 118 | 101 | 21 | 17 | 61 | 2.0 | [−4.05, 8.05] | 0.63 |
  | JMMLU screen | 71 (JB) | 67 | 53 | 18 | 14 | 115 | 2.0 | [−3.55, 7.55] | 0.60 |

  - Six-task mean drop: exactly 3/100 = **3.000 pts**. Paired 95 % interval **[1.025, 4.975] pts** (variance as registered: per-task s²/n, summed and divided by 36).
  - Rule: FAIL only if the lower bound is above the 1.0-pt margin. 1.025 > 1.0, decided exactly (squared gap against Z95² × the exact variance, `scripts/qr_stats.py`, 0811fe9): **stage A FAIL.** With the n-denominator variance the lower bound is 1.029, the same call. The per-task rule is not applied at stage A.
- Stage B: **not run** (stage A FAIL). No WikiText-2 per-window NLL was scored.
- Own eval: **not run**, as pre-registered for this candidate (it runs only if stage A does not FAIL, and cannot change a stage A FAIL).
- **Verdict for the stock Q4_K_M: FAIL** (stage A). It is not the Gate 1 size reference. E01's Phase 1 FAIL stays a past verdict. Against T (candidate 1) the six-task mean drop is 3.000 vs 3.083 pts and both FAIL at stage A; The two files differ only in the vocabulary tensors (T: tied `token_embd` in Q6_K and no `output`; this file: `token_embd` Q4_K and `output` Q6_K, per Q2), so a similar result was expected. Next per the QR row: the tied Q5_K_S, **not started**.
- Wall time (whole process, `/usr/bin/time -l`) and peak RSS, all exit 0: five tasks 111 s, 993,345,536 B; JMMLU screen 49 s, 906,379,264 B. Free space on / stayed at 41 GiB.
- Run from 656d747. The tree differed only by the `stock-q4_k_m` entry in `scripts/qr_run.py` (sha256 checked) and a skip in `scripts/qr_stats.py` when a candidate has no own-eval records, both committed with these results; T's stats files re-derive unchanged. Results: `results/qr/qwen3-0.6b/stock-q4_k_m/`, with the verdict in `qr_stock-q4_k_m.json`. Raw logs, commands and disk readings stay outside the repo with a SHA256 list.

**Stage B public set (owner decision, 2026-12-11; pre-registered before any stage B scoring).** Owner decision: at stage B the public set is the **full task**: every item of ARC-Easy, ARC-Challenge, HellaSwag, PIQA and WinoGrande, and all 7,536 JMMLU questions (the pinned test split). The original BF16 is re-scored the same way, on the same runtime, as the reference. It applies to **QR, R01 (Q3), Q6 and R11**, and it settles, for these four, success-criteria.md's "the full task, or a sample sized from the observed disagreement" (item 2). No threshold, margin, floor, seed or item rule changes; nothing else in R01, Q6 or R11 changes.
- QR stage B, for a candidate that does not FAIL stage A. Every part below is already registered and is restated here, not added:
  - **Public set:** the five tasks with every item and JMMLU with every question, scored through `llama-score` with stage A's scorer, settings and seeds (`experiments/e01_tiers.toml`, llama.cpp b13151 `f7c9e791`, 0-shot, n_ctx 2,049, 4 threads, all layers on the GPU, seeds 0; `scripts/qr_run.py` `public MODEL 0` and `jmmlu-full`), paired per item against the BF16 run on the same items.
  - **Six-task mean:** the mean of the six per-task drops, with variance equal to the sum of per-task s²/n divided by 36 (sample variance registered; the n-denominator variant reported). PASS if the upper bound ≤ 1.0 pt, FAIL if the lower bound > 1.0 pt, compared exactly.
  - **Per-task rule:** only on tasks whose paired 95 % half-width is below 2.0 pts: PASS if the upper bound ≤ 2.0 pts, FAIL if the lower bound > 2.0 pts, compared exactly. On the other tasks a per-task drop is a flag, not a FAIL.
  - **PPL:** WikiText-2, the 40 windows of Q0's settings (context 2,048, stride 2,048), per-window mean token NLL for BF16 and the candidate, paired over windows (`origami.paired.window_interval`). PASS if the upper bound ≤ ln 1.05, FAIL if the lower bound > ln 1.05.
  - **Own eval:** eval v2, 200 items per category, plain arm, against the original's records that set the frozen floors (conversation: Q0's E19 plain arm; extraction and tool calls: QR step 0; both b13151 with the same config). Per category: floors 30 / 60 / 35 % and the 5 pp Newcombe margin, as in "Own-eval procedure". Items past 200 still need the open owner decision on their source, so a category that is INCONCLUSIVE at 200 is not enlarged before the owner answers.
  - **Combination** (success-criteria.md, Gate 2 and "Prospective procedure", item 3): a confirmed PASS needs every endpoint to PASS (the six-task mean, the per-task rule on qualifying tasks, PPL and all three own-eval categories). Any FAIL is a FAIL. Otherwise the result is INCONCLUSIVE, handled per the QR block (recorded with its point scores, then the next candidate).

**QR candidate 3 results: tied Q5_K_S (2026-12-11 to 12; run as registered in "QR. Reference quant search", "QR candidate order after T", "Stage B public set" and success-criteria.md "Prospective procedure"; verdict: FAIL at stage B, own eval extraction).**
- Candidate: the tied Q5_K_S (`artifacts/q2/qwen3-0.6b-tied-q5_k_s.gguf`, 436,616,064 bytes, sha256 `becdc9efc062f59ea3faf4d4b4a48c65ffe95b26bf2cebe2e221ff23415ed6ea`; checked at run time). Reference: the original BF16 GGUF (sha256 `b3314af7…51cf6bac`). Runtime and settings as for T: llama.cpp b13151 (`f7c9e791`), `experiments/e01_tiers.toml`, `llama-score` 0-shot, n_ctx 2,049, 4 threads, all layers on the GPU, seeds 0; own eval through `llama-server` (eval v2, plain arm).
- Stage A screen (same items and BF16 records as candidates 1 and 2):

  | task (n = 200) | original k | Q5_K_S k | both | original only | Q5_K_S only | neither | drop (pts) | paired 95 % (pts) | McNemar p |
  |---|---|---|---|---|---|---|---|---|---|
  | ARC-Easy | 118 | 112 | 107 | 11 | 5 | 77 | 3.0 | [−0.91, 6.91] | 0.21 |
  | ARC-Challenge | 55 | 58 | 51 | 4 | 7 | 138 | −1.5 | [−4.75, 1.75] | 0.55 |
  | HellaSwag | 87 | 83 | 82 | 5 | 1 | 112 | 2.0 | [−0.39, 4.39] | 0.22 |
  | PIQA | 133 | 132 | 130 | 3 | 2 | 65 | 0.5 | [−1.70, 2.70] | 1.0 |
  | WinoGrande | 122 | 122 | 111 | 11 | 11 | 67 | 0.0 | [−4.61, 4.61] | 1.0 |
  | JMMLU screen | 71 (JB) | 68 | 58 | 13 | 10 | 119 | 1.5 | [−3.21, 6.21] | 0.68 |

  - Six-task mean drop: exactly 11/1200 = **0.917 pts**, paired 95 % **[−0.572, 2.405] pts** (n-denominator variant [−0.568, 2.401]). The lower bound is not above 1.0 pt: **stage A does not FAIL**, so stage B runs.
- Stage B public set: the full task, as pinned in "Stage B public set". The original BF16 was re-scored on every item with the same runtime and settings (`results/qr/qwen3-0.6b/bf16/stageB/`). Statistics: `scripts/qr_stageb_stats.py` (exact boundary comparisons, sample variance).

  | task | n | original k | Q5_K_S k | both | original only | Q5_K_S only | neither | drop (pts) | paired 95 % (pts) | half-width | McNemar p | per-task rule | result |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | ARC-Easy (test) | 2,376 | 1,441 | 1,412 | 1,336 | 105 | 76 | 859 | 1.221 | [0.112, 2.329] | 1.109 | 0.037 | applies | INCONCLUSIVE |
  | ARC-Challenge (test) | 1,172 | 367 | 362 | 334 | 33 | 28 | 777 | 0.427 | [−0.880, 1.733] | 1.306 | 0.61 | applies | PASS |
  | HellaSwag (validation) | 10,042 | 3,768 | 3,711 | 3,627 | 141 | 84 | 6,190 | 0.568 | [0.275, 0.860] | 0.293 | 0.0002 | applies | PASS |
  | PIQA (validation) | 1,838 | 1,246 | 1,227 | 1,196 | 50 | 31 | 561 | 1.034 | [0.075, 1.993] | 0.959 | 0.045 | applies | PASS |
  | WinoGrande (validation) | 1,267 | 717 | 725 | 651 | 66 | 74 | 476 | −0.631 | [−2.462, 1.199] | 1.831 | 0.55 | applies | PASS |
  | JMMLU (all 7,536) | 7,536 | 2,562 | 2,361 | 2,012 | 550 | 349 | 4,625 | 2.667 | [1.890, 3.445] | 0.778 | < 0.0001 | applies | INCONCLUSIVE |

  - Every half-width is below 2.0 pts, so the per-task rule applies to all six tasks and there are no flags. JMMLU's drop (exactly 67/2512) has an upper bound above 2.0 pts and a lower bound of 1.890, not above 2.0: INCONCLUSIVE. ARC-Easy's upper bound is 2.329: INCONCLUSIVE.
  - Six-task mean drop **0.881 pts**, paired 95 % **[0.412, 1.349] pts** (n-denominator variant [0.412, 1.349]). The upper bound is above 1.0 and the lower bound is not: **INCONCLUSIVE**.
  - PPL (WikiText-2, 40 windows of 2,047 scored tokens, 81,880 tokens): per-window mean token NLL difference 0.0318, paired 95 % **[0.0279, 0.0358]** nats, against ln 1.05 = 0.0488; as a PPL ratio [1.0282, 1.0364]; pooled ratio 1.0323 (BF16 PPL 19.550). The upper bound is ≤ ln 1.05: **PASS**.
- Own eval (eval v2, 200 items per category, paired against the original's records; Newcombe's paired score interval; floors frozen 30 / 60 / 35 %; 0 request errors):

  | category | original k | Q5_K_S k | both | original only | Q5_K_S only | neither | drop (pp) | paired 95 % (pp) | McNemar p | floor | category |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | conversation (pass) | 78 | 86 (43.0 %) | 50 | 28 | 36 | 86 | −4.0 | [−11.77, 3.86] | 0.38 | 30 %: met | PASS |
  | extraction (exact) | 135 | 112 (56.0 %) | 109 | 26 | 3 | 62 | 11.5 | [6.35, 16.54] | < 0.0001 | 60 %: not met | FAIL |
  | tool calls (exact, 200) | 88 | 99 (49.5 %) | 81 | 7 | 18 | 94 | −5.5 | [−10.36, −0.57] | 0.043 | 35 %: met | PASS |

  - Extraction FAILs on both counts: 56.0 % is below its 60 % floor, and the lower bound of the drop, 6.35 pp, is above the 5 pp margin. All 200 extraction outputs parsed as JSON; the misses are wrong field values.
- **Verdict for the tied Q5_K_S: FAIL** (Gate 2 combination: any FAIL is a FAIL; the FAIL is own-eval extraction). The other endpoints: the six-task mean and the ARC-Easy and JMMLU per-task results are INCONCLUSIVE; PPL, the other four per-task results, conversation and tool calls PASS. It is not the Gate 1 size reference. Next per the QR row: the tied Q5_K_M, **not started**. No registered hypothesis is tested by QR alone, so no failed hypothesis is recorded.
- Wall time (whole process, `/usr/bin/time -l`) and peak RSS (largest child), all exit 0, one job at a time:
  - BF16, full five tasks: 2,738 s, 2,010,890,240 B; full JMMLU: 1,448 s, 1,934,131,200 B; PPL: 83 s, 2,304,655,360 B (BF16 total 4,269 s).
  - Q5_K_S, stage A five tasks: 116 s, 945,799,168 B; JMMLU screen: 49 s, 859,996,160 B.
  - Q5_K_S, full five tasks: 2,948 s, 1,044,807,680 B; full JMMLU: 1,572 s, 860,995,584 B; PPL: 86 s, 1,231,585,280 B; own eval: 545 s, `llama-server` 5,748,834,304 B (stage B total 5,151 s).
  - Free space on / stayed at 41–42 GiB. No download: the dataset cache was the same size before and after.
- Run from cb326fd (BF16 stage B). The candidate's stage B jobs record 3acfed2, because five docs-only commits (concept v0.6 / v0.7 notes, README, a success-criteria.md note on RAM tiers) landed on this branch during the run. No script, source, config or eval file differs between the two commits. In both cases the tree differed only by the `tied-q5_k_s` entry in `scripts/qr_run.py` (sha256 checked) and the new `scripts/qr_stageb_stats.py` with its tests, all committed with these results. Results: `results/qr/qwen3-0.6b/bf16/stageB/` and `results/qr/qwen3-0.6b/tied-q5_k_s/`, with the verdict in `qr_tied-q5_k_s.json`. Raw logs, commands, the server log and disk readings stay outside the repo with a SHA256 list.

**QR candidate 4 results: tied Q5_K_M (2026-12-12; run as registered in "QR. Reference quant search", "QR candidate order after T", "Stage B public set" and success-criteria.md "Prospective procedure"; verdict: INCONCLUSIVE at stage B).**
- Candidate: the tied Q5_K_M (`artifacts/q2/qwen3-0.6b-tied-q5_k_m.gguf`, 444,414,848 bytes, sha256 `dfb8ccea8a1f9eaea440333706fe7e3c6477e792ec885b8f49e9bf6dfa7c3476`; checked at run time). Reference: the original BF16 GGUF (sha256 `b3314af7…51cf6bac`). Runtime and settings as for candidate 3: llama.cpp b13151 (`f7c9e791`), `experiments/e01_tiers.toml`, `llama-score` 0-shot, n_ctx 2,049, 4 threads, all layers on the GPU, seeds 0; own eval through `llama-server` (eval v2, plain arm).
- Stage A screen (same items and BF16 records as candidates 1 to 3):

  | task (n = 200) | original k | Q5_K_M k | both | original only | Q5_K_M only | neither | drop (pts) | paired 95 % (pts) | McNemar p |
  |---|---|---|---|---|---|---|---|---|---|
  | ARC-Easy | 118 | 114 | 109 | 9 | 5 | 77 | 2.0 | [−1.67, 5.67] | 0.42 |
  | ARC-Challenge | 55 | 53 | 47 | 8 | 6 | 139 | 1.0 | [−2.67, 4.67] | 0.79 |
  | HellaSwag | 87 | 87 | 85 | 2 | 2 | 111 | 0.0 | [−1.97, 1.97] | 1.0 |
  | PIQA | 133 | 134 | 131 | 2 | 3 | 64 | −0.5 | [−2.70, 1.70] | 1.0 |
  | WinoGrande | 122 | 117 | 111 | 11 | 6 | 72 | 2.5 | [−1.54, 6.54] | 0.33 |
  | JMMLU screen | 71 (JB) | 65 | 60 | 11 | 5 | 124 | 3.0 | [−0.91, 6.91] | 0.21 |

  - Six-task mean drop: exactly 1/75 = **1.333 pts**, paired 95 % **[−0.033, 2.699] pts** (n-denominator variant [−0.029, 2.696]). The lower bound is not above 1.0 pt: **stage A does not FAIL**, so stage B runs.
- Stage B public set: the full task, against the committed BF16 stage B run (`results/qr/qwen3-0.6b/bf16/stageB/`, same runtime and settings, not re-run). Statistics: `scripts/qr_stageb_stats.py` (exact boundary comparisons, sample variance).

  | task | n | original k | Q5_K_M k | both | original only | Q5_K_M only | neither | drop (pts) | paired 95 % (pts) | half-width | McNemar p | per-task rule | result |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | ARC-Easy (test) | 2,376 | 1,441 | 1,442 | 1,375 | 66 | 67 | 868 | −0.042 | [−0.994, 0.909] | 0.952 | 1.0 | applies | PASS |
  | ARC-Challenge (test) | 1,172 | 367 | 362 | 332 | 35 | 30 | 775 | 0.427 | [−0.922, 1.775] | 1.349 | 0.62 | applies | PASS |
  | HellaSwag (validation) | 10,042 | 3,768 | 3,721 | 3,648 | 120 | 73 | 6,201 | 0.468 | [0.197, 0.739] | 0.271 | 0.0009 | applies | PASS |
  | PIQA (validation) | 1,838 | 1,246 | 1,238 | 1,211 | 35 | 27 | 565 | 0.435 | [−0.404, 1.275] | 0.840 | 0.37 | applies | PASS |
  | WinoGrande (validation) | 1,267 | 717 | 710 | 655 | 62 | 55 | 495 | 0.552 | [−1.121, 2.226] | 1.674 | 0.58 | applies | INCONCLUSIVE |
  | JMMLU (all 7,536) | 7,536 | 2,562 | 2,385 | 2,130 | 432 | 255 | 4,719 | 2.349 | [1.669, 3.028] | 0.680 | < 0.0001 | applies | INCONCLUSIVE |

  - Every half-width is below 2.0 pts, so the per-task rule applies to all six tasks and there are no flags. JMMLU's drop (exactly 59/2512) has an upper bound above 2.0 pts and a lower bound of 1.669, not above 2.0: INCONCLUSIVE. WinoGrande's upper bound is 2.226: INCONCLUSIVE.
  - Six-task mean drop **0.698 pts**, paired 95 % **[0.265, 1.132] pts** (n-denominator variant [0.265, 1.132]). The upper bound is above 1.0 and the lower bound is not: **INCONCLUSIVE**.
  - PPL (WikiText-2, 40 windows of 2,047 scored tokens, 81,880 tokens): per-window mean token NLL difference 0.0274, paired 95 % **[0.0245, 0.0303]** nats, against ln 1.05 = 0.0488; as a PPL ratio [1.0248, 1.0308]; pooled ratio 1.0278 (PPL 20.093 vs BF16 19.550). The upper bound is ≤ ln 1.05: **PASS**.
- Own eval (eval v2, 200 items per category, paired against the original's records; Newcombe's paired score interval; floors frozen 30 / 60 / 35 %; 0 request errors; extraction JSON rate 1.0, tool-call parse rate 1.0):

  | category | original k | Q5_K_M k | both | original only | Q5_K_M only | neither | drop (pp) | paired 95 % (pp) | McNemar p | floor | category |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | conversation (pass) | 78 | 83 (41.5 %) | 46 | 32 | 37 | 85 | −2.5 | [−10.60, 5.65] | 0.63 | 30 %: met | INCONCLUSIVE |
  | extraction (exact) | 135 | 122 (61.0 %) | 116 | 19 | 6 | 59 | 6.5 | [1.58, 11.38] | 0.015 | 60 %: met | INCONCLUSIVE |
  | tool calls (exact, 200) | 88 | 95 (47.5 %) | 84 | 4 | 11 | 101 | −3.5 | [−7.34, 0.37] | 0.12 | 35 %: met | PASS |

  - Every floor is met. Conversation's and extraction's upper bounds (5.65 and 11.38 pp) are above the 5 pp margin and their lower bounds are not: INCONCLUSIVE. Not enlarged past 200: the source of further items is still an open owner decision ("Stage B public set", own eval).
- **Verdict for the tied Q5_K_M: INCONCLUSIVE** (Gate 2 combination: no endpoint FAILs, and not all PASS). INCONCLUSIVE endpoints: the six-task mean, the WinoGrande and JMMLU per-task results, conversation and extraction. PASS: PPL, the other four per-task results and tool calls. Per the QR row it is recorded with its point scores and listed as **"unresolved, may be smaller"**, not a PASS, and it is not the Gate 1 size reference. Next per the QR row: the tied Q6_K, **not started**. No registered hypothesis is tested by QR alone, so no failed hypothesis is recorded.
- Wall time (whole process, `/usr/bin/time -l`) and peak RSS (largest child), all exit 0, one job at a time:
  - Q5_K_M, stage A five tasks: 110 s, 958,660,608 B; JMMLU screen: 49 s, 868,270,080 B.
  - Q5_K_M, full five tasks: 2,922 s, 1,044,545,536 B; full JMMLU: 1,557 s, 869,466,112 B; PPL: 84 s, 1,237,827,584 B; own eval: 585 s, `llama-server` 8,645,771,264 B (stage B total 5,148 s).
  - Free space on / stayed at 42 GiB. No download: the dataset cache was the same size before and after.
- Run from 7ff372e. The tree differed only by the `tied-q5_k_m` entry in `scripts/qr_run.py` (sha256 checked), committed with these results; no commit landed on the branch during the run. Results: `results/qr/qwen3-0.6b/tied-q5_k_m/`, with the verdict in `qr_tied-q5_k_m.json`. Raw logs, commands, the server log and disk readings stay outside the repo with a SHA256 list.

**QR candidate 5 results: tied Q6_K (2026-12-12; run as registered in "QR. Reference quant search", "QR candidate order after T", "Stage B public set" and success-criteria.md "Prospective procedure"; verdict: INCONCLUSIVE at stage B).**
- Candidate: the tied Q6_K (`artifacts/q2/qwen3-0.6b-tied-q6_k.gguf`, 495,106,944 bytes, sha256 `3ef4b8335928452984f74a86855a8648e2d414c67f9b19361027627fc9fe2f22`). Size and sha256 were checked at run time and match the pin in "QR candidate order after T". Reference: the original BF16 GGUF (sha256 `b3314af7…51cf6bac`). Runtime and settings are the same as for candidates 3 and 4: llama.cpp b13151 (`f7c9e791`), `experiments/e01_tiers.toml`, `llama-score` 0-shot, n_ctx 2,049, 4 threads, all layers on the GPU, seeds 0. The own eval ran through `llama-server` (eval v2, plain arm).
- Stage A screen (same items and BF16 records as candidates 1 to 4):

  | task (n = 200) | original k | Q6_K k | both | original only | Q6_K only | neither | drop (pts) | paired 95 % (pts) | McNemar p |
  |---|---|---|---|---|---|---|---|---|---|
  | ARC-Easy | 118 | 121 | 116 | 2 | 5 | 77 | −1.5 | [−4.09, 1.09] | 0.45 |
  | ARC-Challenge | 55 | 59 | 53 | 2 | 6 | 139 | −2.0 | [−4.76, 0.76] | 0.29 |
  | HellaSwag | 87 | 85 | 85 | 2 | 0 | 113 | 1.0 | [−0.38, 2.38] | 0.5 |
  | PIQA | 133 | 136 | 132 | 1 | 4 | 63 | −1.5 | [−3.69, 0.69] | 0.38 |
  | WinoGrande | 122 | 120 | 117 | 5 | 3 | 75 | 1.0 | [−1.78, 3.78] | 0.73 |
  | JMMLU screen | 71 (JB) | 73 | 64 | 7 | 9 | 120 | −1.0 | [−4.93, 2.93] | 0.80 |

  - Six-task mean drop: exactly −1/150 = **−0.667 pts**, paired 95 % **[−1.774, 0.441] pts** (n-denominator variant [−1.772, 0.438]). The lower bound is not above 1.0 pt, so **stage A does not FAIL** and stage B runs.
- Stage B public set: each full task, against the committed BF16 stage B run (`results/qr/qwen3-0.6b/bf16/stageB/`, same runtime and settings, not re-run). Statistics come from `scripts/qr_stageb_stats.py` (exact boundary comparisons, sample variance), which also checked the registered full item counts, the 40-window set and every per-item acc.

  | task | n | original k | Q6_K k | both | original only | Q6_K only | neither | drop (pts) | paired 95 % (pts) | half-width | McNemar p | per-task rule | result |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | ARC-Easy (test) | 2,376 | 1,441 | 1,454 | 1,404 | 37 | 50 | 885 | −0.547 | [−1.316, 0.222] | 0.769 | 0.20 | applies | PASS |
  | ARC-Challenge (test) | 1,172 | 367 | 374 | 355 | 12 | 19 | 786 | −0.597 | [−1.528, 0.334] | 0.931 | 0.28 | applies | PASS |
  | HellaSwag (validation) | 10,042 | 3,768 | 3,759 | 3,701 | 67 | 58 | 6,216 | 0.090 | [−0.129, 0.308] | 0.218 | 0.47 | applies | PASS |
  | PIQA (validation) | 1,838 | 1,246 | 1,251 | 1,224 | 22 | 27 | 565 | −0.272 | [−1.019, 0.475] | 0.747 | 0.57 | applies | PASS |
  | WinoGrande (validation) | 1,267 | 717 | 707 | 683 | 34 | 24 | 526 | 0.789 | [−0.389, 1.967] | 1.178 | 0.24 | applies | PASS |
  | JMMLU (all 7,536) | 7,536 | 2,562 | 2,620 | 2,249 | 313 | 371 | 4,603 | −0.770 | [−1.450, −0.090] | 0.680 | 0.029 | applies | PASS |

  - Every half-width is below 2.0 pts, so the per-task rule applies to all six tasks, and there are no flags. Every upper bound is ≤ 2.0 pts, so all six PASS. JMMLU's interval lies wholly below zero: the Q6_K scores higher than BF16 there (exactly −29/3768).
  - Six-task mean drop **−0.218 pts**, paired 95 % **[−0.548, 0.112] pts** (n-denominator variant [−0.547, 0.112]). The upper bound is ≤ 1.0, so the mean is a **PASS**.
  - PPL (WikiText-2, 40 windows of 2,047 scored tokens, 81,880 tokens): the per-window mean token NLL difference is −0.0040, paired 95 % **[−0.0060, −0.0021]** nats, against ln 1.05 = 0.0488. As a PPL ratio that is [0.9941, 0.9979], and the pooled ratio is 0.9960 (PPL 19.471 vs BF16 19.550). The upper bound is ≤ ln 1.05, so PPL is a **PASS**.
- Own eval (eval v2, 200 items per category, paired against the original's records; Newcombe's paired score interval; floors frozen at 30 / 60 / 35 %). There were 0 request errors; the extraction JSON rate was 1.0 and the tool-call parse rate 1.0.

  | category | original k | Q6_K k | both | original only | Q6_K only | neither | drop (pp) | paired 95 % (pp) | McNemar p | floor | category |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | conversation (pass) | 78 | 80 (40.0 %) | 47 | 31 | 33 | 89 | −1.0 | [−8.82, 6.84] | 0.90 | 30 %: met | INCONCLUSIVE |
  | extraction (exact) | 135 | 133 (66.5 %) | 129 | 6 | 4 | 61 | 1.0 | [−2.28, 4.28] | 0.75 | 60 %: met | PASS |
  | tool calls (exact, 200) | 88 | 89 (44.5 %) | 85 | 3 | 4 | 108 | −0.5 | [−3.25, 2.25] | 1.0 | 35 %: met | PASS |

  - Every floor is met. Conversation's upper bound (6.84 pp) is above the 5 pp margin and its lower bound is not, so conversation is INCONCLUSIVE: 64 of its 200 items are discordant. It was not enlarged past 200, because the source of further items is still an open owner decision ("Stage B public set", own eval).
- **Verdict for the tied Q6_K: INCONCLUSIVE.** By the Gate 2 combination, no endpoint FAILs and not all of them PASS. The only INCONCLUSIVE endpoint is own-eval conversation. Everything else PASSes: the six-task mean, all six per-task results, PPL, extraction and tool calls. Per the QR row it is recorded with its point scores and listed as **"unresolved, may be smaller"**. It is not a PASS and not the Gate 1 size reference. Next per the QR row: the tied Q8_0, **not started**. QR alone tests no registered hypothesis, so no failed hypothesis is recorded.
- Wall time (whole process, `/usr/bin/time -l`) and peak RSS (largest child). Every job exited 0, one job at a time:
  - Q6_K stage A: the five tasks took 107 s, 1,007,157,248 B; the JMMLU screen took 46 s, 918,093,824 B.
  - Q6_K stage B: the full five tasks took 2,834 s, 1,055,506,432 B; the full JMMLU 1,497 s, 919,732,224 B; PPL 83 s, 1,287,815,168 B; the own eval 631 s, with `llama-server` at 6,597,279,744 B. Stage B total: 5,045 s.
  - Free space on / stayed at 42 GiB. Nothing was downloaded: the dataset cache was the same size before and after.
- Run from 5b3a5ce. The tree differed only by the `tied-q6_k` entry in `scripts/qr_run.py` (sha256 checked), which is committed with these results. No commit landed on the branch during the run. Results are in `results/qr/qwen3-0.6b/tied-q6_k/`, with the verdict in `qr_tied-q6_k.json`. Raw logs, commands, the server log and disk readings stay outside the repo, with a SHA256 list.

**QR candidate 6 results: tied Q8_0 (2026-12-12; run as registered in "QR. Reference quant search", "QR candidate order after T", "Stage B public set" and success-criteria.md "Prospective procedure"; verdict: INCONCLUSIVE at stage B; the last candidate in the order).**
- Candidate: the tied Q8_0 (`artifacts/q2/qwen3-0.6b-tied-q8_0.gguf`, 639,446,912 bytes, sha256 `95954f6b8ec11e5ffa62fb6e50644c68c58af9262d29ea875cc1683d1072792d`). Size and sha256 were checked at run time and match the pin in "QR candidate order after T". Reference: the original BF16 GGUF (sha256 `b3314af7…51cf6bac`). Runtime and settings are the same as for candidates 3 to 5: llama.cpp b13151 (`f7c9e791`), `experiments/e01_tiers.toml`, `llama-score` 0-shot, n_ctx 2,049, 4 threads, all layers on the GPU, seeds 0. The own eval ran through `llama-server` (eval v2, plain arm).
- Stage A screen (same items and BF16 records as candidates 1 to 5):

  | task (n = 200) | original k | Q8_0 k | both | original only | Q8_0 only | neither | drop (pts) | paired 95 % (pts) | McNemar p |
  |---|---|---|---|---|---|---|---|---|---|
  | ARC-Easy | 118 | 118 | 116 | 2 | 2 | 80 | 0.0 | [−1.96, 1.96] | 1.0 |
  | ARC-Challenge | 55 | 57 | 54 | 1 | 3 | 142 | −1.0 | [−2.96, 0.96] | 0.63 |
  | HellaSwag | 87 | 87 | 87 | 0 | 0 | 113 | 0.0 | [0.00, 0.00] | 1.0 |
  | PIQA | 133 | 133 | 133 | 0 | 0 | 67 | 0.0 | [0.00, 0.00] | 1.0 |
  | WinoGrande | 122 | 122 | 120 | 2 | 2 | 76 | 0.0 | [−1.96, 1.96] | 1.0 |
  | JMMLU screen | 71 (JB) | 71 | 69 | 2 | 2 | 127 | 0.0 | [−1.96, 1.96] | 1.0 |

  - Six-task mean drop: exactly −1/600 = **−0.167 pts**, paired 95 % **[−0.821, 0.488] pts** (n-denominator variant [−0.820, 0.486]). The lower bound is not above 1.0 pt, so **stage A does not FAIL** and stage B runs.
- Stage B public set: each full task, against the committed BF16 stage B run (`results/qr/qwen3-0.6b/bf16/stageB/`, same runtime and settings, not re-run). Statistics come from `scripts/qr_stageb_stats.py` (exact boundary comparisons, sample variance), which also checked the registered full item counts, the 40-window set and every per-item acc.

  | task | n | original k | Q8_0 k | both | original only | Q8_0 only | neither | drop (pts) | paired 95 % (pts) | half-width | McNemar p | per-task rule | result |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | ARC-Easy (test) | 2,376 | 1,441 | 1,448 | 1,434 | 7 | 14 | 921 | −0.295 | [−0.673, 0.083] | 0.378 | 0.19 | applies | PASS |
  | ARC-Challenge (test) | 1,172 | 367 | 367 | 362 | 5 | 5 | 800 | 0.000 | [−0.529, 0.529] | 0.529 | 1.0 | applies | PASS |
  | HellaSwag (validation) | 10,042 | 3,768 | 3,770 | 3,754 | 14 | 16 | 6,258 | −0.020 | [−0.127, 0.087] | 0.107 | 0.86 | applies | PASS |
  | PIQA (validation) | 1,838 | 1,246 | 1,243 | 1,240 | 6 | 3 | 589 | 0.163 | [−0.157, 0.483] | 0.320 | 0.51 | applies | PASS |
  | WinoGrande (validation) | 1,267 | 717 | 704 | 694 | 23 | 10 | 540 | 1.026 | [0.139, 1.913] | 0.887 | 0.035 | applies | PASS |
  | JMMLU (all 7,536) | 7,536 | 2,562 | 2,596 | 2,502 | 60 | 94 | 4,880 | −0.451 | [−0.774, −0.129] | 0.323 | 0.0076 | applies | PASS |

  - Every half-width is below 2.0 pts, so the per-task rule applies to all six tasks, and there are no flags. Every upper bound is ≤ 2.0 pts, so all six PASS. WinoGrande's drop (exactly 13/1267) has a lower bound above zero but an upper bound of 1.913, within 2.0.
  - Six-task mean drop **0.071 pts**, paired 95 % **[−0.129, 0.270] pts** (n-denominator variant [−0.128, 0.270]). The upper bound is ≤ 1.0, so the mean is a **PASS**.
  - PPL (WikiText-2, 40 windows of 2,047 scored tokens, 81,880 tokens): the per-window mean token NLL difference is −0.0016, paired 95 % **[−0.0022, −0.0010]** nats, against ln 1.05 = 0.0488. As a PPL ratio that is [0.9978, 0.9990], and the pooled ratio is 0.9984 (PPL 19.518 vs BF16 19.550). The upper bound is ≤ ln 1.05, so PPL is a **PASS**.
- Own eval (eval v2, 200 items per category, paired against the original's records; Newcombe's paired score interval; floors frozen at 30 / 60 / 35 %). There were 0 request errors; the extraction JSON rate was 1.0 and the tool-call parse rate 1.0.

  | category | original k | Q8_0 k | both | original only | Q8_0 only | neither | drop (pp) | paired 95 % (pp) | McNemar p | floor | category |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | conversation (pass) | 78 | 67 (33.5 %) | 47 | 31 | 20 | 102 | 5.5 | [−1.52, 12.44] | 0.16 | 30 %: met | INCONCLUSIVE |
  | extraction (exact) | 135 | 133 (66.5 %) | 131 | 4 | 2 | 63 | 1.0 | [−1.64, 3.65] | 0.69 | 60 %: met | PASS |
  | tool calls (exact, 200) | 88 | 92 (46.0 %) | 87 | 1 | 5 | 107 | −2.0 | [−4.56, 0.57] | 0.22 | 35 %: met | PASS |

  - Every floor is met. Conversation's upper bound (12.44 pp) is above the 5 pp margin and its lower bound is not, so conversation is INCONCLUSIVE. It was not enlarged past 200, because the source of further items is still an open owner decision ("Stage B public set", own eval).
- **Verdict for the tied Q8_0: INCONCLUSIVE.** By the Gate 2 combination, no endpoint FAILs and not all of them PASS. The only INCONCLUSIVE endpoint is own-eval conversation. Everything else PASSes: the six-task mean, all six per-task results, PPL, extraction and tool calls. It is not a PASS and not the Gate 1 size reference. QR alone tests no registered hypothesis, so no failed hypothesis is recorded.
- **End of the QR order with no PASS.** The tied Q8_0 is the last candidate pinned in "QR candidate order after T", and no candidate in the order has a PASS. Each one's verdict:
  - T, the tied Q4_K_M: FAIL at stage A.
  - The stock Q4_K_M: FAIL at stage A.
  - The tied Q5_K_S: FAIL at stage B.
  - The tied Q5_K_M: INCONCLUSIVE at stage B.
  - The tied Q6_K: INCONCLUSIVE at stage B.
  - The tied Q8_0: INCONCLUSIVE at stage B.

  The registered rule ("QR. Reference quant search") for this case reads: "If no candidate has a confirmed PASS, record "no PASS confirmed among the searched candidates" (with each one's verdict) and report to the owner (Fable P7's alternative). Run no further candidates." Accordingly: **no PASS confirmed among the searched candidates**. This is reported to the owner, and no further candidate is run. Nothing beyond that rule is decided here.
- Wall time (whole process, `/usr/bin/time -l`) and peak RSS (largest child). Every job exited 0, one job at a time:
  - Q8_0 stage A: the five tasks took 105 s, 1,150,697,472 B; the JMMLU screen took 45 s, 1,062,256,640 B.
  - Q8_0 stage B: the full five tasks took 2,731 s, 1,199,685,632 B; the full JMMLU 1,434 s, 1,064,009,728 B; PPL 82 s, 1,432,076,288 B; the own eval 725 s, with `llama-server` at 8,542,371,840 B. Stage B total: 4,972 s.
  - Free space on / stayed at 42 GiB. Nothing was downloaded: the dataset cache was the same size before and after.
- Run from 195c33c. The tree differed only by the `tied-q8_0` entry in `scripts/qr_run.py` (sha256 checked), which is committed with these results. No commit landed on the branch during the run. Results are in `results/qr/qwen3-0.6b/tied-q8_0/`, with the verdict in `qr_tied-q8_0.json`. Raw logs, commands, the server log and disk readings stay outside the repo, with a SHA256 list.

**Q3. R01 kill test** (backlog rule; vocabulary arms 32k and 47,161 per the owner decision 2026-12-11 above, otherwise unchanged): ≥ 18 % of params removed, Gate 2 met, own-eval prompt tokens up ≤ 5 %. If it fails by arithmetic (Q1(c)), report to the owner before running or recording a verdict. Stage B public set: the full task, with BF16 re-scored the same way on the same runtime (owner decision 2026-12-11, "Stage B public set").

**Q3 pre-registration (owner decisions 2026-12-11).** Two drafts were written independently, one by Claude and one by Codex, on the five open points of Q3 (listed under "Owner decision on the Gate 1 reference after Q2"). They agreed on points 2–5 in substance and differed on point 1. The owner chose (a) corpus A (Claude's draft), (b) nesting yes, and (c) NLL per byte for R01's WikiText-2 check. This block settles all five points. The R01 rule, the 18 % target, the arms (32,000 and 47,161), seed 20261211, the floors and every success-criteria threshold are unchanged, and no threshold is added.

1. **Corpus (owner answer (a) = A).**
   - Sources: JA is jawiki-20261201 part 1 (`jawiki-20261201-pages-articles-multistream1.xml-p1p114794.bz2`), pinned by the dump's sha1, with its sha256 recorded on download. EN is the local enwiki-20261001 extract (sha256 `a945452e…1c8309b`).
   - Only main-namespace, non-redirect pages are used.
   - JA pages: every `<page>` in the part file with `<ns>` 0 and no `<redirect>` element. The body is the revision `<text>`, read with Python's `xml.etree.ElementTree`, which decodes XML entities. All JA pages are used (except those the eval-text rule below excludes), so their order does not matter.
   - EN pages and titles come from the extract's own inventory (`inventory.jsonl`, sha256 `6ef5a2c5…db5b79d1`, 23,743 rows, recorded in the extract's manifest). Each row gives `title`, `global_offset` and `bytes`. The page body is the extract's bytes `[global_offset, global_offset + bytes)`, checked against the row's `sha256` and decoded as UTF-8. The offsets are contiguous and end at the file size (1,181,167,547 B), so no boundary is guessed from the text. The extractor that built the file already kept only namespace 0, non-redirect wikitext pages.
   - Extractor: `mwparserfromhell` 0.7.3, `mwparserfromhell.parse(body).strip_code(normalize=True, collapse=True, keep_template_params=False)` (the library defaults), applied to every JA and EN page body. Its output is used as is.
   - Selection tokenizer: the original HF tokenizer, `Qwen/Qwen3-0.6B` at `c1899de289a04d12100db370d81485cdf75e47ca` (the D1 pin), called as `tokenizer(text, add_special_tokens=False, split_special_tokens=True)`. Special-token text is not parsed, and no BOS or EOS is added.
   - Tokenization is per article: each page's stripped text is one call, and no joiner is added between pages. Reason: no token spans two pages, the counts do not depend on a joiner choice, and newline tokens inside an article are counted as the model meets them. A per-line split would drop those.
   - JA and EN get an equal token share. The EN order is `random.Random(20261211).shuffle` applied to the list of the 23,743 EN pages in the extract's order (`inventory.jsonl` row order). Walk that order and add each page's tokens. Stop after the first page that brings the EN count to the JA count or above; that last article is kept whole, so EN may exceed JA by at most that one article. If the EN pages run out first, take them all and report the shortfall (JA count − EN count). Nothing else changes.
   - WikiText-2 exclusion, EN only: an EN page is skipped in the walk (it adds no tokens) when its title key matches a WikiText-2 article title key. The WikiText-2 titles are the article heading lines (`^ = (?!=)(.+?) = $`, one `=` on each side) of the train, validation and test splits of `Salesforce/wikitext` `wikitext-2-raw-v1` at the pinned revision `b08601e0`. The sha256 of the train and validation files is recorded when they are read. Title key: Unicode NFKC, then delete every whitespace character and every `@`, then `casefold()`. This maps WikiText-2's spaced forms to the Wikipedia title, e.g. ` = Ise @-@ class battleship = ` and `Ise-class battleship` both give `ise-classbattleship`. JA pages are not filtered by title.
   - The corpus contains no eval text: no eval, eval_v2, calibration or JMMLU. Unit: the whole article, JA and EN alike. An article is excluded (it adds no tokens; in the EN walk it is skipped like a WikiText-2 match) when its stripped text, put through the title key above, contains as a substring the title key of any eval string. Eval strings, each item's field as one whole string: `user` (conversation and tool-call items) and `text` (extraction items) of every item in `evals/eval`, `evals/eval_v2` and `evals/calibration`; and `question` of every question in the pinned JMMLU test set read by `origami.public.jmmlu` (all 7,536, since stage B may use the full set). No length minimum and no partial match. The rule runs before the EN walk. The number of excluded articles per language and per eval source is reported; no eval text or item id is written to the repo.
   - Counts: a token's corpus count is its total occurrences over the JA and EN token sequences together.
   - Versions: Python 3.12 (`requires-python`), `transformers` 5.27.0 and `tokenizers` 0.23.3 from `uv.lock`, run in the locked environment. `mwparserfromhell` is not in `uv.lock`: 0.7.3 exactly. The exact Python version, the installed versions of these three packages and the lockfile's sha256 are recorded in the run output; a version other than the pinned ones stops the run.
   - Codex's alternative was raw wikitext, the first 64 MiB per language, 50:50 by bytes. It was not adopted: raw markup would spend vocabulary slots, and Gate 2's PPL text is WikiText-2.
2. **Cut / fill (both drafts; owner answer (b) nesting = yes).**
   - Start from the always-kept set (point 3).
   - Rank the seen tokens by corpus count, descending; break ties by old id, ascending.
   - Walk the list. Add each token together with any merge ancestors not yet kept, if they fit within N; otherwise skip the token and continue. A token's merge ancestors are the two parts of the merge that makes it in the tied BF16 GGUF's merge list, taken recursively down to the byte tokens.
   - If the walk ends below N, fill with unseen normal tokens in old-id order, each with its ancestors, until N is reached. In the fill, as in the walk, the unit is the candidate together with its missing ancestors: if that whole set does not fit in the remaining slots, the candidate is skipped and the fill goes on.
   - If the candidates run out before N, the list is not built: the arms are fixed at 32,000 and 47,161 and `scripts/q3_r01.py` refuses a kept list of any other size. The run stops and reports the shortfall (N − kept count); the arm is not built smaller.
   - New ids follow the old-id order.
   - Nesting (Codex's rule, adopted with (b)): the 47,161 list starts from the final 32,000 set, fill included. It re-scans the same candidate order from the top. Every candidate not yet kept, including the high-frequency ones skipped at 32,000 for lack of room, is added with its missing ancestors if that fits within 47,161; otherwise it is skipped. The fill rule then applies as above. So the 32,000 set is a subset of the 47,161 set.
   - Kept ancestors that were never seen as final tokens are counted and reported.
3. **Always kept.**
   - 282 tokens, counted inside N:
     - the 256 byte tokens;
     - all 20 control tokens (type 3);
     - the 6 user-defined template tokens (`<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `<think>`, `</think>`).
   - The 267 PAD rows (type 5) are dropped.
4. **The ≤ 5 % prompt rule.**
   - The count covers all 600 eval v2 prompts, rendered as text exactly as the eval runner renders them: chat template, tool definitions, `enable_thinking` as in `origami.evals.runner.render`, and the generation prompt.
   - Each rendered prompt, as the same bytes, is tokenized by llama.cpp's tokenizer from the original tied BF16 GGUF and from each reduced BF16 GGUF. On both sides special tokens are parsed: the template's special-token text, such as `<|im_start|>` and `<tool_call>`, maps to its special id. No BOS or EOS is added beyond what the rendered text holds.
   - The test is on the total for each arm: 100 × reduced ≤ 105 × original.
   - Counts per category and a count over the raw user text alone are reported as descriptive only.
5. **Base file.**
   - The base is the Q2 tied BF16: 1,198,182,272 B, sha256 `42b83edd…af5b7a962`.
   - The removal denominator is 596,049,920 elements. On it, the 47,161 arm removes 18.000103 % and the 32,000 arm removes 20.604728 %.
   - The Q4_K_M of each reduced file uses the same quantizer build and settings as T.

**Gate 2 PPL unit for R01 (owner answer (c)).**
- For R01 only, Gate 2's WikiText-2 check compares NLL per byte on WikiText-2 (test), reduced vs original. A trimmed tokenizer turns the same text into more tokens, so per-token PPL is not comparable.
- Windows are fixed in text bytes and are the same for both models:
  - Text: the test split joined as in `origami.public.wikitext.load_text`, as UTF-8 bytes.
  - Cut it with the original GGUF's llama.cpp tokenizer into Q0's windows (`ppl_context` 2,048 tokens, stride 2,048, the first `ppl_windows` = 40). Window i is the byte range from the start of its first token to the end of its last. A boundary that falls inside a UTF-8 character moves forward to the next character start.
  - Each model tokenizes each window's text by itself with its own tokenizer, with BOS handled as in `scripts/qr_run.py ppl`, and scores the window as one sequence (context = that window's token count + 1). As now, the first token of a window is not scored.
  - Bytes are counted per token, on the token's raw bytes (its llama.cpp piece, special rendering off), never on decoded characters. A window's tokens' bytes join back to exactly the window's bytes. A token that holds part of a UTF-8 character counts the bytes it holds; the character is not assigned to one token. BOS has 0 bytes. If a model's raw token bytes for a window do not join back to exactly the window's bytes, the run stops and reports the window; it is not skipped or repaired.
  - A model's scored bytes in a window are the window's bytes minus the bytes of its own unscored first token, so the two models' scored bytes can differ by their first tokens. This is kept as is and both counts are reported. If a window has 0 scored bytes for either model, the run stops and reports the window; it is not skipped or given a value.
  - A model's NLL per byte is the total NLL of its scored tokens over all 40 windows divided by the total scored bytes over all 40 windows (natural log): b for the original, c for the reduced model. Per-window values (window NLL ÷ window scored bytes) are kept for the paired report.
- **1.05× rule (owner decision 2026-12-11):** the bound applies to byte-level perplexity, exp(NLL per byte). The test is exp(c − b) ≤ 1.05, i.e. c − b ≤ ln(1.05). It is not c ≤ 1.05 × b. This keeps the meaning of the earlier PPL ratio; only the unit changes, scoped to R01, and no threshold is added.
- How it is decided: Gate 2's PPL rule carried over unchanged (`success-criteria.md`, "PASS / FAIL / INCONCLUSIVE" and "Perplexity"), with per-window NLL per byte in place of per-window mean token NLL. The per-window differences d_w = c_w − b_w over the 40 windows go through `origami.paired.window_interval` (paired 95 % interval over windows). PASS if the upper bound ≤ ln(1.05); FAIL if the lower bound > ln(1.05); INCONCLUSIVE otherwise. The interval's centre is the equal-weight mean of d_w; windows differ slightly in scored bytes, so it can differ slightly from the pooled c − b. Both, and exp(c − b), are reported; the verdict comes from the interval, as in Gate 2 today.
- All other Gate 2 conditions are unchanged:
  - the own-eval v2 floors of 30 / 60 / 35 %, with the 5 pp paired margin;
  - JMMLU stage A → B under the prospective procedure.

**Known build step (not a decision).** The own-eval harness tokenizes with the base HF tokenizer. R01 needs either a matching reduced HF tokenizer or a llama.cpp path before Gate 2 can be scored.

**Q3 results (2026-12-12): R01 kill test FAIL. Both arms fail the ≤ 5 % prompt rule. The 32k arm also fails Gate 2's byte-level PPL; the 47,161 arm passes it. Own eval and JMMLU not scored (stopped there per the owner).**
- Verdict path. The registered R01 rule is "Pass: ≥ 18 % of params removed, Gate 2 met, own-eval prompt tokens up ≤ 5 %. Fail: otherwise." Each arm fails the prompt condition, so neither can pass whatever the unscored Gate 2 parts give. The R01 kill test therefore FAILs by its registered rule. Nothing in the pre-registration was changed.
- Corpus A (`results/q3/corpus.json`).
  - Inputs:
    - JA dump `jawiki-20261201-pages-articles-multistream1.xml-p1p114794.bz2`, downloaded from dumps.wikimedia.org: 409,419,560 B, sha1 `c5751e63…a792aa07` (matches the dump's sha1sums), sha256 `1b41e38c…e1bb00`.
    - EN extract and inventory as pinned (`a945452e…1c8309b`, `6ef5a2c5…db5b79d1`).
  - Versions: Python 3.12.13, transformers 5.27.0, tokenizers 0.23.3 (locked env, `uv.lock` sha256 `366a7cbf…c38f6a`), and mwparserfromhell 0.7.3 in a separate venv layered on the locked one (`uv.lock` untouched).
  - WikiText-2 titles at `b08601e0`:
    - train: 629 titles, sha256 `e83889ba…c0d9f7`;
    - validation: 60 titles, `204929b7…511c4c`;
    - test: 62 titles, `5f1bea06…246d91`;
    - 742 distinct keys in all.
  - Eval strings: 78 / 600 / 45 / 7,536 (eval / eval_v2 / calibration / JMMLU).
  - JA:
    - 80,524 pages in the file, of which 59,625 are ns 0 non-redirect.
    - 1 article was excluded for eval text (source: JMMLU; 0 for eval, eval_v2 and calibration).
    - 59,624 articles used, 293,003,401 tokens.
  - EN:
    - 0 articles excluded for eval text; 23 skipped as WikiText-2 title matches.
    - The walk used all 23,720 remaining pages: 134,448,539 tokens.
    - **Shortfall 158,554,862 tokens.** EN ran out before reaching JA. Per the block, all pages were taken and nothing else changed.
  - Total: 427,451,940 tokens; 101,315 ids seen. counts sha256 `e6bfd68c…b01303`. Stripped-text digests: JA `fbb85d49…b3a6`, EN `93201ce5…2bef`.
- Cut / fill (`results/q3/kept.json`). 282 always kept; 267 PAD dropped; 50,328 unseen normal tokens available for the fill.
  - 32,000:
    - 25,244 tokens added from the walk, plus 6,474 merge ancestors that came with them;
    - 1 candidate skipped for lack of room; no fill;
    - 41 kept ancestors were never seen as tokens;
    - no shortfall;
    - keep list sha256 `f6d3fddad831b69cea5a0582ae4b8045ba2243dbf608f74601b61051927fc7ab`.
  - 47,161 (starts from the 32,000 set, which it contains):
    - 13,691 added from the walk, plus 1,470 ancestors;
    - no skip; no fill;
    - 17 more never-seen ancestors (58 in all outside the always-kept 282);
    - no shortfall;
    - keep list sha256 `f96586c5736303e5065ba9361f5ae08de1934a709c8e6382812ef36dcb412dec`.
  - Kept lists cover 420,769,838 and 425,370,612 of the corpus tokens. `check_kept` found nothing missing in either list.
- Files (`results/q3/gguf.json`). Base: the Q2 tied BF16 (`42b83edd…af5b7a962`). Q4_K_M from stock `llama-quantize` b13151 `f7c9e79`, no imatrix, as for T; the tied embedding becomes Q6_K, as in T.
  - 32,000:
    - reduced BF16 947,778,720 B, `12b9ab9c012216bfe6c8755bef96b1232d7913e9af23d6591571d33458832019`; 31,718 of 151,387 merges kept;
    - Q4_K_M 291,183,776 B, `5e3ccda68149db62eff1858ad77f0bc5a956e6eef4243d31b847750fd6e8c0b6` (26.60 % smaller than T's 396,704,640 B).
  - 47,161:
    - reduced BF16 979,369,568 B, `06a807abd09997176714d62de5a471595027c48272b9aa4148ef421b56772b96`; 46,879 merges kept;
    - Q4_K_M 304,460,160 B, `dfec45160f09d86b57ddc79555d3143b24ab9a8a7943a55d8507460d8ca2cd91` (23.25 % smaller than T).
- 18 % arithmetic on 596,049,920 elements:
  - 32,000: (151,936 − 32,000) × 1,024 = 122,814,464 = **20.604728 %** (≥ 18 %, met);
  - 47,161: (151,936 − 47,161) × 1,024 = 107,289,600 = **18.000103 %** (met).
- Prompt rule (`results/q3/prompt_tokens.json`). All 600 eval v2 prompts, rendered with `apply_chat_template(..., tokenize=False)` and the runner's arguments, tokenized by llama.cpp (`llama-tok`, `parse_special` true, no added BOS or EOS).
  - Original tied BF16: 122,142 tokens. This equals the HF runner's own `render` total.
  - 32,000: 146,522 tokens (+19.96 %). **FAIL.**
  - 47,161: 137,650 tokens (+12.70 %). **FAIL.**
  - Descriptive, per category (32k / 47,161):
    - conversation +4.73 % / +4.42 %;
    - extraction +5.63 % / +2.86 %;
    - tool_calling +25.58 % / +16.42 %;
    - raw user text alone +1.25 % / +0.56 %.
  - Most of the growth is in the tool definitions and the JSON of the tool-calling template.
- Gate 2 byte-level WikiText-2 (`results/q3/ppl_bytes_*.json`, per-window files kept private; `gate2_ppl_bytes_*.json`).
  - Setup:
    - 40 byte windows from the original's llama.cpp tokenization (2,048 / 2,048; the original re-tokenizes them into 40 × 2,047 scored tokens, as in Q0);
    - no BOS (`add_bos` false); every window's pieces join back exactly.
  - b (original) = 0.705226 nats per byte over 345,174 scored bytes.
  - 32,000:
    - c = 0.784700 over 345,187 B (86,564 tokens); pooled c − b = 0.079474, exp = 1.0827;
    - equal-weight mean d 0.079466, sd 0.022230;
    - 95 % interval [0.072577, 0.086355], lower bound > ln 1.05 = 0.048790 → **FAIL**.
  - 47,161:
    - c = 0.740315 over 345,180 B (83,975 tokens); pooled c − b = 0.035088, exp = 1.0357;
    - mean d 0.035237, sd 0.015908;
    - interval [0.030307, 0.040166], upper bound ≤ ln 1.05 → **PASS**.
  - The comparison is each reduced BF16 against the original tied BF16 (same dtype: `success-criteria.md`, "All comparisons are against the original model in the same dtype").
- Build fix on the way. `r01.write_reduced` called `field.contents()` once per kept id, which is quadratic. It now decodes each token array once; the output is the same function of the inputs.
- Known build step, for the record (not done):
  - Own eval of a reduced file needs either a reduced HF tokenizer, or a llama.cpp path through `llama-server` on the reduced GGUF.
  - A reduced HF tokenizer would be `tokenizer.json` with the vocab cut to the kept ids in new-id order, the merges filtered as in `r01.remap`, and the added tokens remapped.
  - The llama.cpp path is the same one QR's own eval already uses.
  - JMMLU and the public tasks already run through `llama-score` on any GGUF.
- Runs. One heavy job at a time, all exit 0. Wall time and peak RSS:
  - corpus: 411 s, 8.83 GB (8 workers);
  - cut / fill: 3 s;
  - each reduced BF16: 9–12 s;
  - each Q4_K_M: 2.4 s;
  - prompt counts: under 1 min;
  - byte PPL: 83 / 53 / 53 s, 1.40 / 1.94 / 1.47 GB.
- Disk and storage.
  - Free space: / 42 GiB and Satechi 26 GiB before; 42 / 25 GiB after.
  - The reduced BF16 files were deleted after scoring (rebuild in seconds from the keep lists).
  - Raw logs, commands, keep lists, counts and the Q4_K_M files stay outside the repo, with a SHA256 list.
- Downloads: the JA dump part 1 and its sha1sums file (dumps.wikimedia.org). Nothing else; the HF caches were already present and the runs were offline.

**Q4. Frontier-slope check** (Fable 5.3) **+ E01-R arm I** (Fable 5.2, only if Q2 ran).
- Quantize the BF16 GGUF to Q4_K_S and Q3_K_M; llama-perplexity on the same text as E01. slope_q = ln(PPL_small / PPL_Q4_K_M) per 1 % of file bytes saved. FFN slopes for comparison (per 1 % of the Q4_K_M file): 0.020 / 0.026 / 0.039 (activation slice keep 0.75, keep 0.5, activation + LS keep 0.5).
- slope_q ≤ 0.010: record, and stop for an owner report (Fable would close R03's equal-bytes test as FAIL; per the owner this is reported, not ended).
- slope_q ≥ 0.020: Astra's test A (Q6, activation slice at keep 0.75 only) is worth running. Fable's E06 idea also covers keep 0.5 (activation slice at keep 0.75 and 0.5, one day); keep 0.5 does not run under the owner's queue unless the owner adds it.
- In between: owner's call.
- Arm I: importance-matrix Q4_K_M calibrated on the LS-1 text mix (no eval items), in the better of the two layouts. The text mix is built and hashed before whichever of Q4 / Q5 runs first, and both use the same file. **I PASS:** own eval ≥ 41/78 and llama-perplexity ≤ 18.62 (+1 %). **I FAIL:** own eval ≤ 36/78 ("calibration does not repair the behaviour loss at 4 bits"; R16 moves up). **In between:** inconclusive; re-run on eval v2. On I PASS, the calibrated file joins the frontier as the reference to beat (Fable). Report tool calls on the 24 call-expected items.

**Q4 pre-registration addendum (2026-12-12; written and committed before any Q4 run; no threshold above is changed).** It does not meet one registered rule: it let the slope part run before the LS-1 text mix existed, which the arm I line above does not allow (see "Deviation" in "Q4 results"). Each input the run needs, with the registered line that fixes it. Where nothing fixes a point, the part that depends on it is skipped and the point goes to the owner.
- Slope part, base file: the original stock-layout BF16 GGUF, `artifacts/e01/qwen3-0.6b-bf16.gguf` (1,509,347,264 B, sha256 `b3314af7…51cf6bac`).
  - Source: the log uses "the BF16 GGUF" for this file (Q2: "`token_embd.weight` and `output.weight` in the BF16 GGUF are byte-identical"; JB: "the original BF16 GGUF (`artifacts/e01/qwen3-0.6b-bf16.gguf` …)").
  - The comparison slopes are "per 1 % of the Q4_K_M file". The owner decision after Q2 keeps E01 as the size/runtime comparator: "no '% of file' number is restated; E01 stays the size/runtime comparator".
  - The slope text names no second layout. Only arm I does ("the better of the two layouts").
- Slope part, quantizer: stock `llama-quantize` b13151 (`f7c9e791`), no imatrix, as E01's Q4_K_M was built (`origami.ffn.llamacpp.make_ggufs`: `llama-quantize BF16 OUT Q4_K_M`). Q4_K_S and Q3_K_M are made the same way, with only the type name changed. The importance matrix belongs to arm I only.
- Slope reference: PPL_Q4_K_M is E01's Q4_K_M (`artifacts/e01/qwen3-0.6b-q4_k_m.gguf`, 484,219,840 B, sha256 `5a66c1be…c4e3f75`), recorded at 18.4397 ± 0.30105 (`results/ffn/e01/e01.json`). Q2 used the same measurement.
  - The file is re-scored in this run with the same command, as a check of the same runtime. If the re-score differs from 18.4397, both slopes are reported and the difference goes to the owner.
- "The same text as E01": `llama-perplexity -m M -f TEXT -c 2048 --chunks 40 -ngl 99`.
  - TEXT is E01's WikiText-2 test file, sha256 `696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83` (`results/ffn/e01/e01.json`, `text_sha256`; Q2: "the same 40 chunks (ctx 2048, `-ngl 99`, same text file …)").
- slope_q, from the registered line "slope_q = ln(PPL_small / PPL_Q4_K_M) per 1 % of file bytes saved … (per 1 % of the Q4_K_M file)":
  - slope_q = ln(PPL_small / PPL_Q4_K_M) / s, where s = 100 × (bytes_Q4_K_M − bytes_small) / bytes_Q4_K_M;
  - one value for Q4_K_S and one for Q3_K_M.
- The text gives one slope_q but names two small files, and does not say how to combine them. So both are reported, each with its band (≤ 0.010, ≥ 0.020, in between).
  - If both fall in the same band, that is the band.
  - If they fall in different bands, the band is an open owner question, not settled here.
  - This applies to this run only. Both files fell in between, whose registered branch is "owner's call", so this run started and ended nothing. The registered branches for slope_q ≤ 0.010 and ≥ 0.020 above are unchanged.
- Arm I: **not fixed; skipped.**
  - "the LS-1 text mix" is Q5 arm C's mix: "≥ 200k tokens: ≈ 50 % WikiText-2 train (never the test windows), 25 % JA general, 25 % JA task-style disjoint from the eval items; 20 % held out". No registered line names:
    - a source for "JA general";
    - a source for "JA task-style". The 45-item `evals/calibration` set is about 9,553 tokens, short of a 25 % share of 200k, and no line names a way to extend it;
    - the token count's tokenizer;
    - the sampling order and seed;
    - the exact split procedure. Fable's LS-1 text (arm C) fixes the unit, "20% of items held out", but not how the items are drawn;
    - whether the importance matrix uses the 80 % or all of it;
    - whether "no eval items" also covers eval_v2. Fable's arm C fixes "disjoint from the 78 eval items".
  - Q3's corpus rules (jawiki, eval-text exclusion) were registered for R01 only.
  - "the better of the two layouts" names no measure.
    - On Q2's measures, T (tied) leads E01 (stock) on bytes (396,704,640 vs 484,219,840), llama-perplexity (18.4295 vs 18.4397), own eval (36 vs 33/78) and tool calls on the 24 call-expected items (7 vs 6).
    - Q2 registered no "better" rule, so the layout is not picked here.
  - Because the mix cannot be built, the clause "built and hashed before whichever of Q4 / Q5 runs first" cannot be met in Q4. The mix stays unbuilt and unhashed until the owner fixes its sources. The slope part ran without it; see "Deviation" in "Q4 results".

**Q4 results (2026-12-12; run per the addendum, 8f4c9f8, with one ordering deviation from the registration, recorded below; verdict: slope part in between on both files, arm I not run).**
- **Deviation (recorded 2026-12-12, after codex verification of 64272b9).** The arm I line registers that the LS-1 text mix "is built and hashed before whichever of Q4 / Q5 runs first". The slope part ran before any mix existed.
  - The cause was the dev bot's brief for this run, which said to skip only the part whose inputs were not fixed. No registered line and no owner decision allowed the slope part to run first.
  - The slope inputs do not use the mix: the stock BF16 GGUF, stock `llama-quantize` without an importance matrix, and E01's text.
  - Whether the slope result stands, or Q4 re-runs after the mix exists, is an owner decision. Open owner question: may Q4's slope part stand without the mix?
  - The clause still binds arm I and Q5.
  - The numbers reproduced exactly under codex verification: bytes, sha256, PPL, both slopes and the band.
- Files and PPL (`llama-perplexity -m M -f TEXT -c 2048 --chunks 40 -ngl 99`, TEXT sha256 `696cca6b…c4dfae83`; small files from `artifacts/e01/qwen3-0.6b-bf16.gguf` with stock `llama-quantize` b13151 `f7c9e791`, no imatrix):

  | file | bytes | sha256 | PPL | % bytes saved vs Q4_K_M | slope_q |
  |---|---:|---|---:|---:|---:|
  | E01 Q4_K_M (reference) | 484,219,840 | `5a66c1be…c4e3f75` | 18.4397 ± 0.30105 | — | — |
  | Q4_K_S | 470,784,960 | `794efe1b…daf2585c` | 19.1206 ± 0.31209 | 2.774541 | **0.013069** |
  | Q3_K_M | 413,978,560 | `6187236e…2ec858a9b` | 24.2614 ± 0.40173 | 14.506072 | **0.018915** |

- The reference re-scored in this run gives 18.4397 ± 0.30105, equal to the recorded E01 value, so no difference goes to the owner.
- slope_q = ln(PPL_small / PPL_Q4_K_M) / % saved: Q4_K_S ln 1.036926 = 0.036260 / 2.774541; Q3_K_M ln 1.315716 = 0.274381 / 14.506072.
- **Band: in between (0.010 < slope_q < 0.020) for both files**, so the addendum's "if both fall in the same band" applies and no combination rule is needed. Per the text, "In between: owner's call." Reported only; Q6 is neither started nor ended here.
- Descriptive: both slopes lie below the smallest FFN slope listed for comparison (0.020, activation slice keep 0.75). The Q3_K_M slope is within 0.0011 of it.
- **Arm I: not run.** No registered line fixes the LS-1 text mix (JA general and JA task-style sources, tokenizer, sampling order and seed, split procedure, the importance matrix's share, whether eval_v2 is excluded) or the measure for "the better of the two layouts"; see the addendum. The mix is not built or hashed. Tool calls on the 24 call-expected items: not measured, as arm I did not run.
- Runs (`/usr/bin/time -l`), one heavy job at a time, all exit 0:
  - quantize Q4_K_S: 6.25 s, 1,198,981,120 B;
  - quantize Q3_K_M: 2.30 s, 1,205,305,344 B;
  - llama-perplexity Q4_K_M / Q4_K_S / Q3_K_M: 43.15 / 43.45 / 45.60 s; 1,556,250,624 / 1,541,685,248 / 1,493,352,448 B.
- Run from 8f4c9f8 with a clean tree. Results are in `results/q4/q4.json`. The two small GGUFs were deleted after hashing; they rebuild in seconds with the commands above. Raw logs, commands and disk readings stay outside the repo with a SHA256 list.

**Q5. LS-1** (Fable 5.1); also decides **H11′**: with ≥ 200k mixed calibration tokens, LS lowers WikiText-2 PPL against the slice (same neurons, keep 0.5, activation selection).
- Fixed: Qwen3-0.6B, layers 12–15, activation selection, keep 0.5; index sets recomputed from the committed Gram (sha `69c014b7…`) so they equal the existing rows'; ridge chosen on the new hold-out by the D21 procedure.
- Arms: A = slice (`activation:none:0.5`, PPL 20.762, own 35/78; reuse). B = LS on 9,553 JA tokens (`activation:ls:0.5`, PPL 21.351, own 49/78; reuse). C = same neurons, LS refit on ≥ 200k tokens: ≈ 50 % WikiText-2 train (never the test windows), 25 % JA general, 25 % JA task-style disjoint from the eval items; 20 % held out. D (optional, descriptive): as C, Gram collected from the model already reduced below each layer.
- Decided on C alone. **PASS:** PPL(C) ≤ 20.762, own(C) ≥ 45/78, and held-out / in-sample error ≤ 1.2 in every layer. **FAIL:** PPL(C) > 20.97 or own(C) < 42/78. **Otherwise inconclusive:** record, spend no more.
- What each outcome means (Fable 5.1; no unconditional rejection of H11′):
  - PASS: LS is a free improvement over slicing on both axes; it becomes the default map in R11 and R07. H11′ is supported.
  - FAIL on PPL with held-out / in-sample error ≤ 1.2: the layer-local objective is the problem. LS stays only as R07's personalisation tool, and later layer-wise reconstruction ideas (R02's whitened SVD, R28's codec) are judged on end-task loss, not layer error.
  - FAIL on the own eval: the +14 items came from fitting the style of the 45 calibration items; that is R07's hypothesis, tested there with controls.
  - Any other outcome (including a PPL FAIL with the error ratio > 1.2, for which Fable states no reading): recorded as is, no H11′ verdict beyond it.
- *Closed 2026-12-14:* Q5 ran INCONCLUSIVE (bd1e310); the owner closed Q5 and H11′ with no further spend. See [LS standalone line closed](#ls-standalone-line-closed-owner-decision-2026-12-14).

**Q6. Astra's test A** (after R01, only if still relevant after Q4; ≤ 4 h; only if the stock exporter / runtime loads the shapes).
- Keep 0.75 activation slice, same four layers, quantized; the saved bytes go to predeclared higher-precision tensor blocks chosen by byte count alone. Real file bytes, no padding, within 0.5 % of E01 and not larger. Reference: plain E01.
- Scored on the next 40 held-out, non-overlapping WikiText windows, same tokenizer, engine and settings. Primary: mean token NLL.
- **PASS (to further study):** mean NLL lower by > 2 paired window-level SEs, PPL ≤ 1.05× matched E00, and every own category clears its Wilson-floor rule computed from E00 on the same disjoint, fixed Japanese set.
- **FAIL:** a measured requirement is missed. **Untested:** the byte match, export path or time cap prevents a valid comparison; no further engineering time.
- A pass still needs full Gate 2 confirmation. Phase 1 stays closed. Stage B public set for that confirmation: the full task, with BF16 re-scored the same way on the same runtime (owner decision 2026-12-11, "Stage B public set").

**Owner decisions after Q4 (2026-12-12; relayed by the personal assistant).** Quoted:
1. "Q4 slope result stands as recorded (deviation noted; no re-run)"
2. "Run Q6 (Astra test A, keep 0.75 + Q4, ≤ 4 h). Pre-register per docs/success-criteria.md, codex-verify after."
3. The LS-1 text mix is NOT to be built; arm I and Q5 stay blocked.
- Effect: open owner question 6 of "Q4 results" (may Q4's slope part stand without the mix?) is answered yes; the slope result and its Deviation note stand unchanged. Questions 1–5 of "Q4 results" stay open. Q4 arm I and Q5 are not run and no mix is built. Q6 needs its own pre-registration before any build or run. No threshold, queue order or other pre-registered item changes.
**Q6 pre-registration (2026-12-12; written and committed before any Q6 build or run).** Owner answer, verbatim: "Q6: accept all four of your proposals as written: (1) whole blk.N.ffn_down Q4_K→Q6_K in ascending layer order, stop at the last that keeps the file ≤ 484,219,840 B; (2) own-eval rule (c): frozen 30/60/35 % floors + 5 pp paired margin on eval_v2; (3) \"next 40 windows\" = chunks 41–80 of the same E01 test text, cut at a token boundary; (4) base = E01 stock Q4_K_M, matched E00 = BF16 GGUF on the same 40 windows. Pre-register, then run, then codex verify."
- **Code:** `scripts/q6_windows.py` (the window cut) and `scripts/q6_run.py` (stages `build`, `ppl q6|e01|bf16`, `own`, `stats`), committed here unchanged from what runs. Results go to `results/q6/`; the verdict is `results/q6/q6.json` (or `results/q6/untested.json`). Own-eval per-item records stay local (ignored).
- **Slice:** Qwen3-0.6B at the pinned revision `c1899de2…`; layers 12–15; activation selection, recovery none, keep 0.75 → k = round(0.75 · 3,072) = 2,304 neurons per layer; scores from the committed Gram file (sha256 `69c014b7…5a526d4b1d`, checked against its manifest), ridge 0.01 (unused by recovery none). The kept index sets must reproduce the registered keep-0.75 row's digests (`results/ffn/rows/ffn-activation-none-0.75.score.json`): 12 `c6551cb714efb600`, 13 `1bca41a86a146020`, 14 `e0853b8eda8f4257`, 15 `ba2da9448b594878`; any mismatch stops the run. Sliced tensors: `gate_proj[S]`, `up_proj[S]`, `down_proj[:, S]` in the original bf16 values (no refit); every other tensor and file is copied byte-identical. `config.json` is not edited (`intermediate_size` stays 3,072): the stock path gets no change.
- **Export and quantize path (stock, llama.cpp b13151 `f7c9e791`):** the E01 commands unchanged: `convert_hf_to_gguf.py <sliced dir> --outtype bf16` (with `sentencepiece==0.2.1`, `HF_HUB_OFFLINE=1`), then `llama-quantize <bf16> <out> Q4_K_M`, no importance matrix. No converter, loader or runtime change. If the converter, `llama-quantize` or the runtime (`llama-score` load) rejects the uneven FFN widths, the outcome is **Untested** and the run stops: no further engineering time.
- **Block-upgrade rule (owner answer 1):** read the tensor types of the plain keep-0.75 Q4_K_M build; the candidates are the `blk.N.ffn_down.weight` tensors that are Q4_K there, in ascending N. Re-quantize from the same BF16 with `--tensor-type '^blk\.N\.ffn_down\.weight$=q6_k'` for the first j candidates, j = 1, 2, …; keep the largest j whose file is ≤ 484,219,840 bytes (sizes grow with j, so the search stops at the first j over the limit). No other tensor changes type.
- **Byte rule:** the final file's real size on disk, no padding, must be ≥ 481,798,741 bytes (⌈0.995 × 484,219,840⌉) and ≤ 484,219,840 bytes (E01 Q4_K_M, sha256 `5a66c1be…c4c1e3f75`). Otherwise **Untested** and stop.
- **Windows (owner answer 3):** the E01 test text (`wikitext.load_text()`, sha256 `696cca6b…c4dfae83`) is tokenized as QR's `ppl` job tokenizes it (`llama-tok` on the pinned libllama, E01 BF16 vocabulary, `add_special` false, `parse_special` false; Qwen adds no BOS). Chunks 41–80 are tokens [81,920, 163,840) of 299,078. The cut text is exactly the bytes those tokens cover (bytes [345,383, 702,345), 356,962 bytes), after checking that the tokens' bytes concatenate to the whole text and that re-tokenizing the cut alone gives exactly those 81,920 tokens. Cut text sha256 **`e4459bce2bc682846579277560d3fcadd557d5d37a21bafbced77321944570f2`**, computed with the vocabulary only, before any model runs (`results/q6/windows.json`). Each arm tokenizes the cut text the same way and must get 81,920 tokens with the same ids (checked by hash across arms); windows of 2,048 tokens, stride 2,048, no BOS, so 40 windows × 2,047 scored tokens.
- **Engine and settings:** `llama-score` (QR's `ppl` job engine), context 2,049, the E01 tier settings (`experiments/e01_tiers.toml` threads; all layers offloaded, as in QR's `ppl` job), one model at a time. Arms: **Q6** = the final upgraded file; **E01** = `artifacts/e01/qwen3-0.6b-q4_k_m.gguf` (the stock Q4_K_M, owner answer 4); **E00** = `artifacts/e01/qwen3-0.6b-bf16.gguf` (sha256 `b3314af7…51cf6bac`), all on the same 40 windows.
- **Primary:** per-window mean token NLL; d_w = NLL_Q6,w − NLL_E01,w over the 40 windows; SE = sd(d) / √40 (sd with n − 1). **Met** when mean(d) < −2 · SE.
- **PPL:** PPL(Q6) ≤ 1.05 × PPL(E00) on the same windows, judged as in success-criteria.md "Prospective procedure": paired 95 % interval of mean(NLL_Q6,w − NLL_E00,w) (`paired.window_interval`); PASS when the upper bound ≤ ln 1.05, FAIL when the lower bound > ln 1.05, else INCONCLUSIVE. **Met** only on PASS.
- **Own eval (owner answer 2):** eval v2, 200 items per category, plain arm, Q6 file through `llama-server` with the E01 tier settings, against the original's records that set the frozen floors (conversation: `e19_bf16_none_records.jsonl`, pass; extraction and tool calls: QR step 0 `bf16_own_records.jsonl`, exact). Per category as in "Own-eval procedure" and "Frozen own-eval floors": floors 30 / 60 / 35 %, 5 pp margin on the Newcombe paired 95 % interval (exact comparisons), exact McNemar p reported. Items past 200 stay blocked by the open owner question, so a category INCONCLUSIVE at 200 is not enlarged. **Met** only when all three categories PASS.
- **Outcomes:** **PASS** (to further study; a pass still needs full Gate 2 confirmation, Phase 1 stays closed) = primary met **and** PPL met **and** own eval met. **FAIL** = all measures ran and at least one is not met. A PPL or own category that is INCONCLUSIVE counts as not met (the registered outcomes are PASS / FAIL / Untested only); it is reported as INCONCLUSIVE beside the FAIL. **Untested** = export, quantize or load failure of the uneven widths, a failed byte rule, or the time cap reached before every measure finished.
- **Time cap: ≤ 4 h** wall clock, from the start of the first Q6 build command to the end of the stats command. It counts every build, convert, quantize (including upgrade trials), scoring (three PPL arms, own eval) and stats command, failed ones included. It excludes writing this block, docs and the report, `make test` and the codex verification.
- **Run order:** build (slice → convert → base quantize → upgrade trials → final → byte rule) → `ppl q6` (the load check) → `ppl e01` → `ppl bf16` → `own` → `stats`. Any Untested condition stops the run at that point. One timing- or memory-sensitive job at a time.
- **Deviation (2026-12-12, after the first build and before any scoring).** The first build (`results/q6/build_attempt1.json`) did not follow the block-upgrade rule: stock `llama-quantize` skips Q4_K_M's own type choice for a tensor named in `--tensor-type`, and that choice is also what advances its ffn_down layer counter (`llama-quant.cpp`, b13151), so naming some ffn_down tensors shifted the Q4_K_M mix for the later layers. The file had the 14 candidates at Q6_K but 8 layers (5, 8, 14, 17, 23, 24, 26, 27) moved from Q6_K to Q4_K, against "No other tensor changes type". Fix, same stock tool and rule: every trial and the final file name all 28 `ffn_down` tensors with `--tensor-type`, the upgraded ones as `q6_k` and the rest as their type in the plain keep-0.75 build; the runner checks every tensor type of each trial and the final file against the plain build (only the upgraded `ffn_down` may differ, as Q6_K) and stops on any difference. The rule, the byte limits and every other item are unchanged. The first build's time counts toward the 4 h cap. Nothing was scored with the first file.

**Q6 results (2026-12-12; run as registered in "Q6 pre-registration", acd9dde, with the build fix recorded under "Deviation", a577072; verdict: Untested).**
- **Slice:** reproduced the registered keep-0.75 index digests for layers 12–15 (`c6551cb714efb600`, `1bca41a86a146020`, `e0853b8eda8f4257`, `ba2da9448b594878`); 2,304 neurons per layer.
- **Export:** stock `convert_hf_to_gguf.py` wrote the uneven widths (exit 0): BF16 1,490,472,864 B, sha256 `c669d42e…732607fd8`, the layer-12–15 FFN tensors 1,024 × 2,304.
- **Quantize:** stock `llama-quantize` accepted them (exit 0). The plain keep-0.75 Q4_K_M is 478,708,640 B (sha256 `ff3f57a7…ecb8a18c2`), with 14 `ffn_down` candidates at Q4_K (layers 3, 4, 6, 7, 9, 10, 12, 13, 15, 16, 18, 19, 21, 22). Trials, in bytes, upgrading the first j candidates: 479,519,648 / 480,330,656 / 481,141,664 / 481,952,672 / 482,763,680 / 483,574,688 / 484,182,944 / 484,791,200 (j = 8 is over the limit). Kept j = 7, upgrading layers 3, 4, 6, 7, 9, 10 and 12. Final file 484,182,944 B (sha256 `2ff1f252…a4c8f`). Every tensor type matches the plain build except those seven `ffn_down`, which are Q6_K.
- **Byte rule:** met. 481,798,741 ≤ 484,182,944 ≤ 484,219,840, which is 36,896 B (0.0076 %) under E01.
- **Load (the first scoring step):** failed. llama.cpp b13151: `check_tensor_dims: tensor 'blk.12.ffn_gate.weight' has wrong shape; expected 1024, 3072, got 1024, 2304`. The qwen3 graph creates every layer's FFN tensors with layer 0's `n_ff`. This is a registered Untested condition ("the stock converter / runtime does not load uneven FFN widths"), so the run stopped there, with no further engineering time.
- **Not measured:** the primary NLL against E01, PPL against BF16 and the own eval. The E01 and BF16 arms were not run. No public set was scored.
- **Time:** 4 min 9 s wall clock (12:13:46–12:17:55, including the discarded first build; 3 min 7 s of it inside commands). The 4 h cap was not reached.
- **Records:** `build.json` and `build_attempt1.json` were edited after the run only to strip the local project path from the captured converter output (no number changed). The output-only change to the runner's `timed()` that does this came with the amended a577072 and was not in the code that ran.
- **Verdict: Untested.** No claim either way on reduction + quant against plain quant at equal bytes. The R03 equal-bytes question stays open on this runtime.
- *Closed 2026-12-14:* the owner closed Q6 as INCONCLUSIVE with no rerun and no loader change; the Untested verdict stands. See [LS standalone line closed](#ls-standalone-line-closed-owner-decision-2026-12-14).
- **Failed hypothesis (precondition):** "stock llama.cpp b13151 runs a qwen3 GGUF with uneven per-layer FFN widths" is **rejected**. Its converter and quantizer accept such a file, but its loader does not. Any further FFN-slice test on this runtime needs a loader change, which is outside Q6 and needs its own owner decision.

**LS-1 text mix recipe (2026-12-12; written and committed before any download, build or use of the mix; it builds the mix only, and runs neither Q4 arm I nor Q5).** Owner decision, verbatim: "LS-1: owner picks JA general = G1 Japanese Wikinews (CC BY 4.0); JA task-style = T1 oasst2-33k-ja + T2 MASSIVE ja-JP train, 50/50. eval_v2 excluded too, with your disjointness method and proposed defaults (Qwen3-0.6B tokenizer, fixed seed, 20 % hold-out first, imatrix on 80 %, mix kept local). Owner approves a one-time free download from Hugging Face / Wikimedia, stored on Satechi only; nothing published." This replaces item 3 of "Owner decisions after Q4" (do not build the mix). It changes no threshold, arm, queue order or other pre-registered item. Q4 arm I and Q5 each still need their own run.
- **Sources and pinned revisions.** Each file's sha256 is recorded in the results block before its text is used. If a source's license at its pinned revision differs from the one below, the build stops and the owner decides.
  - WikiText-2 train: `Salesforce/wikitext`, config `wikitext-2-raw-v1`, commit `b08601e04326c79dfdd32d625aee71d232d685c3`, file `wikitext-2-raw-v1/train-00000-of-00001.parquet`. It is already in the local HF cache from E01, so nothing is downloaded. Only the train split is read; the test split, and with it every test window, never is.
  - JA general: Japanese Wikinews, dump `jawikinews-20261201-pages-articles.xml.bz2` from dumps.wikimedia.org. That is the newest finished dump: 10,082,450 B, md5 `0644d46eaa6734f73d2bc9a6574f2565`, sha1 `22e0f2bb5bd49ad52853fb498cfaafa9491bef3f`. The site's rights info says CC BY 4.0.
  - JA task-style 1: `llm-jp/oasst2-33k-ja`, commit `df6f564ceaa48d3435a200f9f926aa9ab71768a9`, file `oasst2-33k-ja.jsonl` (73,789,956 B, LFS sha256 `71f82d3d6bb167a03b0a09794097ba020bfcffda531a404508d26ee80a62497d`), Apache-2.0.
  - JA task-style 2: MASSIVE ja-JP train, `AmazonScience/massive`, CC BY 4.0. The repo's loader script (main `ff6bd8e4b27c3543e4f8fe2108f32bb95a6f8740`) fetches its data from an S3 bucket outside Hugging Face. So the file used is Hugging Face's own parquet conversion of that repo: branch `refs/convert/parquet`, commit `ed58ac423a2f4121720918bf5301577edce4ffd3`, file `ja-JP/train/0000.parquet` (821,838 B). Only the train split is read.
  - Every download is made once, with `curl` from the URL pinned to that revision. Each lands in an ignored cache on the project volume and is checked against the size and hash above.
- **Tokenizer.** Qwen3-0.6B, the same as the runs: `llama-tok` from the pinned llama.cpp build on the vocabulary of the E01 BF16 GGUF (sha256 `b3314af73afc08afe683ff7772c536df84aa2970ab4ed0202976652151cf6bac`; corrected 2026-12-12, it read `b3314af7…c1e3f75` by mistake, see "LS-1 text mix recipe, corrected (v2)"), with `add_special` false and `parse_special` false, as in Q6.
- **Unit.** A source is turned into units in its canonical order:
  - WikiText-2 train: one article. The parquet rows are joined in order, and an article runs from one level-1 heading line (` = Title = `, a single `=` on each side) up to the next.
  - Wikinews: one page in namespace 0 that is not a redirect. Its text is the stored wikitext with the markup removed by the build script's fixed rules, which are:
    - comments, `<ref>` and other tags, templates `{{…}}` and tables `{|…|}` removed;
    - `[[link|text]]` kept as its text, `[[File:…]]` and `[[Category:…]]` and interwiki links removed, external links kept as their label;
    - bold and italic quote runs and heading `=` marks removed;
    - blank lines collapsed.

    Pages left empty are not units.
  - oasst2-33k-ja: one row (one conversation). Its text is every turn's text in order, joined with a newline, with no role labels.
  - MASSIVE: one train row. Its text is the `utt` field.
- **Disjointness filter.** It runs on every unit of every source, before sampling. Drops are counted per source and per eval set. The eval sets are `eval/` (78 items), `eval_v2/` (600 items, private) and `calibration/` (45 items).
  - **Normalization.** `norm` is the same as in `tests/test_eval_v2.py`: NFKC, then casefold, then strip every run of whitespace, punctuation and `_`.
  - **Item texts.** Every string value of every item, at any depth, is read except `id`. Two kinds are checked differently:
    - The item's own texts get all three checks below: `user` (conversation, tool_calling), `text` (extraction), and calibration's `reference` when it is a string, and its `reference_text`.
    - Every other string gets the shared-span check only. These are keywords in `must_include_any`, `expected` or `reference` values, schema descriptions and tool names, and strings in `tools` or arguments. They are answer keys and labels of 1–10 characters, such as `寝`. Containment of those would drop nearly every Japanese unit. A string shorter than 20 normalized characters cannot share a 20-character span, so it never drops anything.
  - **A unit is dropped if any check trips:**
    1. **Exact containment:** the normalized text of an item contains, or is contained in, the normalized unit.
    2. **Near duplicate:** char-bigram Jaccard ≥ 0.5 (`NEAR_DUP_JACCARD`) between an item text and either the whole normalized unit or any of its non-empty normalized lines.
    3. **Shared span:** the normalized unit and any normalized eval string share a 20-character substring.
  - **Counting.** A dropped unit is counted under each eval set it matched, and once in the source's total.
  - **What is committed.** Only counts, the script and hashes. No eval_v2 text and no per-item match is committed.
- **Shares and quotas, in tokens counted per unit.** The fit part (80 %) is at least 200,000 tokens, so the whole mix is at least 250,000 tokens:

  | source | share | fit quota | hold-out quota |
  |---|---|---|---|
  | WikiText-2 train | 50 % | 100,000 | 25,000 |
  | Japanese Wikinews | 25 % | 50,000 | 12,500 |
  | oasst2-33k-ja | 12.5 % | 25,000 | 6,250 |
  | MASSIVE ja-JP train | 12.5 % | 25,000 | 6,250 |

- **Seed and sampling order.** The seed is 20261212. For each source, in the order above:
  1. Take the list of all its units in canonical order and shuffle the indices with a fresh `random.Random(20261212)`. The shuffle is done before filtering, so it does not depend on the filter.
  2. Walk the shuffled list and skip dropped units.
  3. **The hold-out is drawn first.** Units go to the hold-out until its tokens reach the hold-out quota.
  4. Then units go to the fit part until it reaches the fit quota.

  Units are whole and never split: a quota is met by the unit that crosses it. Each part's file is its units joined by a blank line, sources in the order above, units in draw order. Totals are counted again on each whole file with the same tokenizer. If a source runs out before both its quotas are met, the build stops and the owner decides; no other source is substituted.
- **Use.**
  - Q4 arm I's importance matrix uses the fit part only.
  - Q5 arm C's LS refit uses the fit part. Its held-out / in-sample error and ridge choice use the hold-out.
  - The hold-out is seen by neither arm I's imatrix nor the refit.
- **Storage.** The mix, the downloads and per-unit manifests stay local in ignored paths (`.cache/`), like eval_v2, and are never committed or published. The repo keeps the build script, the filter test, and a results record of:
  - revisions and file hashes;
  - per-source token and unit counts;
  - drop counts;
  - the fit and hold-out sha256s and total tokens.

**LS-1 text mix results (2026-12-12; built as registered in "LS-1 text mix recipe", 9cadb07, committed 12:26:45, before the first download at 12:26:53; no deviation).** The record is `results/ls1/ls1_mix.json`. The mix itself, the downloads and the manifest stay in `.cache/ls1/`, which is ignored.
- **Inputs.** Each pinned hash and size matched:
  - Wikinews dump md5 and sha1 matched the dump status. Its sha256 is `5840b06a…5e04`.
  - oasst2's sha256 equals its LFS hash.
  - MASSIVE parquet sha256 `90fb4b86…1c6e`.
  - WikiText-2 train parquet (already cached) sha256 `e83889ba…c9f7`.
- **Licenses at the pinned revisions** match the proposal:
  - oasst2-33k-ja: Apache-2.0 (card).
  - MASSIVE: CC BY 4.0 (the repo's LICENSE and its tag).
  - Japanese Wikinews: CC BY 4.0 (site rights info).
  - WikiText-2 was not in the proposal. It has been in use since E01; its card says CC BY-SA.

  The mix is local only.
- **Downloads.** Each made once, with exit 0, 84.7 MB in all:
  - oasst2 jsonl 73,789,956 B (plus the 782 B card);
  - MASSIVE parquet 821,838 B (plus the 18,704 B LICENSE);
  - Wikinews dump 10,082,450 B.
- **Counts** (tokens: Qwen3-0.6B, `llama-tok` on the E01 BF16 vocabulary, counted per unit):

  | source | units | dropped | eval | eval_v2 | calibration | hold-out units / tokens | fit units / tokens |
  |---|---|---|---|---|---|---|---|
  | WikiText-2 train | 629 | 0 | 0 | 0 | 0 | 9 / 25,318 | 21 / 101,183 |
  | Japanese Wikinews | 4,107 | 0 | 0 | 0 | 0 | 33 / 12,982 | 118 / 50,492 |
  | oasst2-33k-ja | 32,702 | 388 | 369 | 8 | 12 | 14 / 6,335 | 52 / 25,353 |
  | MASSIVE ja-JP train | 11,514 | 188 | 75 | 140 | 35 | 620 / 6,251 | 2,529 / 25,002 |

  - A dropped unit is counted under every eval set it matched.
  - Most of oasst2's `eval` drops are conversations with a line that is only a greeting. That line is a near duplicate (line-level Jaccard ≥ 0.5) of a greeting item in `eval/`, so the rule as registered drops them.
  - Every quota was met.
- **Parts.** Tokens are counted again on each whole file:
  - Fit: 2,720 units, 204,576 tokens (≥ 200,000), 856,813 B, sha256 `d32f25d5a3378f11471278db5c194c673142de73e5979b1844632d705f47fd94`.
  - Hold-out: 676 units, 51,512 tokens, 214,317 B, sha256 `f67160d24f0ad21eaf56d48e48a3a59762723d893d4cd2bba88031d21bf0aed3`.
  - Total: 256,088 tokens.
  - The hold-out is 20.1 % of the total tokens.
  - Manifest sha256 `5183bb81…ea92`.
  - A second build from the same inputs gave byte-identical fit, hold-out and manifest files.
- **Not run.** Q4 arm I and Q5 are not run. Each uses the fit part above, and Q5 also uses the hold-out, as registered.

**QR noise check pre-registration (2026-12-12; written and committed before any part of the run; it changes no threshold, margin, floor, n, verdict, queue order or other pre-registered item).** Owner decision, verbatim: "Owner decision on QR: option B, a BF16 conversation re-run to measure same-model scoring noise. Queue it behind the running LS-1 build (one timing-sensitive job at a time). Pre-register how the noise result feeds back into the Q6_K / Q8_0 conversation verdicts before running; codex verifies after." The LS-1 build (`results/ls1/ls1_mix.json`) has finished; nothing else timing-sensitive is running, so this is the only such job.
- **Reference run** (the one the QR candidates' conversation endpoint was compared against, as `scripts/qr_stats.py` reads it): Q0's E19 plain arm on the original, `results/e01_tiers/qwen3-0.6b/e19_bf16_none.json` (sha256 `34c826ad11898b96a7d1a2d1b7cbe07f005058dbc259b75273f9e23f02caceb9`; arm `{}`; conversation only; 200 items; 78 pass; 0 errors). Its per-item records `e19_bf16_none_records.jsonl` stay local and ignored (sha256 `8656f7cbf2db3cfcdab96107a0d92553659e913b0690bb58967840004a8a39d4`; ids equal to the 200 eval v2 conversation items, in file order). That JSON stores no runtime fields; they come from the same run's record `results/e01_tiers/tiers.json` (commit 987d86a): llama.cpp b13151 (`f7c9e791ea1695e3c3ae5912e387d707d37284d3`), `experiments/e01_tiers.toml` sha256 `5bd04877a1933f91f32598520f231984b7de0048873b4b574d67b82f4c1cec6c`. The config file, `src/origami/tiers/` (serve, run) and `src/origami/evals/` (prompts, scoring) are unchanged since that run (last changes 7d9a99a and 58abb49, both before 987d86a).
- **The run (one re-run).** The same model file, the original BF16 GGUF (`artifacts/e01/qwen3-0.6b-bf16.gguf`, sha256 `b3314af73afc08afe683ff7772c536df84aa2970ab4ed0202976652151cf6bac`, checked before the run), through the same code path as the reference: `origami.tiers.run.own_eval(model, settings, ("conversation",), {}, records, log)`. That is the same `llama-server` binary (b13151 build), the same server flags (`-c 4096 -ngl 99 -t 4 -np 1 --jinja --reasoning-format deepseek`, a fresh server for this one category as in E19), the same prompts (eval v2 conversation, all 200 items, `eval_limit` 0), the same sampling (greedy: `top_k` 1, seed 0, `cache_prompt` false, the conversation token budget) and the same scoring (`pass`). The settings come from the unchanged config. Command, from the repo root, with the Makefile's cache variables:
  `/usr/bin/time -l uv run python -c "from origami.cli import _check_disk; _check_disk(); import json, time; from pathlib import Path; from origami.tiers import plan, run; s = plan.load_config()['settings']; t = time.perf_counter(); d = run.own_eval(Path('artifacts/e01/qwen3-0.6b-bf16.gguf'), s, ('conversation',), {}, Path('results/qr/qwen3-0.6b/noise/e19_bf16_none_rerun_records.jsonl'), Path(RAW + '/server_rerun.log')); d['wall_s'] = time.perf_counter() - t; Path(RAW + '/rerun_summary.json').write_text(json.dumps(d, indent=2) + '\n')"`, with `RAW` the raw-log folder outside the repo. The records file matches the ignore rule `results/**/e19_*_records.jsonl` and is never committed.
- **No retry.** One re-run only. If it exits non-zero or any request errors, the result is reported as it is, and a second run is an owner question. If any input above differs at run time (model hash, binary tag, config hash, item ids), nothing runs and the difference goes to the owner.
- **Noise measures** (reference = "original", re-run = "candidate", the same orientation as the QR endpoint; exact counts; `origami.paired`, as in `scripts/qr_stats.py`):
  - per-item agreement on `pass`: both / reference only / re-run only / neither;
  - the pass-rate difference d = rate(reference) − rate(re-run);
  - the paired 95 % interval of d, Newcombe's score interval for paired proportions (`paired.newcombe_paired`), the same as the QR conversation endpoint;
  - exact McNemar p (`paired.mcnemar_exact`);
  - descriptive only: the number of items whose output text is byte-identical to the reference's (this separates generation changes from scoring changes; no per-item record is committed).
  - Aggregates only go to `results/qr/noise_bf16_conversation.json`.
- **Feedback rule. No threshold, margin or floor may change, and no verdict changes automatically.** The QR verdicts for the tied Q6_K and the tied Q8_0 (INCONCLUSIVE at stage B, conversation the only INCONCLUSIVE endpoint) and "no PASS confirmed among the searched candidates" stay as recorded. The feedback is descriptive: the results report where the Q6_K interval ([−8.82, 6.84] pp; 31 + 33 = 64 discordant items) and the Q8_0 interval ([−1.52, 12.44] pp; 31 + 20 = 51 discordant) sit against the BF16 vs BF16 interval and its discordant count. Readings, fixed now:
  - **(a) Zero flips** (reference only = re-run only = 0): same-model generation and scoring are deterministic on this runtime, so run-to-run noise does not explain the INCONCLUSIVE. Every candidate flip is an effect of the quantized file, and the intervals' width comes from those flips at n = 200.
  - **(b) Flips, and the BF16 vs BF16 interval is as wide as or wider than a candidate's** (its lower bound ≤ the candidate's lower bound and its upper bound ≥ the candidate's upper bound): that candidate's conversation difference is within same-model noise at n = 200; this endpoint cannot tell it from the original at this n.
  - **(c) Flips, but the BF16 vs BF16 interval is narrower than a candidate's** (neither (a) nor (b)): noise explains part of the candidate's flips, not all. The report gives both discordant counts side by side and says which bound of the candidate's interval lies outside the noise interval.
  - The reading is given per candidate, so Q6_K and Q8_0 may get different readings. A noise interval above 5 pp in width is also stated, since then even the original could not PASS against itself under the 5 pp margin at n = 200.
- **Owner questions, not applied.** Any change to a QR verdict, the 5 pp margin or n goes to the owner as a question with options. If a verdict-changing rule seems needed, the results list it as an owner question. R01 stays open with the owner and is not touched.
- **Scope.** This stays within the stage-B own-eval procedure (same items, same reference, same statistic). It adds no candidate, no item past 200 and no public task, and it is one timing-sensitive job: nothing else runs alongside it.

**QR noise check results (2026-12-12; run as registered in "QR noise check pre-registration", d111905, committed 12:55:31, before the first raw file at 12:55:36; no deviation).** The record is `results/qr/noise_bf16_conversation.json` (aggregates only, from `scripts/qr_noise_stats.py`). The re-run's per-item records stay local and ignored.
- Inputs were checked before the run, and all matched: the BF16 GGUF sha256 `b3314af7…51cf6bac`, the config sha256 `5bd04877…`, `llama-server` at commit `f7c9e79` (b13151), and the 200 conversation item ids equal to the reference's. The run took one job, exit 0, 0 request errors, 946.75 s wall time and 4.30 GB peak RSS.
- BF16 vs BF16 (reference = the E19 plain arm, re-run = this run):

  | n | reference k | re-run k | both | reference only | re-run only | neither | d (pp) | paired 95 % (pp) | McNemar p | outputs byte-identical |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 200 | 78 | 78 | 78 | 0 | 0 | 122 | 0.0 | [−1.06, 1.06] | 1.0 | 200 / 200 |

- **Reading (a), registered: zero flips.** Same-model generation and scoring are deterministic on this runtime: every one of the 200 outputs is byte-identical to the reference's. Run-to-run noise therefore does not explain the INCONCLUSIVE. Every candidate flip is an effect of the quantized file, and the width of the candidates' intervals comes from those flips at n = 200. The [−1.06, 1.06] pp interval is Newcombe's interval for 0 discordant pairs in 200, not measured noise.
  - Tied Q6_K: 64 discordant items (31 + 33) against 0. Its interval [−8.82, 6.84] pp lies outside the BF16 vs BF16 interval at both ends. Reading (a).
  - Tied Q8_0: 51 discordant items (31 + 20) against 0. Its interval [−1.52, 12.44] pp lies outside the BF16 vs BF16 interval at both ends. Reading (a).
- **No verdict changes.** The tied Q6_K and the tied Q8_0 stay INCONCLUSIVE at stage B, and "no PASS confirmed among the searched candidates" stands. The 5 pp margin, n = 200 and the floors are unchanged. No verdict-changing rule follows from reading (a). The open questions stay with the owner, among them the item source past 200, which the own-eval procedure needs to enlarge an INCONCLUSIVE category.

**Owner picks on LS-1 and R01 (2026-12-12; recorded before any rebuild).** Owner decision, verbatim: "Owner picks: 1a A, 1b A, 1c A, 2 A." The picks answer the codex verification of the LS-1 build (FAIL at f5c0b55). They mean:
- **1a A:** keep the built filter scope. An item's own texts get containment, Jaccard and the 20-character span check; every other string gets the span check only, as registered in "LS-1 text mix recipe", "Disjointness filter". This is recorded as an **owner-approved deviation** from the proposal's scope, which applied all three checks to every text field.
- **1b A:** hold out exactly 20 % of items per source: every 5th item in seed order (rule below).
- **1c A:** remove identical strings before the split (rule below).
- **2 A:** close R01 as **FAIL**. The backlog row becomes ended (FAIL; "Q3 results", 48aaf11). Nothing is re-run.

These picks change no threshold, QR verdict or other queue item. The queue stays: arm I, Q5, Q8, then Q7. Arm I and Q5 are not run by the rebuild.

**R01 close (owner pick 2 A).** R01's kill test (Q3) FAILed by its registered rule ("Q3 results", 48aaf11): both arms fail the ≤ 5 % prompt-token rule. R01 is now ended as FAIL. Nothing is re-run, and no rule or threshold is changed.

**LS-1 text mix recipe, corrected (v2; owner picks 1a A, 1b A, 1c A).** It replaces only the steps named below of "LS-1 text mix recipe". Everything else in that block still holds: sources and pinned revisions, tokenizer, units, the disjointness filter (scope per 1a), the seed 20261212, the per-source fit quotas, whole units, the file layout, use and storage.
- **Erratum (tokenizer hash).** The recipe's tokenizer line gives the E01 BF16 GGUF as `b3314af7…c1e3f75`. That ending belongs to the E01 Q4_K_M file. The file the build checks, and always checked, is the BF16 GGUF, sha256 `b3314af73afc08afe683ff7772c536df84aa2970ab4ed0202976652151cf6bac`. The line is corrected in place.
- **WikiText-2 train pin.** The builder now checks the train parquet against sha256 `e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7` and 6,357,543 B. Any other file is rejected, including the validation parquet of the same revision. A test covers this.
- **Order per source** (the sources in the registered order):
  1. Shuffle all unit indices in canonical order with a fresh `random.Random(20261212)`. This step is unchanged.
  2. Walk the shuffled list and skip the units the registered eval filter dropped.
  3. **Deduplicate (1c A).** Drop a unit whose normalized text (the registered `norm`: NFKC, casefold, strip runs of whitespace, punctuation and `_`) equals that of a unit earlier in this seed order. The first occurrence is kept. Deduplication runs over every filter-kept unit of the source, not only the drawn ones. The per-source drop counts are recorded.
  4. **Split (1b A).** Draw the remaining units in that order and number them 1, 2, 3, …. Units at positions 5, 10, 15, … go to the hold-out; all others go to the fit part.
  5. **Stop** the source when its fit tokens reach its registered share of 200,000. The shares are WikiText-2 50 % (100,000), Wikinews 25 % (50,000), oasst2 12.5 % (25,000) and MASSIVE 12.5 % (25,000). The fit unit that crosses the quota is kept, and nothing is drawn after it.
  6. If a source runs out first, the build stops and the owner decides.
- **What this replaces.** The registered hold-out token quotas (25,000 / 12,500 / 6,250 / 6,250) and the "hold-out first" walk are replaced. The hold-out's size now follows from the split: ⌊N / 5⌋ of the N units drawn from a source. That is exactly 20 % whenever N is a multiple of 5, and otherwise just under 20 %. The record states N, the counts and the share per source.
- **Record (v2).** It is a new file, `results/ls1/ls1_mix_v2.json`. The first build's record stays as it is. It holds:
  - fit, hold-out and manifest sha256 and tokens;
  - units and tokens per source and part, and each source's fit and hold-out unit share;
  - the dedup counts;
  - a check that no exact string, raw or normalized, sits in both the fit and hold-out parts.
- **Use.** The v2 files are written to a new ignored folder (`.cache/ls1/mix_v2/`) and become the LS-1 text mix for arm I and Q5. The first build is kept only as a record.
- **Correction (v3, 2026-12-12; registered before any v3 build).**
  - **Why.** The codex verification FAILed the v2 build (f7c9ea5) on one point only. Step 5's stop rule gives hold-out = ⌊drawn / 5⌋, which was 19.12–19.98 % per source. Owner pick 1b A asks for exactly 20 % of items per source.
  - That stop rule came from the task brief, not from the owner, so this correction returns to the owner's pick. It is not a new decision.
  - **Steps 4–5 now read:**
    - Draw in seed order as before, with every 5th drawn unit (positions 5, 10, …) going to the hold-out.
    - Once the source's fit quota is reached, keep drawing until the drawn count is a multiple of 5. That is at most 4 more units, and they go to fit or hold-out by the same every-5th rule. The last drawn unit is therefore always a hold-out unit.
    - Then hold-out = drawn / 5 exactly, per source (20.00 %).
  - **If a source runs out** before its fit quota or before a multiple of 5, the build stops and the owner decides.
  - **Quotas:** the fit quotas stay as minimums, and the fit part may end a few units above them.
  - **Nothing else changes:** the picks, filter scope (1a), dedup (1c), seed, tokenizer and input pins stay as registered.
  - **Output:** the v3 files go to a new ignored folder, `.cache/ls1/mix_v3/`, with the record `results/ls1/ls1_mix_v3.json`. They become the LS-1 text mix for arm I and Q5. v1 and v2 stay untouched, as records only.

**LS-1 v2 build results (2026-12-12).** The mix was rebuilt by the corrected recipe after it was committed (2687566). Record: `results/ls1/ls1_mix_v2.json`.
- Filter drops are unchanged from the first build: WikiText-2 0 of 629, Wikinews 0 of 4,107, oasst2 388 of 32,702 and MASSIVE 188 of 11,514.

| source | exact duplicates dropped | drawn | fit units / tokens | hold-out units / tokens | hold-out share |
|---|---|---|---|---|---|
| WikiText-2 | 5 | 31 | 25 / 104,713 | 6 / 29,340 | 19.35 % |
| Wikinews | 8 | 151 | 121 / 50,345 | 30 / 13,129 | 19.87 % |
| oasst2 | 1,193 | 68 | 55 / 26,566 | 13 / 6,816 | 19.12 % |
| MASSIVE | 460 | 3,123 | 2,499 / 25,003 | 624 / 6,217 | 19.98 % |

- Hold-out = ⌊drawn / 5⌋ in every source. The drawn count is not a multiple of 5 in any source, so each share is just under 20 %, as the corrected recipe states.
- No exact string sits in both the fit and hold-out parts, raw or normalized (0 and 0, per source and over the whole mix).
- Whole files:
  - fit: 2,700 units, 209,146 tokens, sha256 `925204fa5d1a2e4652cf0b66b494874ecd8dbc50ac036255d087db761cdfead2`;
  - hold-out: 673 units, 56,129 tokens, sha256 `dbcdd8be0df28a21a834b39cfa1a308b37e21f5689920676992fe1a8c04d240e`;
  - manifest sha256 `3ae69879084d825f6d27a9df3fa153f93288c94941e75b49972caa4fe292496e`.
- Nothing else was run: arm I and Q5 are not run, and no threshold, verdict or queue item changed.

**LS-1 v3 build results (2026-12-12).** The mix was rebuilt by the v3 correction after it was committed (2e1294e). Record: `results/ls1/ls1_mix_v3.json`. The filter drops and dedup counts are unchanged from v2.

| source | exact duplicates dropped | drawn | fit units / tokens | hold-out units / tokens | hold-out share |
|---|---|---|---|---|---|
| WikiText-2 | 5 | 35 | 28 / 123,599 | 7 / 35,590 | 20.00 % |
| Wikinews | 8 | 155 | 124 / 51,386 | 31 / 13,355 | 20.00 % |
| oasst2 | 1,193 | 70 | 56 / 26,675 | 14 / 7,243 | 20.00 % |
| MASSIVE | 460 | 3,125 | 2,500 / 25,012 | 625 / 6,233 | 20.00 % |

- **Hold-out share.** Hold-out = drawn / 5 exactly in every source.
- **Extension past v2.** The extension added 4, 4, 2 and 2 units. Each source's v2 draw is an exact prefix of its v3 draw.
- **Cross-part check.** No exact string sits in both the fit and hold-out parts, raw or normalized: 0 and 0, both per source and over the whole mix.
- **Eval re-scan.** The registered eval check was re-run on every drawn unit. It found 0 matches for eval, eval_v2 and calibration, in both parts.
- **Whole files.**
  - fit: 2,708 units, 229,192 tokens, sha256 `d1aeb392246f2d5d478f0a64a44f7570339cfd3086f99f903c9ba3091863316f`.
  - hold-out: 677 units, 63,049 tokens, sha256 `b5277576886d2f4c988b1664c28dd7c4285f69833b304f34bf2bc8b4fd9330f0`.
  - manifest: sha256 `9a862388c445da2593851bbb1a263af6320e73c7673c4e21eea03c33ab649519`.
- **Not run.** Arm I and Q5 were not run. No threshold, verdict, backlog row or queue item changed.

**LS-1 v3 verification (2026-12-12).** Codex re-verified b9e70cb22d93ccd8ed7d0d1cebb321937f98a28e: **PASS**. An independent rebuild was byte-identical to the recorded fit, hold-out and manifest files, and `make test` reported 212 passed. The v3 mix stands as the LS-1 text mix.

**Owner decision on QR: option C (2026-12-12).** Owner decision, verbatim: "Owner picks: (1) authorize option C, (2) local generation, (3) push main now."
- **Option C.** It extends only the tied Q6_K conversation endpoint.
  - The looks are registered at n = 300, 400 and 500 (the cap), with 100 new private items per batch.
  - There are no other looks, and nothing runs past 500.
  - The other candidates' verdicts, and every margin, n and floor, are unchanged.
- **Items (pick 2, local generation).**
  - The new items are generated locally by the same recipe as eval_v2.
  - They are frozen and registered before either model runs, and they are never published.
  - The BF16 reference is also scored on the new items, under the same runtime and settings.
- **Prospect assessment that led to the decision.** An independent assessment ("qr-prospect-astra.md", dev notes, not in the repo) gave the verdict "prospect exists via option C".
  - Assessor: Astra 6.2. Gemini Neon was skipped because of its quota, following the owner's priority order Gemini Neon → Astra 6.2 → Fable 5.2.
  - Planning chance of a PASS by n = 300 / 400 / 500: 41 / 65 / 77 % at fixed rates, and 43 / 61 / 70 % allowing for rate uncertainty.
  - These are planning figures only. They are not a result, and they change no verdict.
- **Status.** Q6_K conversation: pending option C (owner-authorized 2026-12-12). Everything else keeps its recorded verdict, and "no PASS confirmed among the searched candidates" still stands until option C ends.
- **Not started.** Option C's pre-registration (look rule and item freeze) comes first. No item has been generated and no model has run under option C.

**QR option C: pre-registration of the conversation batches (2026-12-12, before any model ran on them).** Owner picks for the item questions, verbatim: "1 (a), 2 (a), 3 (c)". They refine pick (2) "local generation" above.
- **Generation (1a).** The coding agent wrote the new conversation items directly, the same way as the original 200 (91e231e). No model generated, rewrote or filtered any item. The author fixed each item's `must_include_any` keyword groups before any model ran. Two lenient groups were tightened during authoring, before the overlap check and the freeze.
- **Topics (2a).** The same topic families as the original 200 eval_v2 conversation items (Japanese everyday-advice requests), with new wording: food and cooking; housework, laundry and tidying; money and household budget; health, sleep and the body; family, children and school; friends, work and manners; hobbies, games and sport; outings, travel and seasons; shopping and daily tools; letters, phrases and wording.
- **Items stay private.** The items live in `evals/eval_v2/optionc/` (gitignored with the rest of `eval_v2/`). No item text appears in a commit, report or shared log. Only ids, counts and hashes are recorded. Batch records and server logs under `results/qr/**/optionc/` are gitignored too.
- **Overlap (3c).** Every authored item was checked with two tests, and an item was replaced if either matched:
  - A, the eval_v2 test: exact match or character-bigram Jaccard ≥ 0.5 on normalized text (the same normalization as `tests/test_eval_v2.py`).
  - B, `ls1.EvalIndex`, built on each reference set.
  - Reference sets: eval v1 (all categories), eval_v2 (all categories), calibration (all categories), the LS-1 v3 mix fit and hold-out. The LS-1 files were split into paragraphs, and test A also compared each line, which is stricter than whole units.
  - Internal: test A on every pair of new items, and test B with one index set per item. For a matching pair the later item was dropped.
  - Authored pool: 325 items in a fixed order. Checked: 325. Matched and replaced: 17 (16 external, 1 internal). The first 300 clean items in pool order were frozen.

    | reference set | A exact | A near (≥ 0.5) | B EvalIndex |
    |---|---|---|---|
    | eval v1 | 0 | 3 | 3 (the same 3) |
    | eval_v2 | 0 | 4 | 4 (the same 4) |
    | calibration | 0 | 0 | 0 |
    | LS-1 v3 fit | 0 | 1 | 9 (includes the A item) |
    | LS-1 v3 hold-out | 0 | 0 | 1 |
    | internal (pairs) | 0 | 1 | 1 (the same pair) |

  - One item matched both eval v1 and eval_v2, so the external rows sum to 17 hits on 16 items.
  - Re-check of the 300 frozen items: 0 matches under A and B against all five reference sets, and 0 internal pairs.
- **Frozen batches.** Ids `convc-001`..`convc-100` (batch 1), `convc-101`..`convc-200` (batch 2), `convc-201`..`convc-300` (batch 3); schema `{"id", "user", "must_include_any"}`. The sha256 values are also held in `origami.qr_own.BATCH_SHA256` and checked by the runner before a server starts.
  - batch1.jsonl `cc37f3d70d2e3e76548b904ce12c581e14c5fb6c38c7fb4b4bf1f0ef029b4cf7`
  - batch2.jsonl `5fb5888e7b39488ba0723374ec708ca1cd10cae5c6d361cfa0723ce3980cc699`
  - batch3.jsonl `49453837d43a77e2f05826d52b10eded7019f5e586a972ec738ee88c25734496`
  - all 300 (batch1 ‖ batch2 ‖ batch3 bytes) `9fe63ade0adc659adcc422ff5bcfacf01b4a68d2a945f71f19a56acb05ac091d`
  - manifest.json (ids, counts and hashes only) `7c003329d38d9992d0a92965103fdf4411f8da051aadeae47239091ed6fb28d7`
- **Models.** Only these two, checked at run time:
  - BF16 reference `artifacts/e01/qwen3-0.6b-bf16.gguf`, 1,509,347,264 bytes, sha256 `b3314af73afc08afe683ff7772c536df84aa2970ab4ed0202976652151cf6bac`.
  - Tied Q6_K `artifacts/q2/qwen3-0.6b-tied-q6_k.gguf`, 495,106,944 bytes, sha256 `3ef4b8335928452984f74a86855a8648e2d414c67f9b19361027627fc9fe2f22`.
  - BF16 is scored on the same new items under the same runtime and settings as the candidate.
- **Runtime (pinned to the original 200's own-eval path).** llama.cpp b13151 (`f7c9e791ea1695e3c3ae5912e387d707d37284d3`), `llama-server` sha256 `21666bf25837de71d86d8603940d702fa7b141211af974747d8a55a3b2b9deb9`; `experiments/e01_tiers.toml` sha256 `5bd04877a1933f91f32598520f231984b7de0048873b4b574d67b82f4c1cec6c` (server_ctx 4,096, 4 threads). Server flags: `-c 4096 -ngl 99 -t 4 -np 1 --jinja --reasoning-format deepseek`, one fresh server per batch and model. Request: the user turn only, greedy (`top_k` 1, seed 0, no prompt cache), 512 new tokens, thinking off, plain arm, eval set `eval_v2`. Scoring: `runner.score("conversation", …)`, the same `pass` key as the original 200. `scripts/qr_optionc_run.py` repeats `serve.run_category`'s loop on the batch file; `serve.py`, `runner.py` and `scoring.py` are unchanged.
- **Looks and stop rule.** Endpoint: tied Q6_K conversation only, floor 30 %, Newcombe paired 95 % vs the 5 pp margin (`qr_own.endpoint`), joined to the original 200 pairs (`qr_own.join`). Batches run in order; one heavy job at a time. For K = 1, 2, 3:
  1. `uv run python scripts/qr_optionc_run.py bf16 K`
  2. `uv run python scripts/qr_optionc_run.py tied-q6_k K`
  3. `uv run python scripts/qr_optionc_stats.py tied-q6_k K` → look at n = 200 + 100·K.
  - Stop at the first PASS or FAIL. INCONCLUSIVE at n = 300 or 400 → next batch. INCONCLUSIVE at n = 500 stays INCONCLUSIVE. Nothing runs past 500, and no batch is re-scored after its records exist (a run that crashes writes no records and may be restarted).
  - No other candidate, category, margin, floor or n changes.
- **Not run.** At this commit no model has run on any option C item.

**QR option C: amendment 1, rubric-leniency rule (2026-12-12, declared before it is computed or applied).** Codex verified 5547f9a: FAIL. Two findings: the look CLI accepted unregistered candidates and ids, and some frozen keyword groups are generic. This is a pre-scoring amendment: no option C item has been scored and no model has run on any of them. The rule below is declared here first; its threshold, the lenient items and the new hashes are recorded in a later commit.
- **Control count.** For an item with keyword groups G and a set of stand-in responses R, the control count is the number of r in R for which the scorer's `on_topic` check holds, i.e. `scoring.score_conversation(r, G, True)["checks"]["on_topic"]` (every group has a keyword that occurs in the normalized r). R is the `user` text of the original 200 eval_v2 conversation items.
- **Reference distribution.** For each of the original 200 items: its own groups against the other 199 original questions.
- **Threshold.** T = max(P95, 3), where P95 is the nearest-rank 95th percentile of the 200 original control counts (the 190th smallest value).
- **Lenient.** A frozen option C item is lenient if its control count against all 200 original questions is above T. The rule is applied once to all 300 frozen items.
- **Replacement.** Each lenient item is replaced in place (same id, same batch, same position) by a new item written directly by the coding agent, in the same topic family. Lenient ids are handled in ascending order; replacement candidates are appended to the private pool in authoring order. A candidate is accepted only if:
  - it passes the overlap checks A and B against the five reference sets (eval v1, eval_v2, calibration, LS-1 v3 fit and hold-out);
  - it passes A and B against every other item of the new 300-item set (internal);
  - its own control count is ≤ T.
  Otherwise another candidate is written for the same id, until one is accepted.
- **Re-freeze.** The batches are rewritten with the accepted replacements. `BATCH_IDS` is unchanged; `BATCH_SHA256`, the manifest and all hashes are updated, and the whole new set is re-checked (A + B external and internal, leniency) before the amendment commit.

**QR option C: amendment 1 applied (2026-12-12, still before any scoring).** No option C item had been scored, no model had run on any of them and no `llama-server` was started for option C, before or during this amendment. It changes two things against 5547f9a:
- **Gates in code** (committed in 65d71e7, which also declared the rule above).
  - `scripts/qr_optionc_stats.py` exits non-zero and writes nothing unless:
    - the candidate is `tied-q6_k`;
    - for every batch 1..K, the record ids equal `qr_own.BATCH_IDS[k]` in order, and every record carries `BATCH_SHA256[k]` and its model's pinned GGUF sha256 (`qr_own.MODEL_SHA256`);
    - for K ≥ 2, the look at K − 1 exists, was written by the same look code (`code_sha256` over `qr_own.py` and the stats script), equals its recomputation from the records, and is INCONCLUSIVE.
  - The stop rule is therefore enforced in code. `scripts/qr_optionc_run.py` checks the `llama-server` sha256 (`21666bf2…b9deb9`) before the batch, config and model, and writes the batch and model sha256 into every record.
- **Rubric-leniency rule, applied as declared.**
  - The original 200 control counts give a nearest-rank P95 of 14, so T = max(14, 3) = 14.
  - 14 items were excluded by the control-threshold check and replaced in place; of the 16 replacement candidates written, 2 were rejected as near-duplicates; ids withheld.
- **Re-check of the re-frozen 300.** 0 matches under A or B against eval v1, eval_v2, calibration, LS-1 v3 fit and hold-out; 0 internal pairs; 0 lenient items (largest control count 14). Ids and order are unchanged.
- **New hashes** (they supersede the ones in the pre-registration above):
  - batch1.jsonl `af6a8a2522d23dcc20e8ef8b2d7c11efa322a9305852ee9318f1b99fca6788d6`
  - batch2.jsonl `8c757a85f0e80b24da1963e83a14b5b993c1bd521bfd2beadeb774c9bbad0700`
  - batch3.jsonl `68bf7907b0c2a4f4a4e25ec9d8c6bb4d150e74ff064938532b84fca934833aed`
  - all 300 `6b6205b78d74a61e830e8a680490648bb51990175db30e7193c46b52887b1b76`
  - manifest.json `eefe0a0fecec77544d6a34080d0e81d7967ddc7bb946ba517723b528380f30d1`
- Models, runtime, per-look commands and the stop rule are unchanged from the pre-registration (the look CLI's only accepted candidate is `tied-q6_k`).

**QR option C: amendment 2 (2026-12-12, still before any scoring).** A codex re-check of 1f0126a found two gaps in the look CLI, both shown with synthetic records only. No option C item had been scored, no model had run on any of them, and no `llama-server` was started for option C, before or during this amendment. Only the gate code changes. The items, hashes, leniency rule, endpoint, margin, floor, n and stop rule are unchanged.
- **Strict record types.** Records are no longer coerced with `bool(...)`. Every record the endpoint reads must be an object with a string id and a `score` object whose `pass` is a real JSON boolean. That covers both models' original 200 conversation records and every batch record. A string, number, null, list, object or missing `pass` is refused, and so is a malformed record. Before this fix, a candidate batch with `pass` set to the JSON string `"false"` was counted as passing and produced a PASS at n = 300.
- **Every earlier look is re-checked.** For look K, the CLI recomputes every look 1..K−1 from the records itself, and refuses unless each one is INCONCLUSIVE. The stored files do not decide this. It then requires each look file 1..K−1 to exist, to carry the same `code_sha256`, and to equal its recomputation in full. Before this fix, only look K−1 was checked: with K = 1 recomputing to FAIL and no K = 1 file, a forged but self-consistent K = 2 INCONCLUSIVE file let K = 3 write the look at n = 500.
- In both cases the CLI exits non-zero and writes no look file. The tests for these cases were written first; they fail on 1f0126a and pass after the fix.

**QR option C: look K = 1 (2026-12-12): INCONCLUSIVE at n = 300.** The codex re-check passed the amended pre-registration at fee5de2, and the owner authorized look K = 1 only. Batch 1 (convc-001..100) was scored as registered, from a clean tree at fee5de2, one heavy job at a time. Commands, in order:
1. `qr_optionc_run.py bf16 1`
2. `qr_optionc_run.py tied-q6_k 1`
3. `qr_optionc_stats.py tied-q6_k 1`

Each exited 0 and nothing was refused. The runners recorded:
- llama-server `21666bf2…b9deb9` (b13151, f7c9e79);
- batch1 `af6a8a25…6788d6`;
- config `5bd04877…1cec6c`;
- BF16 GGUF `b3314af7…cf6bac` and tied Q6_K GGUF `3ef4b833…fe2f22`, all equal to the pins;
- 0 request errors on either model.

| | BF16 | tied Q6_K |
|---|---:|---|
| batch 1 passes (of 100) | 34 | 33 |
| n = 300 passes (original 200 + batch 1) | **112** | **113** |

- Paired cells: both 68, BF16 only 44, Q6_K only 45, neither 143. Drop −1/300 (−0.33 pp). Newcombe paired 95 %: [−6.50, 5.84] pp. McNemar exact p = 1.0.
- Floor: 30 % (113/300 = 37.7 %), met.
- Verdict: **INCONCLUSIVE**. The upper bound 5.84 pp is above the 5 pp margin, and the lower bound is not above it.
- The look file is `results/qr/qwen3-0.6b/tied-q6_k/own/optionc_look300.json`, with `code_sha256` `fce8d6cb…396548`.
- The per-item records and server logs stay gitignored. The per-model batch summaries are kept locally and not committed.
- **K = 2 is not started.** Under the stop rule it would be next, but the owner reserved it until codex verifies K = 1.

**QR option C: look K = 2 (2026-12-12): INCONCLUSIVE at n = 400.** The codex check passed look K = 1 at e2cfd95. Because K = 1 was INCONCLUSIVE, the registered rule continues to K = 2, and the owner authorized K = 2 only. Batch 2 (convc-101..200) was scored as registered, from a clean tree at e2cfd95, one heavy job at a time. Commands, in order:
1. `qr_optionc_run.py bf16 2`
2. `qr_optionc_run.py tied-q6_k 2`
3. `qr_optionc_stats.py tied-q6_k 2`

Each exited 0 and nothing was refused. The runners recorded:
- llama-server `21666bf2…b9deb9` (b13151, f7c9e79);
- batch2 `8c757a85…0700`;
- config `5bd04877…1cec6c`;
- BF16 GGUF `b3314af7…cf6bac` and tied Q6_K GGUF `3ef4b833…fe2f22`, all equal to the pins;
- 0 request errors on either model.

The stats CLI recomputed look K = 1 from the records as INCONCLUSIVE, and the stored look K = 1 file matched that recomputation.

| | BF16 | tied Q6_K |
|---|---:|---|
| batch 2 passes (of 100) | 42 | 38 |
| n = 400 passes (original 200 + batches 1–2) | **154** | **151** |

- Paired cells: both 96, BF16 only 58, Q6_K only 55, neither 191. Drop 3/400 (0.75 pp). Newcombe paired 95 %: [−4.46, 5.96] pp. McNemar exact p = 0.851.
- Floor: 30 % (151/400 = 37.75 %), met.
- Verdict: **INCONCLUSIVE**. The upper bound 5.96 pp is above the 5 pp margin, and the lower bound is not above it.
- The look file is `results/qr/qwen3-0.6b/tied-q6_k/own/optionc_look400.json`, with `code_sha256` `fce8d6cb…396548`.
- Per-item records and server logs stay gitignored. The per-model batch summaries are kept locally and not committed.
- **K = 3 is not started.** Under the stop rule it would be next (n = 500, the last look), but the owner reserved it until codex verifies K = 2.

**QR option C: look K = 3, final (2026-12-12): INCONCLUSIVE at n = 500. The tied Q6_K conversation endpoint is INCONCLUSIVE.** The codex check passed look K = 2 at 382d4dd. Because K = 2 was INCONCLUSIVE, the registered rule continues to the last look, K = 3. Batch 3 (convc-201..300) was scored as registered, from a clean tree at 382d4dd, one heavy job at a time. Commands, in order:
1. `qr_optionc_run.py bf16 3`
2. `qr_optionc_run.py tied-q6_k 3`
3. `qr_optionc_stats.py tied-q6_k 3`

Each exited 0 and nothing was refused. The runners recorded:
- llama-server `21666bf2…b9deb9` (b13151, f7c9e79);
- batch3 `68bf7907…833aed`;
- config `5bd04877…1cec6c`;
- BF16 GGUF `b3314af7…cf6bac` and tied Q6_K GGUF `3ef4b833…fe2f22`, all equal to the pins;
- 0 request errors on either model.

The stats CLI recomputed looks K = 1 and K = 2 from the records as INCONCLUSIVE, and the stored look files matched those recomputations.

| | BF16 | tied Q6_K |
|---|---:|---|
| batch 3 passes (of 100) | 40 | 39 |
| n = 500 passes (original 200 + batches 1–3) | **194** | **190** |

- Paired cells: both 122, BF16 only 72, Q6_K only 68, neither 238. Drop 4/500 (0.8 pp). Newcombe paired 95 %: [−3.84, 5.44] pp. McNemar exact p = 0.800.
- Floor: 30 % (190/500 = 38.0 %), met.
- Verdict: **INCONCLUSIVE**. The upper bound 5.44 pp is above the 5 pp margin, and the lower bound is not above it.
- Under the registration ("INCONCLUSIVE at n = 500 stays INCONCLUSIVE. Nothing runs past 500"), this is the final verdict for the tied Q6_K conversation endpoint under option C. No further look, batch or re-score is registered.
- The look file is `results/qr/qwen3-0.6b/tied-q6_k/own/optionc_look500.json`, with `code_sha256` `fce8d6cb…396548`.
- Per-item records and server logs stay gitignored. The per-model batch summaries are kept locally and not committed.

**Owner decision on arm I and Q5 inputs (2026-12-12).** Owner decision, verbatim: 「おすすめで全部決める (Recommended)」. It adopts the recommended option of every open point in the arm I and Q5 input checks: A1, B1, C1, D1 (arm I) and E1, F1, G2, H1 (Q5). No threshold, margin, floor, n or queue order changes. The queue order stays arm I, then Q5.

**Arm I pre-registration addendum (2026-12-12; written and committed before any build or run of arm I).** It fixes every input of the arm I line (Q4 block, "Arm I: importance-matrix Q4_K_M …") with the line or decision that fixes it. It changes no threshold.
- **Layout (owner pick A1, tied).** T leads E01 on every measure Q2 recorded: bytes, llama-perplexity, own eval and tool calls (Q2 results). So "the better of the two layouts" is the tied layout. Base: the Q2 tied BF16 `artifacts/q2/qwen3-0.6b-tied-bf16.gguf`, 1,198,182,272 bytes, sha256 `42b83edd4adace85ed0f6a5f20d4e6f6cbce3a952daa1d3df36ed19af5b7a962` (Q2 results, "Build").
- **Calibration text.** The LS-1 v3 fit part `.cache/ls1/mix_v3/ls1_fit.txt`, sha256 `d1aeb392246f2d5d478f0a64a44f7570339cfd3086f99f903c9ba3091863316f`, 229,192 tokens. Fixed by the v3 correction ("They become the LS-1 text mix for arm I and Q5") and the codex PASS on b9e70cb. The fit part only: the hold-out is never seen (LS-1 recipe; owner decision "imatrix on 80 %"). The eval, eval_v2 and calibration items are excluded (LS-1 recipe filter; v3 re-scan, 0 matches).
- **Tool (owner pick B1).** `llama-imatrix` from the same llama.cpp checkout, b13151 `f7c9e791ea1695e3c3ae5912e387d707d37284d3`. It is not built yet; it is built once with `cmake --build .cache/llama.cpp/build -j 8 --target llama-imatrix`.
  - Before the build, the checkout HEAD must equal `f7c9e791…` and `llama-server` must hash to `21666bf25837de71d86d8603940d702fa7b141211af974747d8a55a3b2b9deb9`.
  - Every regular file in `build/bin` is hashed before and after. If any existing file changes, the run stops. New files are allowed. Record: `results/armI/tool.json`.
- **imatrix settings (owner pick B1, "defaults with stated values").** `llama-imatrix -m <tied BF16> -f ls1_fit.txt -o .cache/armI/ls1_fit.imatrix.gguf -c 512 -ngl 99 -t 4`, without `--process-output` (owner pick B1 (a), below).
  - Every chunk of the fit part: no `--chunks` is given, so the tool takes all of them (about 447 at 512).
  - It is computed on the tied BF16, the file that is then quantized.
  - Threads: 4, as `experiments/e01_tiers.toml` (`threads = 4`; "seed and threads as in the E01 tier config"). imatrix does no sampling, so no seed applies.
  - Output format: the tool's default (GGUF imatrix). It is hashed before use.
  - **Output tensors: NOT collected, the tool default `process_output = false` (owner pick B1 (a), 2026-12-12, verbatim: 「a: 標準のまま (Recommended)」; amended after codex FAIL of 7413d54).** No `--process-output` is given. In b13151 the default is `process_output = false` (`common/common.h`), and the collection rule counts `output.weight` and `token_embd.weight` as output-side tensors (`tools/imatrix/imatrix.cpp`, the `is_output` test). The tied Qwen3 loader uses `token_embd.weight` as the LM head (`src/models/qwen3.cpp`). So in arm I `token_embd.weight`, the tied embedding and LM head, gets no imatrix statistics, and `llama-quantize` quantizes it as it would without an imatrix. `scripts/armI_run.py` sets `PROCESS_OUTPUT = False`.
    - **Known limitation.** The effect of this choice on PPL and own eval is unmeasured: no imatrix with `--process-output` is made, so arm I does not tell how much of its result would change if the tied LM head were weighted too.
- **Quantize.** Stock `llama-quantize` b13151, `llama-quantize --imatrix .cache/armI/ls1_fit.imatrix.gguf <tied BF16> artifacts/armI/qwen3-0.6b-tied-imatrix-q4_k_m.gguf Q4_K_M` (arm I line and Q4 addendum: the importance matrix is the only change). The file is hashed and its bytes recorded (`results/armI/quantize.json`). It is the arm's file, not an intermediate one, so it is kept until the arm's records are complete.
- **PPL (≤ 18.62).** `llama-perplexity -m <arm I file> -f .cache/e01_wikitext2_test.txt -c 2048 --chunks 40 -ngl 99`, text sha256 `696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83` (Q4 addendum; Q2 results). The point estimate is read from "Final estimate: PPL = x +/- y" and compared as written, as in Q2.
- **Own eval (owner pick C1, torch harness).** The 41/78 and 36/78 thresholds were set against E01's 33/78, which was measured with the torch harness, so the same harness is used. Q2 used it for T as well. Command: `python -m origami.ffn.row --stage serve --variant gguf:artifacts/armI/qwen3-0.6b-tied-imatrix-q4_k_m.gguf --layers 12,13,14,15 --gram-dir artifacts/ffn/gram --ridge 0.01`, with the `experiments/ffn_sweep.toml [full.serve]` profile: MPS fp32, seed 0, all 78 items. The weights are dequantized from the GGUF.
  - own = conversation `pass` + extraction `exact` + tool `exact`. On the committed records this rule reproduces T 36, E01 33, arm A 35 and arm B 49 (`tests/test_armi_q5.py`).
- **Tool calls on the 24 call-expected items** (reported, deciding nothing). From the same records: `decision_ok` summed over the tool items whose expected call in `evals/eval/tool_calling.jsonl` is not null. This reproduces T 7, E01 6 and original 16. The 4 no-call items are reported beside them.
- **Verdict** (arm I line, unchanged). **PASS:** own ≥ 41 and PPL ≤ 18.62. **FAIL:** own ≤ 36. **Otherwise INCONCLUSIVE.**
- **Eval v2 on INCONCLUSIVE (owner pick D1, descriptive only).** Eval v2 (200 items per category) through `llama-server` b13151 with the E01 tier settings (`origami.tiers.run.own_eval`, as Q6 ran it) on the arm I file. It is reported beside the 78-item result, sets no threshold and changes no verdict.
  - Per-item records go to `results/armI/armI_v2_own_records.jsonl` (gitignored). The server log goes to `.cache/armI/`.
  - It runs only after an INCONCLUSIVE verdict.
- **Code that runs** (committed unchanged with this addendum): `scripts/armI_run.py` stages `tool`, `imatrix`, `quantize`, `ppl`, `own`, `stats` and `evalv2`, one invocation per stage, one heavy job at a time. The `tool` stage writes `results/armI/tool.json` with status ok or failed. `imatrix`, `quantize`, `ppl` and `evalv2` refuse before any command unless that record says ok, holds the registered `llama-server` hash, and every file in `build/bin` still hashes as recorded after the build (amended after codex FAIL of 7413d54). Also `src/origami/armi.py` (counts, PPL parse, verdict) and the existing `origami.ffn.row`. Each stage checks its input hashes and stops below 10 GiB free. Records go to `results/armI/`.
- **Not run.** Nothing here is built or run before codex verifies this addendum.

**Q5 pre-registration addendum (2026-12-12; written and committed before any build or run of Q5).** It fixes every input of the "Q5. LS-1" block with the line or decision that fixes it. It changes no threshold. Q5 runs after arm I, as queued.
- **Fixed by the Q5 block.** Qwen3-0.6B at revision `c1899de289a04d12100db370d81485cdf75e47ca`, layers 12–15, activation selection, keep 0.5 (k = 1,536). The index sets are recomputed from the committed Gram `artifacts/ffn/gram` (sha256 `69c014b79eeccfaebf91e69f366a71bcb1d4799f617f2bc7a1333d5a526d4b1d`). They must equal the existing rows' digests: 12 `392e6e259a58bf3e`, 13 `015b75f83436cce2`, 14 `9fb61f1160d7000a`, 15 `240835f6c7b6f053`. A mismatch stops the run before any map is saved.
- **Texts.** Fit: `.cache/ls1/mix_v3/ls1_fit.txt` (sha256 `d1aeb392…316f`). Hold-out: `.cache/ls1/mix_v3/ls1_holdout.txt` (sha256 `b5277576886d2f4c988b1664c28dd7c4285f69833b304f34bf2bc8b4fd9330f0`). Both are fixed by the LS-1 recipe ("Q5 arm C's LS refit uses the fit part"; the ridge choice and the error ratio use the hold-out; the refit never sees the hold-out), the v3 correction and the codex PASS.
- **Gram on raw text (owner pick E1).**
  - Each part's whole file is tokenized once with the pinned snapshot's HF tokenizer: `add_special_tokens=False`, no chat template, no BOS.
  - **Tokenizer check, before any forward pass.** These ids must equal `llama-tok`'s ids on the same file, from `artifacts/e01/qwen3-0.6b-bf16.gguf` (sha256 `b3314af7…51cf6bac`) with add_special and parse_special false, the tokenizer that counted the 229,192 tokens. If they differ in either part, the run stops and reports the first differing position (`results/q5/tokcheck.json`).
  - The ids are cut into consecutive non-overlapping windows of 2,048 tokens, the last one shorter. Each window is one forward pass of the original model.
  - G = HᵀH, with H the input of `mlp.down_proj`, accumulated in float64 over every token once.
  - CPU, fp32, seed 0, as `[full.calib]`. Original model in every layer (the contrast with arm D).
- **LS map.** M = Wd G[:,S] (G[S,S] + λI)⁻¹ on the fit-part Gram, with λ relative to the mean of diag(G[S,S]) (D19, D21; `reduce.ls_map`).
- **Ridge (owner pick F1).** Grid {1e-6, 1e-4, 1e-2, 1e-1}, the values D21 compared. One λ for all four layers, the one with the lowest mean held-out error over layers 12–15. An exact tie goes to the larger λ.
- **Error ratio.** Relative FFN output error sqrt(Σ‖M h_S − Wd h‖² / Σ‖Wd h‖²) (`reduce.output_error`). In-sample is measured on the fit-part Gram, held-out on the hold-out Gram, both with the map fit on the fit part. Each layer's ratio at the chosen λ is compared with ≤ 1.2. The full table over the grid is recorded (`results/q5/ridge.json`).
- **Arm C file.** The four index sets and maps are saved to `.cache/q5/armC_maps.safetensors`, gitignored and hashed. They are applied by the new variant kind `maps:<path>` in `origami.ffn.row`: gate and up are sliced to the index, and down is replaced by M.
- **PPL(C) and own(C) (owner pick G2, harness).** The Phase 1 row harness as it is, with the `ffn_sweep.toml [full]` profiles.
  - Score: CPU fp32, WikiText-2 test, 40 windows of 2,048, stride 2,048; PPL from `score.wikitext2.ppl`. The public subset at limit 200 is reported beside it.
  - Serve: MPS fp32, seed 0, all 78 items, own counted as in arm I.
- **Same-session re-score of arm A (owner pick G2, descriptive).** Arm A (`ffn:activation:none:0.5`) is re-scored for PPL and own eval in the same session. If either differs from its record (PPL 20.76196367696757, own 35), both values are reported and the difference goes to the owner. Reuse is not changed, and the verdict uses the registered 20.762 and 35.
- **Verdict** (Q5 block, unchanged; amended after codex FAIL of 7413d54 so a malformed record cannot pass: the ratios are stored per layer, and the verdict raises unless exactly layers 12, 13, 14 and 15 are present and every ratio and the PPL are finite). **PASS:** PPL(C) ≤ 20.762, own(C) ≥ 45 and every layer's ratio ≤ 1.2. **FAIL:** PPL(C) > 20.97 or own(C) < 42. **Otherwise INCONCLUSIVE:** record, spend no more. The readings of each outcome are as written in the Q5 block.
- **Arm D (owner pick H1).** Not run.
- **Code that runs** (committed unchanged with this addendum):
  - `scripts/q5_run.py` stages: `tokcheck`, `gram fit`, `gram holdout`, `ridge`, `serve C`, `score C`, `serve A`, `score A`, `stats`.
  - `src/origami/ffn/rawgram.py` (windows and Gram), `src/origami/ffn/q5.py` (index, maps, ridge pick, verdict) and `src/origami/armi.py` (own count).
  - The `maps:` variant in `src/origami/ffn/variants.py` and `src/origami/ffn/row.py`.
  - Records go to `results/q5/`. Grams and maps go to `.cache/q5/`.
- **Not run.** Nothing here is built or run before codex verifies this addendum.

**Q7. R02 kill test** (backlog rule, unchanged; behind R01; only if Q1(e) does not close it). If it would end R02, report to the owner first.

**Q7 not run (owner decision 2026-12-13).** Owner decision, verbatim: "[ORIGAMI Q7 / R02] Owner picks A: park R02. Record 'not testable as pre-registered; best-case shrink 0.26–1.5%' and move on." R02 is **parked**. This is not a FAIL: no hypothesis was tested and no model ran. The read-only input check (`queue-q7.md`, outside the repo) found two walls against the registered path (rank 614 → Q4_K_M → loaded by b13151):
- **Loader:** b13151 has no low-rank FFN loader. `src/models/qwen3.cpp` l.47–49 creates `ffn_gate`, `ffn_up` and `ffn_down` as required full-shape tensors, so a file with factor tensors does not load (the same wall as Q6). A loader and graph change needs its own owner decision.
- **Quantization:** at r = 614 the factor whose row length is r fits no Q4_K / Q6_K (multiple of 256) or Q5_0 / Q8_0 (multiple of 32) block, so it falls back to F16 and the file **grows**: +1,871,248 B (+0.386 % of E01) for `ffn_down` only, +4.28 % for all three FFN matrices.
- **Best case at quantizable ranks** (r = 512–608, at or below the 80 % rank): the file shrinks by 0.26–1.5 % of E01 (484,219,840 B): 0.260 % (`ffn_down` only, r = 608) to 1.518 % (all three, r = 512). These are byte counts from the check, not measured files.

**Q8. R08 / R16 tool calling** (backlog rules unchanged; scoring per both reviews). Score call / no-call, tool name and exact arguments separately, on E00 and E01, including the no-call items (eval v2 has 30 of 200). Report call-expected and no-call items separately and count end-to-end time. For R16's one-pass pick, offer "no call" as one of the candidate options beside the tool names (Fable §7, R16: "Score 'no call' as one of the options").

**Q8 pre-registration (owner decision 2026-12-13; written and committed before any Q8 code, step 0 or run).** Owner decision, verbatim: "[ORIGAMI Q8] Owner decision: A. Accept every recommendation in queue-q8.md §4 (1c, 2a, 3, 4c, 5, 6b, 7b, 8, 9: Q8 runs before Q7, 10). Proceed: freeze rules → pre-register → codex verify → build code → run." This block fixes every Q8 input. It replaces the backlog's point bars for R16 (≥ 71.4 %, ≤ ⅕ latency) with the interval endpoints below, and makes R08 a control without a verdict. No floor, margin or verdict of any other test changes. Picks marked *(writer pick)* are not in the owner's list; codex reviews them.
- **Amendment after codex verify (owner decisions 2026-12-13; written before any Q8 code, step 0 or run).** Codex failed the first version of this block (e96f57c). This amendment edits the block in place; the bullets below are the rules in force. Owner decisions, 2026-12-13:
  1. **R16 verdict per arm.** E00 and E01 each get their own PASS / FAIL / INCONCLUSIVE R16 verdict; neither decides alone. The first version's "R16's kill-test verdict is E00's verdict" is withdrawn, with its citation: "around the original model" is R08's backlog wording (`research-backlog.md`, R08 row), not R16's. The method tested is the registered one: K + 1 separate prefills, argmax of the continuation log-prob sums. It is a fixed argmax rule, not a probability over an exclusive and exhaustive partition of tool calls. The backlog's "one forward pass" variant (`research-backlog.md`, R16 row) is **not** tested by Q8 and stays a separate open item.
  2. **Argument stage.** Only the picked tool is offered, `tool_choice` auto. If the argument request returns no call, the item is a tool-call failure: its tool exact is wrong. The conditional name rate and the composition of tool exact are fixed under "Arguments after the pick" and "Reported only".
  3. **Time notation.** "6:30" vs "06:30" is not normalised; it counts wrong and does not trigger a retry. The count of such notation-only mismatches is reported separately, descriptive, with no verdict.
  4. **Session mismatch.** If session 2's outputs or picks differ from session 1's, the run stops and is reported; its results are not used until the cause is found and a re-run is pre-registered.
  - The other fixes in this amendment fill gaps the owner already approved in `queue-q8.md` §4. They are: the 30-item no-call comparison, the grammar gate, the timing and failure rules, the peak-RSS definition, the token-ID check and the queue condition.
  - **Second amendment (after codex re-verify of fdf19c7; still before any Q8 code, step 0 or run):**
    - The grammar and prompt gate now reads each request's own `__verbose` response, not the debug log.
    - The token-ID check states what it proves.
    - Candidate tokenization and the join check are fixed.
    - The argument request is sent whenever the pick chooses a tool, as in real use. This is the reading of owner decision 2 given with the re-verify request.
    - The stop-rule boundaries and the report-only aggregates are fixed.
  - **Third amendment (after codex re-verify of 727c410; still before any Q8 code, step 0 or run):**
    - The pre-run gate's coverage is limited to the scored baseline and R16 bodies. The warm-up is out of scope, and R08 is gated on its actual responses.
    - The "never a false pass" claim is limited to the BOS case.
    - A response contract is fixed, and error records are never scored.
    - A zero generation server-time sum gives a ratio of "n/a".
    - The notation-only match is on whole string values.
  - **Fourth amendment (owner decision 2026-12-13, after the code commit and before step 0, any session or any scored run):**
    - **Finding.** A smoke check of the code on E00 with 3 calibration tool items only (no eval v2 or Phase 1 item, no timing figure) showed that the registered C_X, ending in the closing quote alone, is decided by that token. The bare quote (id 1) after the name cost about −25 in log-prob on every tool candidate checked, so on this check the pick chose "no call" on all 3 items and did not agree with greedy generation. In greedy generation the model writes the name followed by the merged quote+comma token (id 497), not a bare quote. A codex re-measure reproduced this.
    - **Owner decision.** Each tool candidate ends with the merged quote+comma: C_X = `<tool_call>` + `\n{"name": "X",`. Reason: it is the token the model emits after the name, and it marks the end of the name, so a name cannot score as a prefix of a longer one. On the same smoke check, the changed C_X no longer carries the bare-quote cost, and the join check passes.
    - The join check, the scored part (from n), the no-call pass, the argmax and the tie order are unchanged. Only the text of C_X changes.
    - This was fixed before any scored run: no step 0, no `grammar-check` stage, no session and no eval v2 or Phase 1 item had been run on any version of the code.
- **Deciding set (Q8-only exception to "Own-eval counts '/78'…" in "Pre-registration of Q1–Q8 and test B").** For Q8 only, eval v2 decides: `evals/eval_v2/tool_calling.jsonl` (sha256 `390323b52c818ba45a57d00745c224a49801fa2e3ac638f7a43dec45e1fb2c7e`), 200 items, 170 call and 30 no-call, tools from `evals/tools_v2.json` (sha256 `d3bb3f6e9ab2a67d4ef1e3f804720988b301b4f0802e60651ee55afab8259032`). The Phase 1 set `evals/eval/tool_calling.jsonl` (sha256 `a8bdcba956b32f1bea02ee112aad8d4d323b579b9f817474f8bcc527317f07f0`; 24 call, 4 no-call; tools from `evals/tools.json`, sha256 `6e94c5fc…ace13f`) is run the same way and reported beside it; it decides nothing.
- **n = 200, fixed.** No top-up past 200 (the own-eval "+100 per step" rule does not apply to Q8). INCONCLUSIVE is an accepted outcome.
- **Arms.** E00 = the original Qwen3-0.6B as the BF16 GGUF `artifacts/e01/qwen3-0.6b-bf16.gguf` (sha256 `b3314af73afc08afe683ff7772c536df84aa2970ab4ed0202976652151cf6bac`, 1,509,347,264 B). E01 = `artifacts/e01/qwen3-0.6b-q4_k_m.gguf` (sha256 `5a66c1be5dc3196aa33dc1bed397aaee85042362d46298bc56ec7c2c4c1e3f75`, 484,219,840 B). Both run on llama.cpp b13151 (commit `f7c9e791ea1695e3c3ae5912e387d707d37284d3`), `llama-server` with the current `src/origami/tiers/serve.py` settings: `--jinja --reasoning-format deepseek -np 1 -ngl 99`, greedy (`top_k` 1, seed 0, `cache_prompt` false), `enable_thinking` false, the tools passed and `tool_choice` left at the server default (auto), as in the QR step 0 baseline (`-c 4096 -t 4`, `results/qr/qwen3-0.6b/bf16_own.json` settings). The torch harness is not run.
- **Two methods per arm.**
  - **Generation** (the baseline): the serve.py request as it is, scored by `score_tool_call` (`src/origami/evals/scoring.py`, unchanged). It keeps b13151's lazy tool grammar (schema-constrained after the tool-call trigger).
  - **R16 pick**, no grammar. The prompt is the text the server prefills for the same request (messages, tools, `enable_thinking` false), rendered by the same server's `/apply-template` endpoint *(writer pick)*. The ids are that text through the same server's `/tokenize` with `add_special` true and `parse_special` true, the flags the chat path uses for the rendered prompt (`tools/server/server-context.cpp` l.5358 vs l.6445–6449 in b13151). `llama-score`'s own `tokenize` op is not used: it does not parse special tokens (`native/llama_score.cpp` l.33–39). The chat path tokenizes its rendered prompt with `tokenize_mixed` (`tools/server/server-common.cpp` l.1282), the function `/tokenize` calls, with the same two flags.
    - **Candidate ids** (cut from the joined text, not tokenized separately). For each offered tool X, the string P + C_X is tokenized in one `/tokenize` call with `add_special` true and `parse_special` true. P is the `/apply-template` text, and C_X = `<tool_call>` + `\n{"name": "X",` (fourth amendment: the name is followed by the merged quote+comma, id 497 on b13151). The no-call pass uses P + `<tool_call>` the same way.
      - **Join check:** the first n ids of each joined sequence must equal the prompt ids (P alone, same call flags; n = their count), and id n must be 151657 (`<tool_call>`). The no-call sequence must be exactly the prompt ids + [151657].
      - **Scored part:** the ids after position n are the continuation, scored with `llama-score` `score` from n. Anything `add_special` adds sits at the start of P and is covered by the join check, which also catches a merge across the join.
      - A failed check stops the run.
    - **Prompt checks** (any failure stops the run).
      - (i) Per item and session, the id count n equals the generation record's `prompt_tokens`. This is necessary, not sufficient.
      - (ii) In the check run before session 1 ("Grammar and prompt check"), per request: the response's `__verbose.tokens_evaluated` (the server's prompt id count for this request) equals n, and `__verbose.prompt` equals P byte for byte. `__verbose.prompt` is the server's prompt ids for this request, detokenized with special tokens.
      - **What (ii) proves.** For that request, the server's prompt has n ids, and those ids decode to P. Code reading adds that both sides run `tokenize_mixed` with the same flags on the same vocab, which is deterministic, so the id sequences are equal when the server's rendered text equals P.
      - **What (ii) does not prove.** It does not show raw id equality: b13151 returns no prompt ids in a chat response (`__verbose.tokens` holds the generated tokens), and detokenization is not shown to be injective. A different sequence of n ids that decodes to the same bytes would pass. Only for a BOS or other special token the server adds and P lacks is the outcome one-sided: the byte check fails and the run stops, a false stop, never a false pass. That one-sidedness does not extend to the same-length, same-bytes case above, which would pass.
    - With `llama-score` (`native/llama_score.cpp`, sha256 `47b3ad03…c7a29`, unchanged; same GGUF, `n_ctx` 4096, 99 GPU layers, 4 threads) on those ids: one pass gives p = p(`<tool_call>`, id 151657) at the first answer position; one pass per offered tool X gives log p(`<tool_call>` + `\n{"name": "X",`), ending with the merged quote+comma *(owner decision, fourth amendment; it replaces the first version's closing quote alone)*. Options: "no call" with log(1 − p), and each of the K offered tools with its log-prob. The pick is the argmax. An exact tie goes to the earlier option in the order [no call, offered tools in item order] *(writer pick)*. That is K + 1 passes per item, each a separate prefill.
    - **What the pick is (owner decision 1).** A fixed argmax rule over K + 1 scores: log(1 − p) and K continuation log-prob sums. It is not a probability over an exclusive and exhaustive partition: the tool-call mass outside the K scored prefixes (another name, other spacing) belongs to no option, and the K tool scores need not sum with 1 − p to 1. Only the argmax is used. The backlog's single-forward-pass variant is not tested here.
  - **Arguments after the pick (owner decision 2):** whenever the pick chooses a tool, one generation request is sent with the serve.py settings, `tools` = [the picked tool only], `tool_choice` auto, so the same lazy grammar applies. The pipeline runs as it would in real use: the request is sent whatever the item's expected label, so it is also sent for a no-call item where the pick chose a tool. Its time counts in the item's wall time. When the pick is "no call", no argument request is sent. The output is scored by `score_tool_call` against the item's expected call.
    - **Pick tool exact** on a call item = (picked tool = expected tool) AND (the argument output has exactly one call, `name_ok`) AND (`exact` from `score_tool_call`). If the argument request returns no call, the item is a tool-call failure: pick tool exact is wrong.
    - **Pick tool exact on a no-call item** = the pick is "no call". A no-call item where the pick chose a tool is wrong whatever its argument output; that output is still recorded.
    - The name endpoint uses the pick alone. A picked tool that is right still counts right for name accuracy when the argument request returns no call.
- **R16 endpoints** (per arm; d = rate(generation) − rate(pick), paired, Newcombe 95 % with exact McNemar p via `src/origami/paired.py`; margin 5 pp; nominal 95 % per endpoint, `success-criteria.md` "Multiplicity"):
  1. **Name accuracy on the 170 call items.** Generation: `name_ok`. Pick: the picked option is the expected tool ("no call" counts wrong). PASS: upper bound of d ≤ 5 pp. FAIL: lower bound of d > 5 pp.
  2. **Call / no-call decision accuracy on all 200 items.** Generation: `decision_ok`. Pick: a call item picked any tool, a no-call item picked "no call". Same margin and rules.
  3. **Wall time.** Per item, r = t(pick) / t(generation), each t the mean of the item's two session times. The endpoint is the geometric-mean ratio, with 95 % interval exp(mean ln r ± 1.96 · sd(ln r) / √200), sd with ddof 1 *(writer pick: geometric mean on the log scale)*. PASS: upper bound ≤ 0.2. FAIL: lower bound > 0.2.
  - Otherwise each endpoint is INCONCLUSIVE (`success-criteria.md`, prospective procedure item 5). No absolute floor applies: the frozen 35 % tool floor belongs to the own-eval tool-exact metric, which is not an R16 endpoint.
  - **Combination, per arm (owner decision 1):** an arm's R16 verdict is PASS when all three endpoints PASS; FAIL when any endpoint FAILs; INCONCLUSIVE otherwise. E00 and E01 each get their own R16 verdict, and both are reported. Neither decides alone, and no combined R16 verdict is formed.
  - **Reported only** (no verdict):
    - **No-call accuracy on the 30 no-call items** (`queue-q8.md` §4.4 (a), report-only; §4.4 (c), endpoint 2, is the deciding no-call condition). d = rate(generation) − rate(pick), paired Newcombe 95 % with exact McNemar p (`paired.py`), margin 5 pp. The interval is labelled with the same PASS / FAIL / INCONCLUSIVE wording, marked "report-only". It does not enter the combination.
    - **Conditional name rate** on the 170 call items. Generation: `name_ok` over the items whose output has exactly one parsed call. Pick: picked tool = expected tool, over the items where the pick chose a tool (any tool; the argument output does not enter the denominator).
    - **Conditional exact-argument rate:** `exact` over the call items with the right name. For generation that is `name_ok`; for the pick it is the right picked tool, with "no call" in the argument stage counting wrong.
    - **Tool exact per method:** `exact` for generation; pick tool exact as defined above.
    - **Zero denominators:** every rate is reported as numerator / denominator. A rate whose denominator is 0 is reported as "n/a (0/0)": no value, no interval, nothing imputed.
    - **Server time:** the sum of the response `timings` `prompt_ms + predicted_ms` over the item's chat-completion requests. For generation that is one request. For the pick it is the argument request when one is sent, else 0. `/apply-template`, `/tokenize` and `llama-score` report no server timings and are not included. Per item, the mean of the two sessions. Reported per arm and method: the sum over the 200 items, the median per item, and the ratio of the sums (pick / generation). If the generation sum is 0, the ratio is reported as "n/a". There is no per-item ratio, since the pick's server time can be 0.
- **Timing.** The deciding time is client wall time: one `time.perf_counter()` span per item and method. It starts just before the item's first call and ends just after `score_tool_call` (or the pick's scoring) returns.
  - **Calls inside the span.** The calls are sequential and all count. For the generation method that is one HTTP request and the scorer. For the pick method it is the `/apply-template` and `/tokenize` requests, all K + 1 `llama-score` calls (the native scorer, over its stdin/stdout pipe), the argument request whenever the pick chose a tool (call or no-call item), and the scoring. Untimed work (process start, warm-up, the R08 and /28 passes, the check run) is outside every span.
  - **Schedule:** two sessions, numbered s = 1 then s = 2 (session 1 runs first). Each session starts fresh `llama-server` and `llama-score` processes per arm. Seed `20261213`. Session s uses `random.Random(20261213 + s)`. It draws the arm order, then shuffles the 200 items into 10 blocks of 20. For each block it draws the method order (generation or pick first) and runs all 20 items by one method, then by the other.
  - **Warm-up:** before each arm's blocks, one request per method on the first item of `evals/calibration/tool_calling.jsonl` (sha256 `8febab49…7fea7c`), untimed and unscored *(writer pick)*.
  - **Quiet machine:** one timing-sensitive job at a time. Nothing else heavy runs. The load average is recorded at each block start.
  - **Shared drift (limitation).** The ratio interval treats the 200 per-item ln r as independent. It does not model drift shared by the items of a block or a session, such as thermal state or background load. The design limits that drift's effect on r: both methods run in every block, in a seeded random order, and r averages the two sessions. It is not otherwise corrected. Reported beside the endpoint, descriptive only: the median ln r per block and session, the geometric-mean ratio per session, and the load averages.
  - **Accuracy endpoints use session 1.** Session 2 must give the same outputs (byte-equal output text) and picks for every item, method and arm.
  - **Session mismatch (owner decision 4).** Any difference stops the run. It is reported by item ID, method, arm and count. No Q8 result is used until the cause is found and a re-run is pre-registered.
  - **Failures stop the run** *(writer pick)*. Every failure below stops the run before the next request, with no retry and no item dropped. Stopped results are handled as under owner decision 4: reported, not used, and re-run only after a new pre-registration.
    - **HTTP:** an HTTP error, a non-200 status, a connection failure, or a timeout. The timeout is serve.py's, as implemented: `urlopen(..., timeout=REQUEST_TIMEOUT_S)` with 900 s (`src/origami/tiers/serve.py` l.28, l.105). That is a socket timeout per blocking connect or read in one `urlopen` call, not a wall-clock deadline for the whole request. No extra deadline is added.
    - **HTTP 200 with a bad body (response contract).** A body that is not JSON, or that breaks the contract below, stops the run. A field marked optional may be absent or `null`; anything else must have the type given.
      - **Chat request:**
        - `choices`: a non-empty list. `choices[0]` is an object, `choices[0].message` an object, and `choices[0].finish_reason` a string.
        - `message.content`: a string or `null`.
        - `message.reasoning_content` (optional): a string.
        - `message.tool_calls` (optional): a list. Each element is an object with `function` an object; `function.name` is a string; `function.arguments` is a string or an object.
        - `usage.prompt_tokens`: an integer ≥ 1. `usage.completion_tokens`: an integer ≥ 0.
        - `timings.prompt_ms` and `timings.predicted_ms`: finite numbers ≥ 0.
      - **Other endpoints:** `/apply-template` must return `prompt` as a string; `/tokenize` must return `tokens` as a list of integers.
      - **Check run and R08:** `__verbose` must be an object with `prompt` a string, `tokens_evaluated` an integer and `generation_settings` an object.
    - **Not a failure: the model's output** (scored per the scoring rules). Content text that does not parse as a tool call, or a `function.arguments` string that is not valid JSON, is a model outcome. serve.py's `tool_calls_to_text` keeps such arguments as the raw string, and `score_tool_call` scores it wrong. An output cut at the token limit (`finish_reason` "length") is scored as it is.
      - The line is drawn this way: (a) a well-formed response whose generated text or arguments fail to parse is scored wrong; (b) a response that breaks the contract above stops the run.
    - **No error record is ever scored.** serve.py's `generate` (`src/origami/tiers/serve.py`) turns an `HTTPError` into an item record with `error` and empty output, and reads optional fields with defaults. Q8 code must not use `generate` for any Q8 request. It calls `Server.chat` directly, with the body from `request_body` plus the method's changes.
      - Any exception from that call stops the run, `HTTPError` and `URLError` / timeout included.
      - The raw response is checked against the contract before `with_thinking` and `tool_calls_to_text` build the scored text.
      - A record with an `error` key is never written. `tests/test_q8.py` covers these rules.
    - **`llama-score`:** a reply that is not JSON, has `error`, or lacks `logprob` / `n`. Also a `logprob` that is not finite or is > 0, an `n` that differs from the continuation length, no reply within 900 s (a wall-clock deadline per call, set by the Q8 client), or a process that exits. A no-call score of log(1 − p) = −∞ (when `logprob` is exactly 0) is a valid score, not a failure.
    - **Memory sampling (R08 extra-RAM passes):** a psutil error, a sampled process that has exited, an exception in the sampler thread, or zero samples in a pass.
    - **Server load:** a server that does not start (exits, or `/health` is not 200 within serve.py's `STARTUP_TIMEOUT_S` = 600 s, l.27) or fails a request (any HTTP rule above, including overload or busy replies). Load that only gets heavier, with a higher load average or slower but valid replies, is not a failure: it is reported (load average per block), with no threshold.
  - **Missing or invalid times.** Every item needs a time for both methods, both arms and both sessions: 200 × 2 × 2 × 2. A missing time, or one that is not finite or is ≤ 0, stops the run and is handled as above. No imputation.
- **Grammar and prompt check before session 1** *(writer pick; gate replaced in the second amendment)*. Code reading shows that b13151 builds the lazy tool grammar with `tool_choice` auto. A separate, untimed, unscored check run confirms it from each request's own response, not from the server log. The first amendment's gate (the `launching slot` debug log) is withdrawn: in b13151 that line is printed (`tools/server/server-context.cpp` l.2014) before the new task is put in the slot (l.2095), and the slot JSON uses `task ? task : task_prev` (l.852). So it shows the previous task, or lacks the keys.
  - **Evidence tied to the current request** (b13151 source):
    - A request field `verbose` (`tools/server/server-schema.cpp` l.19) sets the task's `params.verbose`. The chat route passes unknown body keys through to these params (`tools/server/server-common.cpp` l.1796–1803).
    - `send_final_response` builds the response from `slot.task`, the task of this request (`tools/server/server-context.cpp` l.2400). It copies `prompt` as `slot.task->tokens.detokenize(ctx, true)` (l.2422), `n_prompt_tokens` as `slot.task->n_tokens()` (l.2427), `verbose` (l.2435) and `generation_params = slot.task->params` (l.2458).
    - The chat-completion response then carries `__verbose` (`tools/server/server-task.cpp` l.444–445). It holds `tokens_evaluated`, `generation_settings` = `task_params::to_json()` with `only_metrics` false, and `prompt` (l.341–343). `generation_settings` holds `grammar`, `grammar_lazy` and `grammar_triggers` (l.131–133).
    - These params are the ones after the chat session's grammar is applied (`task.apply_chat_session`, `tools/server/server-context.cpp` l.5375, before the task is queued).
  - **Server.** Per arm, a server with the serve.py settings (no `--verbose`). The check requests are the scored request bodies plus `"verbose": true` and `max_tokens` 1. Neither field changes the template render or the grammar build, which happen before sampling.
  - **Requests (coverage).** Per item, for the 200 eval v2 items and the 28 /28 items: (a) the generation request with all offered tools; (b) one argument-stage request for **each** offered tool. The request body depends only on the item, the offered tool set and the fixed settings, and the pick can only choose an offered tool. So (a) and (b) include every **scored generation and R16 request body**: the baseline request and every argument-stage request the pick can lead to, including those after a wrong pick or on a no-call item. Checking every possible body of that kind covers the ones that actually occur.
  - **Out of scope here.** The calibration warm-up requests are untimed and unscored, and no result depends on them, so they are not gated. The R08 requests are gated separately (below), because the retry carries the first output and a user turn and so is a body this pre-run set does not contain.
  - **Match.** Every response must have `__verbose.generation_settings` with `grammar` a non-empty string, `grammar_lazy` true and `grammar_triggers` a non-empty list. The trigger values are recorded.
  - **Prompt.** For request (a), `__verbose.tokens_evaluated` and `__verbose.prompt` give "Prompt checks" (ii).
  - **Stop.** A missing `__verbose`, a missing field, a failed match or a failed prompt check stops the run and goes to the owner before any scored request. `verbose` and `max_tokens` 1 are used only in this run.
- **R08, a control (no verdict).** Run in session 1, after the timing blocks, on both arms, items in ID order, with `llama-score` stopped.
  - **Validator checks**, against the item's offered tools in `evals/tools_v2.json` (`evals/tools.json` for the /28 set): V1 the output parses (`parse_tool_calls` not None); V2 at most one call; V3 the call's name is one of the offered tools; V4 every `required` key is present; V5 no key outside `properties`; V6 each value's JSON type matches `type` (`integer` excludes booleans and floats); V7 a value with `enum` is in it. A parsed no-call output passes, so a missed call is not detected.
  - **Retry:** limit **1**, only when a check fails. The retry request is the same request plus the first output as the assistant turn and one fixed user turn: "The previous reply failed these checks: <check ids and argument key names>. Reply again with at most one valid tool call." The retry output is final.
  - **R08 grammar gate (on the actual requests).** R08 runs outside the timing blocks. Every R08 request carries `"verbose": true`: the plain pass, the first attempt and the retry, on eval v2 and /28. Every response must pass the same "Match" check as the pre-run gate (`__verbose.generation_settings` with `grammar` non-empty, `grammar_lazy` true, `grammar_triggers` non-empty). A failure stops the run.
    - **Why this is enough:** it checks the grammar on each request that actually produced an R08 output, retries included, so no R08 body goes unchecked.
    - **Memory:** both extra-RAM passes run with `verbose` on, so the extra-RAM figure is a descriptive peak-RSS difference between two verbose-enabled paths. `verbose` adds response bytes that differ between the passes (the retry has a longer history), so its own memory cost may enter that difference; no claim is made that it cancels out.
  - **Time notation (owner decision 3):** no normalization. The scorer is unchanged, so "6:30" against an expected "06:30" counts wrong. The schema has no pattern or format keyword, so such a value is schema-valid and does not trigger a retry.
    - **Notation-only mismatch**, counted per arm and method (generation, pick argument stage, R08 final output). It is counted only on call items whose output has the expected tool name (`name_ok`), since arguments are compared only then.
      - **Unit: one argument.** An argument counts when it is a top-level key of the expected arguments whose expected and actual values are both strings and fail `value_match`. Each value, as a whole string, must fully match `[0-9]{1,2}:[0-9]{2}`, and the two must become equal once a one-digit hour is left-padded with "0" (H:MM → HH:MM). A time inside longer free text (a substring) is not counted.
      - **Other errors:** items with other argument errors are not excluded; each argument is judged on its own.
      - **Composite values:** strings inside expected lists or objects are not examined *(writer pick)*.
    - **Reported** separately, descriptive, with no verdict: the number of such arguments, the number of items with at least one, and their item IDs.
  - **Reported:** repaired items (first output not `exact`, final output `exact`), by ID and count; the exact-match change with its paired Newcombe interval; extra RAM.
  - **Extra RAM:** two passes over the 200 items in the same session, first plain generation and then validator plus retry. Extra RAM = the R08 pass's peak RSS minus the plain pass's peak RSS.
    - **Peak RSS** is the maximum over time of the summed concurrent samples, not the sum of the two per-process peaks. One sampler thread in the client reads, on the same 10 ms tick, the client's own RSS and the `llama-server` process's RSS (psutil), adds them, and keeps the largest sum.
    - Each process's own peak (client `PeakSampler`, `src/origami/memory.py`; server psutil maximum) and the client `max_rss_bytes` are recorded beside it, descriptive.
- **The /28 set:** session 1 only, after R08, both arms, both methods and the R08 control, in ID order. Reported beside the eval v2 results, with no verdict.
- **Step 0 (after this commit and a codex PASS, before any new model run).** Compute the missed-call split from the saved records only:
  - eval v2: BF16 `results/qr/qwen3-0.6b/bf16_own_records.jsonl`; E01 `results/e01_tiers/qwen3-0.6b/own_records.jsonl`;
  - /28 (torch harness): `results/ffn/eval_outputs/orig.jsonl` and `results/ffn/eval_outputs/gguf-qwen3-0.6b-q4_k_m.jsonl`.
  - Per file: sha256; on call items, `decision_ok` false split into no call, more than one call and parse failure; name given a call; exact given the right name; no-call items right. The result is descriptive and changes no rule above.
- **Code to build after the codex PASS** (named here, not written):
  - `src/origami/q8/pick.py`: R16 picker (prompt render and token check, candidate ids, `llama-score` passes, argmax, argument request).
  - `src/origami/q8/validate.py`: R08 validator V1–V7 and the retry.
  - `src/origami/q8/timing.py`: seeded block schedule, per-item wall timing, load average.
  - `src/origami/q8/report.py`: conditional rates, step 0 split, paired intervals, ratio interval, verdicts.
  - `scripts/q8_run.py`, with stages `step0`, `grammar-check`, `session 1`, `session 2` and `stats`.
  - Tests in `tests/test_q8.py`. Records go to `results/q8/`.
  - `serve.py`, `scoring.py`, `paired.py` and `llama_score.cpp` are used unchanged.
- **Queue:** Q8 runs before Q7 (owner pick 9, as in "The queue stays: arm I, Q5, Q8, then Q7"). The backlog row's old condition "after Q6 / Q7 if they run" still applies for Q6 and is already met: Q6 ran on 2026-12-12 (verdict Untested; "Q6 results"). Its Q7 part is replaced by owner pick 9, and Q7 is now parked ("Q7 not run"). The backlog row states both.
- **Not run.** Nothing here is built, computed or run before codex verifies this pre-registration.

**Q8 results (2026-12-13; run as registered in "Q8 pre-registration" at 84faab1, no deviation; verdict: R16 FAIL on E00 and FAIL on E01; R08 is a control, no verdict).** Failed hypothesis: picking the tool by K + 1 prefill scoring (R16) is slower than generation on this setup (1.38× on E00, 1.85× on E01), not 5× faster, and it also loses accuracy: every discordant pair favours generation (10–0 on E00, 16–0 on E01).
- **Run:** 2026-12-13 12:27:35–12:57:53 JST (30 min 18 s), HEAD 84faab1, llama.cpp b13151. The stages ran in the registered order (step0, grammar-check, session 1, session 2, stats), each exit 0; no stop marker. The grammar and prompt check passed 228 items per arm. Session 2 gave the same outputs and picks as session 1 for every item, method and arm (400/400 per arm), so there was no session mismatch. Codex re-computed every figure below from the saved records and the pins: PASS-WITH-NOTES (report kept outside the repo).
- **Records:** `results/q8/`, kept local and not committed. The session records and the R08 records hold eval v2 prompt text that the model echoed (18 items on E00 and 24 on E01 per file), so they are git-ignored with the other private per-item records.
- **Step 0** (saved records only; more than one call and parse failure were 0 in all four rows):

  | Set / arm | No call / call items | Name given one call | Exact given the right name | No-call items right |
  |---|---|---|---|---|
  | eval v2 / E00 | 94 / 170 | 76 / 76 | 58 / 76 | 30 / 30 |
  | eval v2 / E01 | 135 / 170 | 35 / 35 | 24 / 35 | 30 / 30 |
  | /28 / E00 | 8 / 24 | 16 / 16 | 13 / 16 | 4 / 4 |
  | /28 / E01 | 18 / 24 | 6 / 6 | 6 / 6 | 4 / 4 |

  Every miss is a missing call. When the model calls, it names the right tool.
- **R16 endpoints** (d = rate(generation) − rate(pick), paired Newcombe 95 %, exact McNemar p, margin 5 pp; time ratio = pick / generation, bar 0.2):

  | Arm | Endpoint | Generation | Pick | d [95 % CI] or ratio [95 % CI] | p | Endpoint verdict |
  |---|---|---|---|---|---|---|
  | E00 | name (170) | 76 (0.447) | 66 (0.388) | 0.058824 [0.021662, 0.095600] | 0.001953125 | INCONCLUSIVE |
  | E00 | decision (200) | 106 (0.530) | 96 (0.480) | 0.050000 [0.018328, 0.081240] | 0.001953125 | INCONCLUSIVE |
  | E00 | wall time (200) | | | 1.375094 [1.274056, 1.484145] | | FAIL |
  | E01 | name (170) | 35 (0.206) | 19 (0.112) | 0.094118 [0.0495692423, 0.143976] | 0.0000305176 | INCONCLUSIVE |
  | E01 | decision (200) | 65 (0.325) | 49 (0.245) | 0.080000 [0.041184, 0.119826] | 0.0000305176 | INCONCLUSIVE |
  | E01 | wall time (200) | | | 1.850815 [1.730916, 1.979019] | | FAIL |

  - **Arm verdicts:** E00 **FAIL**, E01 **FAIL** (a time FAIL decides each arm). The E01 name lower bound, 0.0495692423, is just under 5 pp, so that endpoint is INCONCLUSIVE, not FAIL.
  - **Discordant pairs:** generation right and pick wrong 10, the reverse 0 on E00; 16 and 0 on E01 (the same on name and decision).
  - **Reported only:** no-call accuracy 30/30 for both methods on both arms (d = 0, [−0.113513, 0.113513], p = 1). Tool exact: E00 88/200 generation vs 75/200 pick; E01 54/200 vs 42/200.
  - **Session ratios:** E00 1.3733 (session 1) and 1.3769 (session 2); E01 1.8606 and 1.8413.
- **Load during the run.** Load averages were about 4–5 throughout. Over the 40 blocks: 1 min 3.70–5.46, 5 min 4.35–4.83, 15 min 4.45–4.63. The load came from background macOS daemons and a VM. No other llama-server, build or test job ran. The registration records load with no limit (see "Quiet machine" and "Shared drift" above). Both sessions gave similar ratios. The lower bounds are 6.37× (E00) and 8.65× (E01) the 0.2 bar. So there is no evidence that the load could flip the verdict. Codex could not tie the load to the daemons and the VM independently. A quiet-machine re-run was not done.
- **R08, a control** (no verdict; eval v2, 200 items per arm):
  - **Validator:** 200/200 first outputs passed V1–V7 on both arms, so there were 0 retries and 0 repairs.
  - **Exact:** E00 88/200 and E01 54/200, both plain and with R08; exact change 0 (E00 [−0.009967, 0.009967], E01 [−0.013014, 0.013014]).
  - **No effect on this set:** the validator never triggers, because the failures are missing calls, not malformed ones.
  - **Extra RAM** is the peak-RSS difference between two verbose-enabled paths, not a validator cost:

    | Arm | Plain path (B) | R08 path (B) | Difference (B) |
    |---|---|---|---|
    | E00 | 4,326,342,656 | 4,763,222,016 | 436,879,360 |
    | E01 | 3,315,253,248 | 3,731,963,904 | 416,710,656 |

- **/28** (session 1; reported, no verdict):

  | Arm | Name gen / pick (24) | Decision gen / pick (28) | Tool exact gen / pick (28) | R08: V1–V7 pass, retries, exact first → final |
  |---|---|---|---|---|
  | E00 | 16 / 15 | 20 / 19 | 17 / 14 | 28/28, 0, 17 → 17 |
  | E01 | 7 / 6 | 11 / 10 | 10 / 7 | 28/28, 0, 10 → 10 |

- **Backlog:** R16 is dropped (failed kill test); R08 is measured, with no verdict and no effect on this set (`research-backlog.md`).

**Test B** (Astra, conditional, inside R11 as the LS recovery control; ≤ 3 h). Runs only when R11 has a deployable candidate with a reproducible tool deficit ≥ 10 pp on development data.
- Existing local data only. Primary: tool-call exact match. Frozen: selected neurons, ridge, precision, tokenizer, calibration tokens, decode settings. Arms: matched E00, the frozen slice, the slice + one LS refit; no LoRA. ≥ 50 held-out tool prompts + 40 WikiText windows.
- **PASS:** the held-out slice also has a positive tool gap, LS closes ≥ half of it, and paired mean NLL is not higher than without LS. **FAIL:** otherwise. No qualifying deficit, no compatible artifact or no time: stop without a recovery claim.

### Owner decision 2 (2026-12-11): Gate 1 size reference, own-eval floors, R11

Decision record. Prospective only: no past verdict, no existing margin and no item on the ended list changes. Phase 1, E01 and the E01-per-tier step (Q0) keep their recorded rules and verdicts.
- **Fable P7, decided:** the Gate 1 size reference ("smaller than anything that exists") is **the smallest existing quantization of the model that passes Gate 2** under the prospective procedure. "Existing" means a stock llama.cpp quantization type, so it is found by search (QR below), not built. E01 Q4_K_M stays in every report as the size/runtime comparator, with its Gate 2 FAIL shown. If Q1(a) confirms the duplicated vocabulary matrix, the QR files get the same tied-vocabulary fix as Q2.
- **Astra's own-eval floors, decided:** owner-approved absolute floors per category (conversation, extraction, tool calls), plus a paired non-inferiority margin of **5 pp** per category against the original, with ≥ 200 items per category, enlarged if the paired bounds still overlap the margin. The floor **values** went to the owner as a proposal first; the owner approved the rule and the values are **frozen** (2026-12-11; see "Frozen own-eval floors" below).
- **Timeline (floors):** the derivation rule and the proposed values use only the original model's saved Phase 0 results on the same items Phase 1 used. Interim eval v2 scores of Q4_K_M files from Q0 were visible to the writer in the run monitor before the proposal was written; they were not used. Going forward, the final floors are re-derived mechanically by the pre-registered rule from the original's eval v2 baseline (no discretion), and the owner freezes them before any QR candidate is scored. Done 2026-12-11: the rule was applied to the eval v2 baseline and the floors are frozen (below) before any QR candidate was scored.
- **R11:** the carried-over "recover ≥ half of the drop" is replaced (pre-registration below).

**QR. Reference quant search** (Fable P7 as decided; after Q0 / Q1, and after Q2 when Q2 runs, because QR reuses its fix; one heavy job at a time).
- Model: Qwen3-0.6B. Source: the BF16 GGUF already used by E01. Tool: stock `llama-quantize` of the same llama.cpp build (b13151), no importance matrix.
- Candidates, in file-size order, starting at **Q4_K_M**: **Q4_K_M, Q5_K_S, Q5_K_M, Q6_K, Q8_0**. Q4_K_M is scored under the new procedure like the others. E01's Phase 1 Gate 2 FAIL stays recorded as a past verdict; it is not a new-procedure result.
- **Floors first:** no QR candidate is scored before the owner freezes the own-eval floors (frozen 2026-12-11, below). Until then only non-candidate work runs (the original's eval v2 baseline, building the files). While QR waits, the queue moves on to the next item, so the one-heavy-job order is kept.
- Each candidate is scored against BF16 on the same items under the prospective procedure: stage A screen, then stage B confirm; per-window NLL for PPL; own eval per the own-eval procedure below.
- Order of stopping: **stop at the first candidate with a confirmed PASS of Gate 2.** The size reference is the smallest candidate with a confirmed PASS.
- A stage A FAIL or a FAIL moves to the next candidate.
- **INCONCLUSIVE:** not a PASS. Record it with its point scores and move to the next candidate. When a larger candidate PASSes, any smaller INCONCLUSIVE candidate is listed separately as "unresolved, may be smaller" and is not treated as a PASS. No sample is enlarged for it unless the owner asks.
- If no candidate has a confirmed PASS, record "no PASS confirmed among the searched candidates" (with each one's verdict) and report to the owner (Fable P7's alternative). Run no further candidates.
- **Tied vocabulary:** if Q1(a) confirms that `token_embd` and `output` hold the same matrix, every QR candidate is built the Q2 way (E01-R step 0: check the two BF16 tensors are byte-identical, write the GGUF without `output.weight`, load with the Q2 loader change). The stock-layout Q4_K_M (the E01 file) is then also scored under the new procedure and reported beside the tied one. If Q2's arm T does not load and generate, QR uses the stock layout and records why.
- Reported per candidate: file bytes, stage A / B results, own-eval rates, and the verdict.
- Stage B public set: the full task, with BF16 re-scored the same way on the same runtime (owner decision 2026-12-11, "Stage B public set").

**Own-eval procedure** (Astra, decided 2026-12-11; applies to every test pre-registered from this commit on).
- Items: eval v2, 200 items per category, already built (91e231e; local items, disjoint from the Phase 1 eval and the calibration sets). Metrics as in Gate 2: conversation pass, extraction exact, tool exact (all 200 tool items, including the 30 no-call items).
- Reference: the original model in BF16 on the same items and decode settings.
- Per category, on exact counts: the drop d = rate(original) − rate(candidate), exact McNemar p and a paired 95 % interval (Newcombe's score interval for paired proportions).
- **PASS (category):** upper bound of d ≤ 5 pp **and** the candidate's rate ≥ the category's absolute floor.
- **FAIL (category):** lower bound of d > 5 pp, **or** the candidate's rate < the floor.
- **INCONCLUSIVE (category):** otherwise. Enlarge that category by **+100 items per step, cap 500**, re-scoring both models on the added items. Still INCONCLUSIVE at the cap: the verdict is INCONCLUSIVE.
- Own eval PASSes only when all three categories PASS. Any category FAIL is an own-eval FAIL.
- **Absolute floors: frozen 2026-12-11** (next block). The earlier proposed values (35 / 70 / 55, from the 25 / 25 / 28 Phase 1 items) were an illustration of the rule only and are superseded.

**Frozen own-eval floors (2026-12-11).** Owner approval, verbatim: "floor = the original's eval v2 rate − 5 pp, rounded down to a multiple of 5 pp, applied per category. Proceed as registered: 1. Measure the BF16 eval v2 baseline. 2. Derive the floors mechanically and freeze them in a docs commit, before any QR candidate is scored. 3. Then run QR in the queue, one heavy job at a time."
- Baseline: the original Qwen3-0.6B, BF16 GGUF (sha256 `b3314af7…51cf6bac`, 1,509,347,264 bytes), eval v2, plain arm (no decode penalty), llama.cpp b13151, the E01 tier settings. Conversation comes from Q0 (E19 plain arm). Q0 did not score the original on extraction or tool calls, so those ran as **QR step 0** (the original only, no candidate). All three categories: n = 200, errors = 0.

  | category (metric) | original k/n | rate | rate − 5 pp | frozen floor | source of k/n |
  |---|---|---|---|---|---|
  | conversation (pass) | 78/200 | 39.0 % | 34.0 % | **30 %** | `results/e01_tiers/qwen3-0.6b/e19_bf16_none.json` (+ `_records.jsonl`) |
  | extraction (exact) | 135/200 | 67.5 % | 62.5 % | **60 %** | `results/qr/qwen3-0.6b/bf16_own.json` (+ `bf16_own_records.jsonl`) |
  | tool calls (exact, all 200 items) | 88/200 | 44.0 % | 39.0 % | **35 %** | `results/qr/qwen3-0.6b/bf16_own.json` (+ `bf16_own_records.jsonl`) |

- Rounding is down to a multiple of 5 pp, applied mechanically; no discretion was used.
- **No QR candidate has been scored** when these floors are frozen. QR step 0 scored only the original.
- **No later edit may change these floors.** A different floor needs a new owner decision and a new pre-registration, and it applies only to tests pre-registered after it.
- Floor check from the freeze on: the frozen floors above. Verdicts recorded before the freeze keep the floor check they used.
- **Items past 200** need new items. Their source is an open owner question (see `success-criteria.md`). No new external data, paid service or scope change is used before the owner answers.

**R11 pre-registration** (replaces the backlog's carried-over value).
- Source: Fable §7, R11: "Restate on PPL (×1.092 → ≤ ×1.045) and the paired public mean. Add a plain-quant control at equal bytes. Gate it on R21's throughput". Astra 1e: "Select the deficit on development data before measuring recovery."
- **Dropped:** "recover ≥ half of the drop". Neither review gives it. It was carried over from the old own-eval rule.
- Subject: the keep-0.5 activation + LS row, 30-min self-distillation LoRA from the original 0.6B (backlog design, unchanged).
- **Precondition (Astra):** a PPL deficit is confirmed on development windows that are disjoint from the scoring windows: the paired per-window 95 % lower bound of the PPL ratio against E00 is above ×1.045. ×1.092 is the saved sweep's observed value that Fable :385 starts from, not a value to reproduce. If the 95 % upper bound of the ratio is ≤ ×1.045, the target is already met before training: stop without a recovery claim. If the lower bound ≤ ×1.045 < the upper bound, neither a deficit nor the target is confirmed: stop, "deficit not confirmed" (INCONCLUSIVE), without a recovery claim.
- **PASS** (all must hold):
  - WikiText-2 PPL ≤ ×1.045 of E00, as the paired per-window upper bound of the ratio (Fable);
  - the paired public-mean drop against E00 PASSes under the prospective procedure (1.0-pt margin, stage A then stage B; stage B public set: the full task, with BF16 re-scored the same way on the same runtime, owner decision 2026-12-11, "Stage B public set");
  - against the plain-quantization control at equal bytes (Fable), the candidate's paired mean NLL is lower (upper bound of NLL(candidate) − NLL(control) < 0), and its public mean is not worse by a FAIL under the 1.0-pt margin;
  - R21: 50M tokens would take ≤ 1 week at the measured tokens/s.
- **FAIL:** any of the above FAILs under the procedure. For the control that means the lower bound of NLL(candidate) − NLL(control) is above 0 ("no recovery advantage"). Also FAIL: R21 > 1 week.
- **INCONCLUSIVE:** otherwise, per the procedure. That includes an interval of NLL(candidate) − NLL(control) that crosses 0.
- Thresholds that are the writer's concretization, not reviewer-given numbers: the 1.0-pt public-mean margin (taken from Gate 2), the "< 0" / "> 0" NLL bounds against the control, and the ×1.045 lower-bound test in the precondition. Fable gives ×1.045 as the PPL target only.
- Own eval is reported under the own-eval procedure. It is not an R11 endpoint; any gate claim still needs Gate 2.
- Conflict between the reviews: none in substance. Fable sets the endpoints and the control; Astra adds the development-data precondition. This rule uses both.

## R18 kill test (Cross-Compute Self-Distillation)

**R18 kill test pre-registration (2026-12-13; written and committed before any counting code runs on the real records).** Analysis only: no model run, no server, no timing job. Rule, from the backlog row R18 (unchanged): "From existing outputs: count own-eval items where the original is right and the keep-0.5 row is wrong. **Pass:** ≥ 15 % of items, enough teacher signal. **Fail:** fewer." Row named 2026-12-11: keep-0.5 activation + LS, the R11 student. Fable's counts (6/78 = 7.7 % on that row, 16/78 = 20.5 % on the keep-0.5 activation slice) were never re-checked and are not used as inputs.
- **Records** (committed Phase 1 per-item own-eval outputs, 78 items each, last changed in `d07df5e`; one file per row, no other candidate file exists for either row):

  | Role | File | sha256 |
  |---|---|---|
  | teacher: the original (E00, `orig`) | `results/ffn/eval_outputs/orig.jsonl` | `a8d9170bcf7e1f1dd9edc39d90ab7b8fad7ecbdde48c430ff6f9c5d9c2f25030` |
  | student: keep-0.5 activation + LS (E03, `ffn:activation:ls:0.5`, the R11 student; Q5 arm B) | `results/ffn/eval_outputs/ffn-activation-ls-0.5.jsonl` | `d6bcfba850acd955410d4647bc0629d10de5a79c59acf52e5106380836ee7643` |
  | descriptive only: keep-0.5 activation slice, no LS (E02, `ffn:activation:none:0.5`; Q5 arm A) | `results/ffn/eval_outputs/ffn-activation-none-0.5.jsonl` | `bf9817827a802f9ac61002fb954cc899b98edb541b6e506bb4b742e33fdfa635` |

  The script checks each sha256 before counting and stops on a mismatch.
- **Correctness per item:** the rule already registered for the 78-item own eval (Q5 addendum; `armi.own_count`): an item is right when `score.pass` is true for a conversation item and `score.exact` is true for an extraction or tool-calling item. It reproduces T 36, E01 33, arm A 35, arm B 49 and the original 47 in `tests/test_armi_q5.py`. Those per-row totals are already known; the per-item cross count below has not been computed by this writer.
- **Pairing:** by item `id`. Each file must hold exactly the 78 distinct ids, the same set in both files, with the same category per id; otherwise the script stops.
- **Count:** n = items with the original right **and** the student wrong. Reported with the item ids.
- **Primary (verdict):** n / 78. **PASS** if n / 78 ≥ 15 %, i.e. n ≥ 12 (12/78 = 15.38 %, 11/78 = 14.10 %). **FAIL** otherwise.
- **Descriptive (no verdict):** n / (items the original gets right; 47 under the rule above). If this share lands on the other side of 15 % from the primary, it is recorded and flagged for the owner; the verdict does not change.
- **Descriptive (no verdict):** the same count with the keep-0.5 activation slice (no LS) as the student, n / 78, and the count for items the original gets right and **either** keep-0.5 activation row gets wrong. Reported to compare with Fable's 16/78 only; neither is part of the verdict.
- **Also reported:** the reverse count (student right, original wrong), as context for the size of the disagreement.
- **Code:** `src/origami/r18.py` (counting, written after this commit) and `tests/test_r18.py` (synthetic records only). The real records are read only after this entry is committed.
- **Outcome handling:** FAIL drops R18 in `research-backlog.md` as a failed kill test, with the result cited. PASS is recorded only; moving R18 from kill-test-first to active is the owner's call.

**R18 kill test results (2026-12-13; run as registered in "R18 kill test pre-registration" at c91fb52, no deviation; verdict: FAIL).** Failed hypothesis. The hypothesis that the original Qwen3-0.6B gives enough teacher signal over its keep-0.5 activation + LS row (≥ 15 % of the 78 own-eval items where the original is right and the student wrong) was not supported: 6/78 = 7.69 %. This rules out R18 only for this student row and this own eval, not distillation in general.
- **Run:** `python -m origami.r18` (`src/origami/r18.py`, tests in `tests/test_r18.py`, synthetic records only). All three sha256 pins matched; ids, item sets and categories matched across the files. Analysis of committed records only; no model, server or timing job ran.
- **Primary** (teacher E00 `orig`, student `ffn:activation:ls:0.5`):

  | Measure | Value |
  |---|---|
  | n = original right and student wrong | **6**: conversation 4, extraction 1, tool calling 1 |
  | n / 78 (verdict) | **7.69 %** < 15 % (PASS needed n ≥ 12) → **FAIL** |
  | n / items the original gets right (descriptive) | 6 / 47 = 12.77 %, also < 15 %: same side as the primary, so nothing is flagged |
  | reverse: student right and original wrong (context) | 8 |
  | own totals (rule check) | original 47/78, student 49/78, as in `tests/test_armi_q5.py` |

- **Descriptive, no verdict** (keep-0.5 activation slice without LS, `ffn:activation:none:0.5`): n = 16 (16/78 = 20.51 %; 16/47 = 34.04 %): conversation 8, extraction 2, tool calling 6; reverse 4. The items the original gets right and either keep-0.5 activation row gets wrong are the same 16 (the 6 primary items are a subset). The script prints only which side of 15 % this row falls on (`descriptive_threshold_side`); it is not a verdict.
- **Fable's counts:** both reproduce. 6/78 on the R11 student and 16/78 on the keep-0.5 activation slice (the no-LS row).
- **Reading:** the LS refit already closes most of the slice's per-item gap (16 → 6), and the student is right on more items than the original (49 vs 47). On this eval there is little left for the original to teach the R11 student item by item.
- **Backlog:** R18 is dropped (failed kill test), with this result cited (`research-backlog.md`). R11's own pre-registration is not changed by this result.

## R25 kill test, step 0 (Adaptive Branching Looped Intelligence)

**R25 step 0 pre-registration (2026-12-13; written and committed before any counting code runs on the real records).** Analysis only: no model run, no server, no download, no timing or memory job. Rule, from the backlog row R25 (unchanged): "**Step 0** (10 min, no model run): in the Phase 0 per-item outputs, count the failed tool-calling and extraction items that are unparseable or schema-invalid." "**Fail at step 0:** < 20 % of the failures are detectable by a validator."
- **Hypothesis:** enough of the original model's tool-calling and extraction failures are visible to an answer-free validator (≥ 20 %) for a validator-filtered N = 4 vote (step 1) to have something to filter. If fewer are visible, a validator filter can change little and R25's narrow version fails before any model run.
- **Records:** the Phase 0 own-eval (v1) per-item outputs of the original Qwen3-0.6B (`61e8b13`), one file per device/dtype row; eval v2 is not used.

  | Role | File | sha256 |
  |---|---|---|
  | **primary (verdict)**: Phase 0 cpu/fp32 | `results/eval_outputs/cpu-fp32.jsonl` | `a8d9170bcf7e1f1dd9edc39d90ab7b8fad7ecbdde48c430ff6f9c5d9c2f25030` |
  | descriptive only: Phase 0 cpu/bf16 | `results/eval_outputs/cpu-bf16.jsonl` | `e23d2afcc3b2d1d4c4d415ad8020b2fe14fc5356fc5a21c66f64ffefc591f701` |
  | descriptive only: Phase 0 mps/bf16 | `results/eval_outputs/mps-bf16.jsonl` | `5e97c780cd141f6d7ae75b2b064c820fb3ac50560b7e71847a9b3d8d61d141df` |
  | item schemas: extraction keys | `evals/eval/extraction.jsonl` | `6f88cfb263bb1eefd247722f201205aa49edd2d1e5b7d993e534bdf4ee40797c` |
  | item schemas: offered tools per item | `evals/eval/tool_calling.jsonl` | `a8bdcba956b32f1bea02ee112aad8d4d323b579b9f817474f8bcc527317f07f0` |
  | item schemas: tool parameter schemas | `evals/tools.json` | `6e94c5fc8cc6fab2ff4834409339a39f525cbd5b219d71d1915a4957c2ace13f` |

  The script checks every sha256 before counting and stops on a mismatch. **Why cpu/fp32 is primary:** it is the full-precision Phase 0 row, and its file is byte-identical (same sha256) to the FFN-sweep `orig` file `results/ffn/eval_outputs/orig.jsonl` used by R18 and by the original's 47/78 own count. So Phase 0 and the FFN-sweep `orig` cannot disagree here; the bf16 rows are reported to show whether the count depends on the Phase 0 row.
- **Population:** the 53 extraction (25) and tool-calling (28) items. An item **failed** under the scorer's existing rule: `score.exact` is false (extraction `exact`, tool `exact`), as in `armi.own_count` and `r18.right`. The published Phase 0 totals (`results/baseline.md`: extraction 76.0 %, tool 60.7 % on cpu/fp32) imply 6 + 11 = 17 failures; the script recounts them from the records and uses its own count.
- **Validator (primary; decided from the item schemas above, before any output is read).** It sees only the output and the item's schema, never the expected answer. An output is **validator-detectable** if any check fails.
  - *Tool calling:* R08's V1–V7 (`src/origami/q8/validate.py`, reused unchanged; registered in "Q8 pre-registration") against the item's offered tools from `evals/tools.json`: V1 the output parses (`parse_tool_calls` not None); V2 at most one call; V3 the call's name is an offered tool; V4 every `required` key present; V5 no key outside `properties`; V6 each value's JSON type matches `type`; V7 a value with `enum` is in it. A parsed output with no call passes: a missed call, or a call where none is expected, is **not** detectable without the answer.
  - *Extraction* (the item's `schema` is a list of keys with free-text descriptions; the system prompt asks for one JSON object with exactly those keys and null for missing values): X1 a JSON object parses (the scorer's `parse_json_object`); X2 every schema key is present; X3 no key outside the schema; X4 every value is a JSON string, number or null (a boolean, array or object fails).
- **Validator (extended; descriptive, no verdict).** The primary checks plus format hints written in the schema descriptions. Extraction: a description containing `整数` needs an integer (not boolean) or null; `数値` a number or null; `YYYY-MM-DD` a string matching `[0-9]{4}-[0-9]{2}-[0-9]{2}` or null; `HH:MM` a string matching `[0-9]{1,2}:[0-9]{2}` or null; `文字列` a string or null. Tools: `get_weather.date` is `today`, `tomorrow` or `YYYY-MM-DD`; `add_calendar_event.date` is `YYYY-MM-DD`; `set_alarm.time` and `add_calendar_event.time` are `HH:MM` as above; `convert_currency.from_currency` and `.to_currency` match `[A-Z]{3}`. Checked only on values present in a parsed output.
- **Count:** f = failed items (both categories pooled); d = failed items whose output the primary validator flags. Reported with item ids in each bucket: failed and detectable, failed and not detectable, per category, with the failing check names.
- **Verdict (primary only), compared on exact counts:** **step 0 passes** if d / f ≥ 20 %, i.e. 5d ≥ f (with f = 17, d ≥ 4: 4/17 = 23.5 %, 3/17 = 17.6 %). **R25 FAIL** if 5d < f. If f = 0 there is nothing to filter and R25 fails.
- **Descriptive (no verdict):** (a) the same count with the extended validator; (b) the same count on the cpu/bf16 and mps/bf16 rows; (c) false flags: items the original gets right whose output the validator flags (a filter would reject a right answer); (d) among undetected tool failures, how many are a missed call (parsed, no call, a call expected). If (a) or (b) lands on the other side of 20 % from the primary, it is flagged for the owner; the verdict does not change.
- **Code:** `src/origami/r25.py` (counting, written after this commit) and `tests/test_r25.py` (synthetic records only). The real records are read only after this entry is committed.
- **Outcome handling:** FAIL drops R25 in `research-backlog.md` as a failed kill test, with the result cited. Step 0 pass sets R25 to "step 0 passed; step 1 pending" and **does not start step 1**: step 1 (≈ 3 h of model runs: N = 1 greedy vs N = 4 with the validator filter and vote, plus stock Qwen3-1.7B Q4_K_M) is a separate task.

**R25 step 0 results (2026-12-13; run as registered in "R25 step 0 pre-registration" at 60efdae, no deviation; verdict: FAIL).** Failed hypothesis. The hypothesis that enough of the original Qwen3-0.6B's tool-calling and extraction failures are visible to an answer-free validator (≥ 20 %) was not supported: **0 of 17** failures are validator-detectable (0 %). Every failed output passes the registered output + schema validator (V1–V7 + X1–X4); the failures are wrong values, wrong arguments and missed calls, which that validator does not flag. Step 1 was not run. This rules out R25's narrow version (validator-filtered N = 4 vote) only for this model and this own eval (v1), not branching in general.
- **Run:** `python -m origami.r25` (`src/origami/r25.py` at d5cbbc4, tests in `tests/test_r25.py`, synthetic records only). All six sha256 pins matched; the 53 extraction and tool ids matched the schema files. Analysis of committed records only; no model, server or timing job ran.
- **Primary** (Phase 0 cpu/fp32; validator V1–V7 + X1–X4):

  | Measure | Value |
  |---|---|
  | f = failed items (`score.exact` false) | **17**: extraction 6, tool calling 11 (matches `results/baseline.md`) |
  | d = failed and validator-detectable | **0** (extraction 0, tool calling 0) |
  | d / f (verdict) | **0 %** < 20 % (5d = 0 < f = 17; a pass needed d ≥ 4) → **FAIL** |
  | failed, not detectable: extraction | **6** (all parse with the schema keys; 1–2 of 3 values wrong) |
  | failed, not detectable: tool, missed call (parsed, no call, a call expected) | **8** |
  | failed, not detectable: tool, valid call with wrong arguments | **3** |
  | false flags (right items the validator rejects) | 0 |

- **Descriptive, no verdict:**
  - Extended validator (adds the description format hints), cpu/fp32: 1 of 17 (5.9 %), an extraction item (a time value that does not match `HH:MM`). False flags 0. Same side of 20 % as the primary, so nothing is flagged.
  - Phase 0 cpu/bf16 and mps/bf16 with the primary validator: the same set of 17 failed items, 0 detectable, false flags 0. Same side of 20 %.
  - Comparison with R08 (`experiment-log.md`, "Q8 results": 200/200 first outputs passed V1–V7): here too V1–V7 flag no tool output. The tool failures are not all missed calls: 8 missed calls and 3 valid calls with wrong argument values, plus the 6 extraction value errors.
  - Sensitivity, stricter parse (descriptive, no verdict; the registered verdict is unchanged): a reading that applies a raw JSON parser to the whole response, with no Markdown fence allowed (the extraction prompt asks for one JSON object only), flags 6/17 (35.3 %), all 6 extraction failures. It also rejects 15 correct extraction items, because 21 of the 25 extraction outputs are a single JSON object wrapped in a fence. So it detects the wrapping, not the wrong values, and is not evidence for a useful filter.
- **Reading:** on the 17 failures in the saved greedy outputs, the registered output + schema validator flagged none; what goes wrong there is content (wrong value, wrong argument) or the call/no-call decision. By the pre-registered rule R25 stopped at step 0, and N = 4 (temperature 0.7) was not measured, so nothing is known about how the validator would behave on sampled branches. This does not rule out branching in general.
- **Backlog:** R25 is dropped (failed kill test, step 0), with this result cited (`research-backlog.md`). Step 1 is not queued.

## R05 kill test (Progressive Neural Codec: entropy-coded GGUF)

**R05 kill test pre-registration (2026-12-13; written and committed before any compression or timing run).** No model quality run, no download. Rule, from the backlog row R05 (verbatim): kill test "Entropy-code (zstd -19) the Q4_K_M GGUF; measure size and the added cold-load time." "**Pass:** ≥ 10 % smaller with ≤ 1 s added load on M4, *and* cold start is a measured problem in E01-per-tier. **Fail:** otherwise."
- **Hypothesis:** a general entropy coder (zstd -19) shrinks the stock Q4_K_M GGUF by ≥ 10 % at a load-time cost of ≤ 1 s on the M4, and that cost buys something because cold start is a measured problem. If any part fails, R05 fails.
- **Input:** the E01 stock Q4_K_M of Qwen3-0.6B, `artifacts/e01/qwen3-0.6b-q4_k_m.gguf` (not committed; recorded in `results/e01_tiers/qwen3-0.6b/files.json`), **484,219,840 B**, sha256 `5a66c1be5dc3196aa33dc1bed397aaee85042362d46298bc56ec7c2c4c1e3f75`. The script checks size and sha256 before any step and stops on a mismatch.
- **Tools:** zstd CLI v1.5.7 (Homebrew); llama.cpp `b13151` (D18), the repo's existing build, `llama-bench`.
- **Clause A, size (verdict).** Command: `zstd -19 -T1` (one worker, so the ratio does not depend on the thread count). zst = compressed bytes. **A passes** if the file is ≥ 10 % smaller, compared on exact integers: 10 × zst ≤ 9 × 484,219,840. Round trip: `zstd -d` of the output must give back the pinned sha256, or the run stops. **Descriptive, no verdict:** `zstd -19 --long=27 -T1` (128 MiB window), same size and round-trip check.
- **Clause B, added load time on the M4 (verdict).** llama.cpp loads a GGUF by mmap and cannot read a zstd stream, so the compressed path is: decompress to a file on the same disk, then load it. Streaming into llama.cpp is not possible without code changes and is not tested.
  - Path A (plain): `llama-bench -m <q4.gguf> -p 0 -n 1 -r 1 --no-warmup -ngl 99 -o json`, wall time of the process (load + Metal init + one token).
  - Path B (compressed): `zstd -d -T1 -f <q4.gguf.zst> -o <scratch.gguf>` then the same `llama-bench` on the scratch file, wall time of both processes. The scratch file is deleted after each repeat (not timed).
  - **Cold vs warm.** `purge` exists but is not permitted without root on this machine ("Unable to purge disk buffers: Operation not permitted"), and no sudo is available, so a cold page cache cannot be made. **All timings are warm page cache**: each input file is read once in full before timing, and cold load is **not measured**. Expected relation, not measured: from cold, path A must also read the 484 MB file from disk while path B reads only the smaller `.zst` and then loads a freshly written (cached) file, so the cold added time should be about the warm added time minus the disk read time of the saved bytes, i.e. not larger. This is a reasoned expectation; the clause is decided on the warm measurement and labelled warm.
  - Repeats: one untimed run of each path, then 11 timed pairs; the order alternates (pair 1 A then B, pair 2 B then A, ...). Added_i = B_i − A_i. **Added load = median of the 11 paired differences. B passes** if added ≤ 1.000 s.
  - Noise: the min–max and interquartile range of the paired differences are reported. If 1.000 s lies inside the min–max of the differences, the result is flagged "near the line" for the owner; the verdict does not change.
  - Descriptive, no verdict: decompress-only time to `/dev/null` (`zstd -d -c -T1 > /dev/null`), median of the same 11 repeats.
  - Load gate: `uptime` and the top CPU processes are recorded before timing. The timing waits for the repo's existing quiet-machine gate (`origami.quiet.wait_until_quiet`, sample window 5 s, recheck every 60 s, give up after 2 h); the size part (clause A) may run before that. If the gate gives up, the timing runs anyway with the load recorded and is marked "under load". The background monitor (`origami.quiet`, every 5 s) runs during timing and its summary (max load average, busiest other processes) is reported.
- **Clause C, "cold start is a measured problem in E01-per-tier" (verdict).** Decided from what E01-per-tier recorded (`results/e01_tiers/`, "E01 per RAM tier and E19"). Its pre-registered metrics are file bytes, peak memory, `llama-bench` prompt/decode speed, own eval, public tasks, PPL and loops. **No load or cold-start time was pre-registered or recorded**; `tiers.json`, `tiers.md` and the per-model JSON files have no load-time field. The only load trace is an incidental llama-server log line ("model loaded"), from a warm process and not a registered metric. So cold start was **not measured** in E01-per-tier and cannot be "a measured problem" there: **clause C is unmet**. No threshold is added here. By the registered rule ("Fail: otherwise"), **R05 fails on clause C whatever clauses A and B show.** A and B are still measured and reported per clause, so a later owner decision (e.g. to measure cold start on a target device) starts from known numbers.
- **Outputs:** `results/r05/r05.json` (sizes, sha256s, per-run times, load records; small). The `.zst` and scratch files live under the git-ignored `.cache/r05/` and are deleted after measuring; only sizes and hashes are kept. Disk gate before each heavy step: ≥ 10 GiB free on the external disk and on the internal disk, or stop.
- **Code:** `src/origami/r05.py` (runner and verdict, written after this commit) and `tests/test_r05.py` (pure functions and synthetic inputs only).
- **Outcome handling:** FAIL drops R05 in `research-backlog.md` as a failed kill test, with the per-clause result cited. A pass would be recorded only.

**R05 kill test results (2026-12-13; run 21:07–21:10 JST with `python -m origami.r05`, code later committed as 4461c36; record `results/r05/r05.json`).** Input check passed (484,219,840 B, pinned sha256). zstd v1.5.7. Both round trips gave back the pinned sha256. The `.zst` files and scratch copies were deleted after measuring; only sizes and hashes are kept.

| Clause | Registered rule | Measured | Verdict |
|---|---|---|---|
| A, size | 10 × zst ≤ 9 × 484,219,840 (≥ 10 % smaller) | `zstd -19 -T1`: **468,834,264 B**, ratio 0.96823 (3.18 % smaller, 15,385,576 B saved); 10 × zst = 4,688,342,640 > 4,357,978,560 | **FAIL** |
| B, added load (warm page cache) | median of 11 paired B − A ≤ 1.000 s | **0.516 s** (min–max 0.466–0.569 s, IQR 0.473–0.534 s; not near the line) | PASS (warm only) |
| C, cold start a measured problem in E01-per-tier | E01-per-tier recorded no load or cold-start time (pre-registration) | no independent load-time metric; whether cold start is a problem was not evaluated (correction below) | **FAIL** |

**Verdict: FAIL** (A and C). The hypothesis was not supported: zstd -19 removes only 3.2 % of the Q4_K_M file, far below the 10 % bar. This is consistent with packed 4-bit blocks leaving little byte-level redundancy, but the run does not test that explanation.

- Size details. Compression took 65.7 s. Descriptive `zstd -19 --long=27 -T1`: 468,892,385 B (ratio 0.96835, 3.17 % smaller), 58,121 B *larger* than without long-range matching, 93.6 s. sha256 of the primary output `2e821bb2…782d`, of the descriptive one `b6ac0cb7…2c1e` (full values in the record).
- Per-run times, s, in pair order (pairs 1, 3, … ran A first; pairs 2, 4, … ran B first):
  - A (plain `llama-bench`): 0.193, 0.162, 0.163, 0.256, 0.172, 0.174, 0.165, 0.159, 0.160, 0.201, 0.166; median 0.166.
  - B (decompress to disk + `llama-bench`): 0.717, 0.718, 0.685, 0.722, 0.642, 0.640, 0.640, 0.675, 0.703, 0.769, 0.668; median 0.685.
  - B − A: 0.524, 0.556, 0.521, 0.466, 0.470, 0.467, 0.475, 0.516, 0.543, 0.569, 0.502; **median 0.516**.
  - Descriptive decompress-only to `/dev/null`: 0.388, 0.393, 0.404, 0.381, 0.395, 0.435, 0.454, 0.400, 0.385, 0.390, 0.401; median 0.395. The disk write was not timed on its own; the paired difference also includes a second process start, model load, Metal init and one generated token, so the remainder is not attributed to any one part.
- Machine load, from the saved record. At 21:10, before timing: load averages 5.74 / 4.30 / 3.74 (10 cores), top processes `mds_stores` 91 %, `mds` 47 %, node 37 %, four `mdworker_shared` 14–17 % (Spotlight; what it was indexing was not recorded). The quiet gate counts the Spotlight processes as system processes and passed after one 5 s check (no heavy job). The background monitor took only 2 samples during the ≈ 10 s timing: max 1-minute load 5.62, busiest non-excluded processes `workerd` 16.9 % (another project's dev server), Chrome 12.8 %, the VM 11.3 %. The timing was not marked "under load". All 11 paired differences lie 0.4315–0.5345 s below the 1 s line. There was no control run under another load condition, so the effect of this load on clause B is not measured.
- Limits, as registered. Clause B is **warm page cache only**: `purge` is not permitted without root, so cold load was not measured. Streaming into llama.cpp was not tested. B's pass does not rescue R05, since A and C fail on their own.
- Scope: on this one file (the stock Q4_K_M GGUF of Qwen3-0.6B), the registered `zstd -19 -T1`, and the reference `--long=27`, did not reach 10 % smaller. Other entropy coders, other settings, other files and other representations (bases plus diffs, staged precision) were not tested.
- Correction to the pre-registration's clause C wording (the pre-registration text above is kept verbatim). It says the only load trace is one "model loaded" log line. In fact 14 E01-per-tier logs contain both the start ("loading model") and end ("model loaded") lines, and the page-cache state cannot be told from them. The registered conclusion stands: E01-per-tier has no independent load-time metric, and whether cold start is a problem was not evaluated, so clause C stays FAIL under the registered rule.

## R14 kill test (Adaptive Looped Intelligence)

**Public tree note:** the R14 per-window result files (`results/r14/r14.json`, `results/r14/skip.json`) are not public (R14 の窓別結果ファイルは非公開). The paths named in the R14 sections below refer to the private research tree; this log reports only their aggregates.

**R14 kill test pre-registration (2026-12-14; written and committed before any R14 number is computed).** One WikiText-2 PPL evaluation of a modified pretrained model. No training, no timing measurement. Rule, from the backlog row R14 (verbatim): kill test "Tie layer 13 to layer 12's weights (one pair looped) in pretrained Qwen3-0.6B, no training." "**Pass:** PPL ≤ 1.25×. **Fail:** worse, which means retrofitting loops needs training beyond budget."
- **Hypothesis:** in pretrained Qwen3-0.6B, running layer 12's block a second time in place of layer 13 (the simplest one-pair loop) costs at most 1.25× in WikiText-2 PPL without any training. If it costs more, retrofitting loops into this model needs training beyond the kill-test budget.
- **Model:** `Qwen/Qwen3-0.6B` at `c1899de289a04d12100db370d81485cdf75e47ca` (D1), transformers 5.27.0 + torch 2.15.0, `attn_implementation="sdpa"` (D2), loaded by the repo's `modeling.load("cpu", "fp32")`: **cpu/fp32**, as the Phase 1 score stage (D15, D23). 28 decoder layers, 0-based; layers 12 and 13 are adjacent.
- **Modification (primary, verdict): all block weights tied.** Every parameter of decoder layer 13 is replaced by the same tensor object as layer 12's parameter of the same name: `self_attn.q_proj.weight`, `self_attn.k_proj.weight`, `self_attn.v_proj.weight`, `self_attn.o_proj.weight`, `self_attn.q_norm.weight`, `self_attn.k_norm.weight`, `mlp.gate_proj.weight`, `mlp.up_proj.weight`, `mlp.down_proj.weight`, `input_layernorm.weight`, `post_attention_layernorm.weight` (11 tensors; the block has no biases). Layer 13's own weights are dropped and unused. Nothing else changes: layer 13 keeps its position in the stack (its input is layer 12's output, so the block runs twice in a row), its own KV-cache slot (`layer_idx` 13), and the model-level rotary embedding, final norm and tied embedding/LM head are untouched. The code checks after tying that every layer-13 parameter is the same object as the layer-12 one (`is`, same storage pointer) and that the model's unique parameter count fell by exactly one block.
- **Descriptive variant (no verdict): norms not tied.** Tying the four RMSNorm scale vectors (`input_layernorm`, `post_attention_layernorm`, `self_attn.q_norm`, `self_attn.k_norm`; 2 × 1,024 + 2 × 128 = 2,304 values) is a real choice, since a loop could keep a cheap per-iteration norm. Variant: the 7 projection matrices are tied as above and layer 13 keeps its own 4 norm vectors. Reported beside the primary, from a fresh model load. If it lands on the other side of 1.25× from the primary, that is recorded and flagged for the owner; the verdict does not change.
- **PPL procedure:** WikiText-2 as registered (D16, `docs/success-criteria.md`; Phase 1 profile D23): `Salesforce/wikitext` `wikitext-2-raw-v1` test at the pinned revision and file sha256, documents joined with `"\n\n"`, tokenized once without special tokens, context 2048, stride 2048, full windows only, the **first 40 windows**, 2,047 scored tokens each, **81,880 scored tokens**, fp32 log-softmax. The repo's `origami.public.wikitext` code computes it; the only change is an option to also return the per-window summed NLL (success-criteria.md, "Prospective procedure", item 4), so the totals are computed by the same loop as before.
- **Baseline:** the committed Phase 1 original row under exactly this procedure, `results/ffn/rows/orig.score.json` (sha256 `465174e3bbdee2e07b052673c304b7a29a89aff1e7c108002220ec21da781fc4`, last changed in `d07df5e`; profile cpu/fp32, 40 windows): `n_scored` 81,880, `total_nll` 243,411.19482421875, **PPL_original = 19.54617498534184**. It is the only committed cpu/fp32 HF-model result for these 40 windows; the other 40-window originals in the repo are llama.cpp GGUF runs (e.g. `results/qr/qwen3-0.6b/bf16/stageB/ppl.json`, BF16, PPL 19.5497), a different runtime, and are not used. That file holds no per-window NLL, so **the original is re-run once in the same process, before the tied model**, only to get the per-window NLLs for the paired interval. Reproduction check: the re-run's `total_nll` must equal the committed value to within a relative 1e-6 (H6: runs are bit-reproducible). If it does not, the run stops with no verdict and the mismatch is reported to the owner.
- **Verdict (primary only):** ratio = PPL_tied / PPL_original, with PPL_original the committed 19.54617498534184 (equivalently exp((total_nll_tied − 243,411.19482421875) / 81,880)). **PASS** if ratio ≤ 1.25 (point estimate). **FAIL** otherwise.
- **Paired interval (descriptive, no verdict):** per window w, d_w = mean token NLL of the tied model − mean token NLL of the re-run original (each window's NLL / 2,047), over the 40 windows; mean ± 1.96 × sd / √40 (`origami.paired.window_interval`), reported in nats and as a PPL ratio exp(·). If that ratio interval contains 1.25, it is recorded and flagged for the owner; the verdict does not change.
- **Also reported:** PPL_tied and both totals, the re-run original's PPL, the descriptive variant's PPL, ratio and interval, wall time of each PPL pass and of the whole run, peak RSS (`getrusage`) and lifetime peak phys_footprint of the process (which loads the model twice), unique parameter counts before and after tying.
- **Machine check (not a timing gate):** before the model loads, the runner stops if another ORIGAMI memory- or timing-sensitive job is running (llama-server, llama-bench, llama-perplexity, or another Python process running `origami`, `lm_eval` or a `scripts/` runner). Disk gate before the run: ≥ 10 GiB free on the external and the internal disk.
- **Outputs:** `results/r14/r14.json` (totals, per-window NLLs for the three passes, verdict, wall times, memory, environment). Small; no model files are written.
- **Code:** `src/origami/r14.py` (tie + runner + verdict, written after this commit) and `tests/test_r14.py` (tiny synthetic Qwen3 config only). The real model is run only after this entry is committed.
- **Outcome handling:** FAIL drops R14 in `research-backlog.md` as a failed kill test, with the result cited, and is recorded as a failed hypothesis. R19's row says it is also killed if R14 and R17 both fail; R17 has not run, so an R14 FAIL alone does not kill R19. PASS is recorded only; moving R14 from kill-test-first to active is the owner's call.

**R14 kill test results (2026-12-14; run 00:26–00:32 JST with `python -m origami.r14` at e3e858f, as registered in "R14 kill test pre-registration" at eef9a6f, no deviation; record `results/r14/r14.json`; verdict: PASS).** The hypothesis was supported on this test: with every block weight of layer 13 tied to layer 12 and no training, WikiText-2 PPL rose from 19.546 to 22.720, a ratio of **1.162 ≤ 1.25**.
- **Checks:** the baseline file matched its pinned sha256. The original's re-run gave `total_nll` 243,411.19482421875, bit-identical to the committed value (PPL 19.546175), so the reproduction check passed. After tying, all 11 layer-13 tensors were layer 12's objects, and the unique parameter count fell by exactly one block (596,049,920 → 580,318,976, −15,730,944). The machine check found no other ORIGAMI job; both disks had ≥ 10 GiB free.
- **Primary** (all block weights tied, 40 windows, 81,880 scored tokens, cpu/fp32):

  | Measure | Value |
  |---|---|
  | PPL_original (committed, `results/ffn/rows/orig.score.json`) | 19.54617 |
  | PPL_tied | **22.71954** (`total_nll` 255,729.705078125) |
  | ratio PPL_tied / PPL_original (verdict) | **1.16235** ≤ 1.25 → **PASS** |
  | paired 95 % interval, mean token NLL change (40 windows) | +0.1504 nats, [0.1433, 0.1576] (sd 0.0231) |
  | as a PPL ratio | **[1.1540, 1.1707]**; does not contain 1.25, so nothing is flagged |

- **Descriptive variant, no verdict** (7 projection matrices tied, layer 13 keeps its own 4 norm vectors; unique parameters 580,321,280): PPL **196.34**, ratio **10.045**, paired interval [2.202, 2.412] nats = ratio [9.05, 11.15]. This is on the **other side of 1.25** from the primary and is **flagged for the owner**; the verdict does not change. On this test, layer 12's projections with layer 13's own norm scales are far worse than layer 12's whole block. Why was not investigated.
- **Run cost:** wall time per 40-window PPL pass 116.8 s (original), 117.9 s (tied), 116.1 s (variant); whole process 357.7 s (360.1 s under `/usr/bin/time`), including two model loads. Peak RSS 6,402,146,304 B (6.0 GiB), lifetime peak phys_footprint 6,582,294,432 B (6.1 GiB), for the whole process (two fp32 loads, three passes); not a per-model memory measurement. This was not a timing run and no quiet-machine gate was used.
- **Environment:** as in Phase 1 (Python 3.12.13, torch 2.15.0, transformers 5.27.0, 4 torch threads, Apple M4). The record's `git.dirty` is true because of untracked result files left out on purpose; the tracked code was at e3e858f.
- **Scope:** one pair (layers 12 → 13), one model, one PPL profile (the first 40 windows), no own-eval or public-task check. A PASS here says only that one retrofitted loop step costs ≤ 1.25× PPL without training. It does not show that more loop steps, other layer pairs, a per-input loop count (the R14 idea), or task quality hold up, and 1.16× PPL is far outside Gate 2's 1.05×. Layer 13 still runs (the block is executed twice); unique parameters drop by 15,730,944 (2.6 %), so the fp32 weight storage of layers 12 and 13 goes from 125,847,552 B to 62,923,776 B. Per-model peak memory and speed effects were not evaluated (the peaks above cover the whole process, and each pass ran once).
- **What is checked where:** the unit test (`tests/test_r14.py`, a tiny synthetic Qwen3) proves that tying makes the target layer use the source layer's tensors (same objects, same storage) and that the unique parameter count falls by exactly one block; on the real model the runner checks tensor identity and only recorded the before/after counts above, whose difference equals one block.
- **Backlog:** R14 is recorded as "kill test passed" (`research-backlog.md`); it stays kill-test-first. Moving it to active is the owner's call. R19's "also killed if R14 and R17 both fail" cannot trigger now, since R14 passed.

**R14 erratum (2026-12-14, after the independent verification of 9d5984a; no number re-scored, `results/r14/r14.json` unchanged).** `results/r14/r14.json` stores `descriptive_norms_untied.verdict = "FAIL"` (line 832), because the runner at e3e858f reused the primary comparison for the descriptive control. That field is **not a verdict**: the pre-registration says the norms-untied variant gets "no verdict", and only its numbers and `other_side_of_bar` (true: its ratio 10.045 is on the other side of 1.25 from the primary) count. The runner now stores the control without a `verdict` field (`origami.r14.describe`). The "Scope" bullet of the results entry was also corrected: it had said the tie "saves no memory or time by itself on this runtime", which the run did not measure.

## Gate 2 per-task multiple-comparison correction (owner decision 2026-12-14)

**Pre-registration (2026-12-14; written and committed before any Gate 2 verdict uses it).** Owner pick, verbatim: 「補正を入れる (Recommended)」, on the question "Gate 2 の課題ごとの判定に、多重比較の補正（「有意に 2 点を超えて下がったときだけ不合格」）を入れるか（これから先だけ）" (post-mortem synthesis, `dev-loop/origami/reviews/phase1-postmortem.md`, §6 item 1). Source of the proposal: Gemini's post-mortem (`reviews/postmortem/postmortem-gemini-neon.md`, "Proposed Gate 2 Revision"): "no single task has a statistically significant drop beyond `2.0 pp` (… or Holm-Bonferroni corrected across the 6 tasks …)". No model runs for this entry; no result file is re-scored.

- **Rule being corrected (quoted).** Gate 2 (`success-criteria.md`): "Public set, per task | no single task drops by > **2.0 pts**". Prospective procedure, items 2–3: "The per-task rule applies at stage B only, and only on tasks whose paired 95 % half-width is below the 2.0-pt per-task margin"; "**FAIL:** any lower bound is above its margin. A per-task lower bound counts only on tasks that qualify for the per-task rule (stage B, half-width below 2.0 pts); on other tasks it is a flag." Today each task's FAIL test is the lower bound of its own nominal paired 95 % interval, `drop − 1.96 · SE > 2.0 pts` (`origami.paired.lower_bound_above`): a one-sided test at 2.5 % per task, with no control across the six.
- **(a) Correction: Holm-Bonferroni step-down** over the per-task FAIL tests of one verdict, family-wise error **α = 0.025 one-sided**, which is the repo's family α 0.05 stated in its two-sided 95 % interval convention. Why Holm: it is the method the post-mortem names; it controls the family-wise error under any dependence (needed here, see (d)); it is uniformly more powerful than plain Bonferroni; it needs only one p-value per task, which the existing paired statistic gives. Why 0.025 one-sided rather than 0.05 one-sided: with one task (m = 1) Holm then reduces exactly to the current rule (lower bound of the 95 % interval), and at no step is a task easier to FAIL than now (the last step is the current 2.5 %). A one-sided 0.05 family would make the last step easier to FAIL than the current rule; the owner asked only to stop false FAILs, not to loosen anything.
- **(b) Hypotheses per task t** (the drop δ_t = accuracy(original) − accuracy(candidate) on the same items, in points; margin 2.0 pts = 1/50 as a fraction): **H0_t: δ_t ≤ 2.0** (the task meets "no single task drops by > 2.0 pts") vs **H1_t: δ_t > 2.0** (the task drops by more than 2.0 pts). Statistic: the existing paired one, Z_t = (drop_t − 1/50) / SE_t, with drop_t and SE_t² = `exact_drop_variance` (ddof 1) of `origami.paired`; one-sided p_t = 1 − Φ(Z_t). If SE_t = 0, p_t = 0 when drop_t > 1/50, else 1.
- **Holm procedure.** Order the six p-values ascending, p_(1) ≤ … ≤ p_(6) (ties in any order; the outcome does not depend on it). For k = 1, 2, …: reject H0_(k) if p_(k) < α / (m − k + 1) (strict, matching the code's strict `Z > z`); stop at the first k that is not rejected, and every later task is not rejected. Equivalently, reject at step k when Z_(k) > z_k, the (1 − α/(m − k + 1)) normal quantile. Boundaries are compared on exact values, as item 1 of the procedure requires (squared form, `gap > 0 and gap² > z_k² · var`, with z_k enclosed rationally, as `lower_bound_above` does for 1.96).
- **(c) Adjusted bounds for the current m = 6 public tasks** (ARC-Easy, ARC-Challenge, HellaSwag, PIQA, WinoGrande, JMMLU), α = 0.025 one-sided:

  | Holm step k | per-test level α / (6 − k + 1) | one-sided critical z_k | equivalent two-sided interval |
  |---|---|---|---|
  | 1 (smallest p) | 0.025 / 6 = 0.0041667 | 2.6383 | 99.1667 % |
  | 2 | 0.025 / 5 = 0.0050000 | 2.5758 | 99.0000 % |
  | 3 | 0.025 / 4 = 0.0062500 | 2.4977 | 98.7500 % |
  | 4 | 0.025 / 3 = 0.0083333 | 2.3940 | 98.3333 % |
  | 5 | 0.025 / 2 = 0.0125000 | 2.2414 | 97.5000 % |
  | 6 (largest p) | 0.025 / 1 = 0.0250000 | 1.9600 | 95.0000 % |

  So the strictest step needs drop_t − 2.638 · SE_t > 2.0 pts, against drop_t − 1.960 · SE_t > 2.0 pts today. Why it matters: with all six tasks exactly at the 2.0-pt margin, the current rule's chance of at least one false per-task FAIL is up to 6 × 0.025 = 0.15 (Bonferroni bound, any dependence), or 1 − 0.975⁶ = 0.141 if the six were independent; Holm caps it at 0.025 under any dependence. (The post-mortem's 65 % / 79 % figures were for the old point-estimate rule, which the 2026-12-11 procedure already replaced.)
- **(d) Dependence.** The six tests share one candidate and one original, so they are not independent (a model-wide degradation moves them together). Holm assumes nothing about the dependence between the tests; no independence or positive-dependence assumption is made. Within a task, the paired z statistic keeps the procedure's existing normal approximation of the mean per-item difference; that is unchanged.
- **(e) Family.** One family = the six public-task per-task tests of **one candidate in one stage-B verdict against the original**. m = 6 always, fixed before data: a task that does not qualify for the per-task rule (half-width ≥ 2.0 pts) still counts in m and in the ordering; if Holm rejects it, it is a **flag**, not a FAIL, as today, and the step-down continues past it. Not in the family: the public six-task mean, WikiText-2 PPL, the own-eval categories (each keeps its nominal 95 % test; multiplicity across endpoints stays an open owner question, `success-criteria.md`), other candidates (each verdict is its own family), and stage A (where the per-task rule does not apply).
- **Per-task outcomes after the correction.** Ranking and verdict are separate. All six tasks stay in the Holm ranking (m = 6). The overall verdict uses only the tasks that qualify today (stage B, paired 95 % half-width below 2.0 pts), exactly as the current stage-B code does (`scripts/qr_stageb_stats.py`: a non-qualifying task gets no per-task verdict and is left out of the combined endpoints). **This keeps the current PASS rule unchanged:** a qualifying task PASSes when the upper bound of its nominal 95 % interval is ≤ 2.0 pts, and a non-qualifying task neither PASSes nor blocks a PASS. No margin or bound changes, and PASS gets no correction (it is already an intersection-union test over the qualifying tasks at level 2.5 %). **FAIL**: H0_t rejected by Holm and the task qualifies. **Flag**: H0_t rejected by Holm and the task does not qualify; the flag is reported and does not enter the overall verdict. **INCONCLUSIVE** (qualifying tasks only): otherwise; a task whose nominal 95 % lower bound is above 2.0 pts but is not rejected by Holm is INCONCLUSIVE and is reported with its nominal bound, its p_t and its Holm step, so the change stays visible.
- **Reporting.** Each verdict that uses the per-task rule lists, per task: drop, SE, nominal 95 % interval, Z_t, p_t, Holm step and critical z, and the outcome; and states "Holm, α = 0.025 one-sided, m = 6".
- **(f) Forward-only.** It applies to every Gate 2 per-task decision computed after this commit. **No finished verdict is re-scored** and no result file is re-run or rewritten: Phase 1 (H10–H15 and its Gate 2 FAIL), E01 and E01-per-tier, Q2, QR candidates 1–6, the QR noise check and option C, Q3 (R01), Q4, arm I, Q5, Q6, Q8, R05, R14, R18 and R25 keep their recorded verdicts and the rules they were scored under. No margin changes (mean ≤ 1.0 pt, per task ≤ 2.0 pts, PPL ≤ 1.05×, own-eval floors and the 5 pp margin).
- **Code.** None in this commit. The Holm step is added to `origami.paired` with tests, in a later commit, before the first verdict that applies the per-task rule; until then no verdict uses it.

## LS standalone line closed (owner decision 2026-12-14)

**Decision record (2026-12-14; no model run, no result file re-scored).** Owner pick, verbatim: 「単独は閉じてR11に回す (Recommended)」, on the question "Q5（LS-1）と Q6（test A）が判定不能のまま。LS を単独の研究として閉じ、R11 の初期化としてだけ残すか" (post-mortem synthesis, `dev-loop/origami/reviews/phase1-postmortem.md`, §6 item 2; all three post-mortem reviewers lean to "R11", §5 item 3). Forward-only: every recorded verdict stands as recorded.

- **Q5 (Fable's LS-1): INCONCLUSIVE-closed.** Recorded result (bd1e310, `results/q5/q5.json`, run as pre-registered): arm C PPL 20.321, own 44/78. PASS needed own ≥ 45/78; FAIL needed PPL > 20.97 or own < 42/78; so INCONCLUSIVE, and its registered rule already says "record, spend no more". No rerun, no larger mix, no arm D.
- **H11′: INCONCLUSIVE-closed, no verdict.** Q5 was its only test; H11′ is neither supported nor rejected. H11 (Phase 1, "not supported") stays as recorded.
- **Post-mortem 1e, LS (least-squares refit) as a standalone FFN method: closed.** No further standalone LS test is queued.
- **Q6 (Astra's test A): INCONCLUSIVE-closed.** The recorded verdict **Untested** stands (`results/q6/untested.json`: llama.cpp b13151 does not load uneven FFN widths). No rerun, no loader change, no further spend. R03's equal-bytes question stays open with no test queued.
- **What the decision keeps.** LS is kept as **R11's initialisation**. That is all this decision keeps.
- **Pre-existing plan items.** Two earlier plan items also refit LS: R07's personal re-calibration (its backlog kill test calibrates the LS map on one own-eval category), and Astra's test B inside R11 (one LS refit, no LoRA, as the recovery control). The decision above neither ends nor affirms them; R07 and R11 are not ended.
- **Decided 2026-12-14 (forward-only), on "Do R07 and R11 test B keep their LS refit, given the 2026-12-14 decision?".** Owner pick, verbatim: 「Bは残しR07は保留 (Recommended)」. R11's test B keeps its LS refit, only as a recovery control inside R11. R07's LS refit is **parked until R11 reports**; R07's other parts are unchanged and R07 is not ended.
- Backlog rows changed: R11 (area and kill-test rows), R07 (area and kill-test rows), R03, the post-mortem "Ended" table and "Not ended" list, queue rows Q5 and Q6 (`research-backlog.md`).

## Owner decisions on R14 (2026-12-14)

**Decision record (2026-12-14; no model run, no result file re-scored).** Owner picks on the R14 kill test result ("R14 kill test results", erratum included), verbatim:
- **Q-A:** 「次の段階に進める (Recommended)」. R14 becomes **active**. The next step is scoped and pre-registered before anything runs. The caveat stays: the PASS (ratio 1.162 ≤ 1.25) does not cover Gate 2's 1.05×, other layer pairs or models, or task performance.
- **Q-B:** 「注意として記録だけ (Recommended)」. The norms-untied control is recorded as a **caution only**: tying layer 13's 7 projection matrices to layer 12 while layer 13 keeps its own 4 norm vectors gave PPL 196.34, **ratio 10.05, paired 95 % [9.05, 11.15]** (descriptive, no verdict). Its cause is **not investigated**. That analysis (call it (b)) runs only if norm handling matters for the next R14 step.
- Backlog rows changed: R14's area row and its kill-test row (`research-backlog.md`). No other row's state changes.

### R14 next-step scope (proposal, not adopted; owner decides if it changes what passes)

This is a draft, not a pre-registration. Nothing here runs until the owner picks an option and a pre-registration is committed. All costs are estimates from the R14 run on the Mac mini M4: one 40-window cpu/fp32 WikiText-2 pass took 116–118 s, and the R14 process (two fp32 loads, three passes) peaked at 6.0 GiB RSS; a one-load process should peak lower, but that was not measured. Every option uses the R14 profile (Qwen3-0.6B at the pinned revision, cpu/fp32, first 40 windows, 81,880 tokens, per-window NLL saved) and reuses the per-window NLLs already saved in `results/r14/r14.json` for the original (one loop, 28 layers) and the tied model (layer 12 run twice). Below, r = how many times layer 12's block runs in the slot of layers 12–13.

| | 1. Loop vs skip (**recommended**) | 2. Loop count r = 3, 4 | 3. More tied pairs |
|---|---|---|---|
| **Hypothesis** | The second run of layer 12 does real work: the tied model (r = 2) is better than simply deleting layer 13 (r = 1, 27 layers). If not, the R14 PASS says layer 13 is dispensable, not that looping works. | Some inputs gain from more loop iterations, which is what a per-input loop count (R14's idea) needs. | Weight sharing extends beyond one pair: tying layer 2k+1 to 2k for k = 6..9 (13←12, 15←14, 17←16, 19←18) still holds ≤ 1.25×. |
| **Single measurement** | One PPL pass with layer 13 removed (r = 1), paired per window against the saved tied run. | Two PPL passes, layer 12 run r = 3 and r = 4 times (layer 13 replaced, extra copies inserted, each with its own KV-cache slot), paired per window against the saved r = 2 run. | One PPL pass with the 4 pairs tied (whole blocks), paired against the saved original. |
| **Pass bar** | **New:** the paired 95 % upper bound of (NLL_tied − NLL_skip) per token is < 0 (the loop beats the skip). | **New:** the per-window best of r ∈ {2, 3, 4} beats fixed r = 2 by ≥ 2 % PPL (a per-input oracle gain), and r = 3 is better than r = 2 on ≥ 25 % of windows. | **Reuses** R14's 1.25× point-estimate bar, applied to the 4-pair model. |
| **Cost** | ≈ 2 min of compute, one fp32 load (expected ≤ 6 GiB peak; not measured for one load); +2 min if the original is re-run again as a reproduction check. | ≈ 4–5 min (two passes, each about 4–8 % longer than R14's), one load; expected ≤ 6 GiB. | ≈ 2 min, one load; expected ≤ 6 GiB. |
| **Norm handling matters? ((b) triggered?)** | No: layer 13 is removed whole, so no norms are mixed. | No, if each copy is the whole layer-12 block (norms included). Yes, if the owner wants a per-iteration norm variant: that is the 10× case, so (b) would run first. | No, if whole blocks are tied as in R14's primary. |

**Why option 1 is recommended.** It is the cheapest (one pass, about 2 minutes), needs no norm decision, and answers the question that options 2 and 3 depend on: whether the R14 PASS comes from looping or only from layer 13 being nearly redundant. If the skip is as good as the loop (option 1 fails), options 2 and 3 would measure redundancy, not looping, and R14 should be re-scoped before more is spent. If option 1 passes, option 2 is the natural next test of a per-input loop count. None of the three addresses Gate 2's 1.05×, other models, or task performance; the caveat above still applies.

## R14 step 1 pre-registration: loop vs skip (2026-12-14)

**Owner pick (2026-12-14), verbatim:** 「1: 層を消すのと比べる (Recommended)」. This adopts option 1 of "R14 next-step scope" above. This entry is written and committed **before any skip-model number exists**; no skip model has been built on the real weights or run. Code (`src/origami/r14.py`, `tests/test_r14.py`) is committed after this entry.

- **Hypothesis.** The second run of layer 12 does real work: the tied model (layer 13's 11 weight tensors replaced by layer 12's, so layer 12's block runs twice, r = 2) predicts WikiText-2 better than the same model with layer 13 removed (r = 1, 27 layers). If the skip is as good as or better than the loop, the R14 PASS says layer 13 is dispensable, not that looping layer 12 helps.
- **Tied model (reused, not re-run).** The R14 primary: `results/r14/r14.json`, key `"tied"`, produced by `origami.r14` at commit e3e858f. The file is pinned by sha256 `5b45e301d35bb379ffc46945bf751fdc854d7ef95bf13fa92572a99dcf65ede5`; the runner checks the hash before reading and stops if it differs. The file is read only, never rewritten.
- **Skip model (new).** Qwen3-0.6B at the pinned revision, loaded fresh, with decoder layer 13 removed whole: `model.model.layers` becomes the 27 layers 0–12, 14–27 in their original order. Layers 0–12 and 14–27 keep all their own weights and norms; embeddings, final norm and the tied LM head are unchanged; no norm is mixed, so the norms caution (Q-B) does not apply. KV cache and layer indices: the forward pass builds a `DynamicCache` from the config and each attention layer writes to its slot `self_attn.layer_idx`, and the forward loop reads `config.num_hidden_layers` and `config.layer_types[i]` (the attention-mask type per layer). So the runner sets `config.num_hidden_layers = 27`, drops entry 13 from `config.layer_types` (every entry is full attention in this model, so this changes no mask), and renumbers former layers 14–27 to `layer_idx` 13–26, giving 27 contiguous cache slots 0–26 with no empty or shared slot. Rotary positions are computed once per forward from the token positions and do not depend on layer count. The runner checks: 27 layers; `layer_idx` equals 0..26 in order; every remaining parameter is the same tensor as the loaded model's (layers 14–27 are the original layers 14–27); unique parameters drop by exactly one block (596,049,920 → 580,318,976, −15,730,944).
- **Profile (same as R14).** Qwen3-0.6B @ c1899de289a04d12100db370d81485cdf75e47ca, transformers 5.27.0, torch 2.15.0, sdpa, cpu, fp32, `torch.inference_mode`. WikiText-2 raw-v1 test (D16/D23), joined "\n\n", context = stride = 2048, **first 40 windows, 2047 scored tokens each, 81,880 tokens**, per-window NLL saved. Before any load the runner checks no other ORIGAMI job runs (same check as R14) and that installed torch/transformers and the model revision equal those in `r14.json`'s `env`; any difference stops the run with no verdict.
- **Reproduction check (before the skip pass).** In the same process and load, the runner first (1) re-runs the **original** model on all 40 windows and compares every window's NLL with `r14.json` `"original_rerun"`, and (2) ties layer 13 to 12 with R14's `tie_layer` on a fresh load and runs the **tied** model on the first window only, comparing with `r14.json` `"tied"` window 0. Tolerance: each window's |ΔNLL| ≤ 1e-6 × the saved NLL (R14's `REPRO_RTOL`; R14's own original re-run was bit-identical to the committed baseline). Windows must also match on (begin, end, n). **On any mismatch the skip pass does not run**, no statistic or verdict is computed, the mismatch (window, saved, new) is written to the result file, and the owner is told; the reuse of the saved tied run is then invalid and a new pre-registration (re-running the tied model in full) is needed. Cost of the check ≈ 2 min.
- **Statistic and interval (same method as R14).** Per window w (n_w = 2047 tokens), d_w = NLL_tied,w / n_w − NLL_skip,w / n_w, in nats per token; d_w < 0 means the loop beats the skip. Interval: `origami.paired.window_interval(skip_mean_nll, tied_mean_nll)` (it returns cand − orig, here tied − skip): mean of the 40 d_w ± 1.959963984540054 · sd / √40 (sample sd), a paired 95 % normal interval. No other statistic decides.
- **Bar.** Upper bound < 0 → **PASS** (the loop beats the skip). Lower bound > 0 → **FAIL** (the skip beats the loop). Interval contains 0 → **INCONCLUSIVE**. Bar fixed here, not tuned after the run.
- **Also reported (descriptive, no verdict).** Skip PPL; its ratio to the committed original baseline (total NLL 243,411.19482421875 over 81,880 tokens) with the paired 95 % interval vs `"original_rerun"`; the mean ratio exp(mean d_w); unique parameters; pass seconds; peak RSS and footprint. None of these changes the verdict, and the skip ratio is not judged against R14's 1.25×.
- **Outputs.** `results/r14/skip.json` (skip run windows, reproduction-check windows, statistic, verdict, env). `r14.json` is not modified. One process, two fp32 loads (original/skip share one load; the tied check uses a second), expected ≤ 6.5 GiB peak (R14's two-load process: 6.0 GiB RSS), ≈ 4–5 min.
- **What a result claims and does not claim.** It claims only whether running layer 12's block twice in place of layer 13 beats removing layer 13, for Qwen3-0.6B on this 40-window WikiText-2 PPL profile. It does **not** claim Gate 2's 1.05× (neither model is judged against it), anything about other layer pairs, other loop counts, or other models, task performance (no eval_v2 or benchmark), or speed or memory (the tied model still runs 28 blocks; the skip runs 27). R14's caveat stands unchanged.
- **After the result.** Recorded with its verdict whatever it is. PASS: option 2 (loop count r = 3, 4) is the natural next step, to be pre-registered separately. FAIL or INCONCLUSIVE: R14's looping claim is not supported on this profile and the owner decides whether to re-scope R14 before more is spent. The owner decides in every case; no next step runs automatically.

## R14 closed: ended as FAIL (owner decision 2026-12-14)

**Result (R14 step 1, loop vs skip; result commit 9f0c57b, `results/r14/skip.json`; one run as pre-registered in 3380504 with runner 3bd14dc).** 「層13を削除すると元モデルよりPPLが8.22%上昇、層12を2回通すと削除時よりさらに7.40%上昇、繰り返しによる改善は認められなかった」. In numbers: the reproduction check passed (the original's 40 windows bit-identical to `r14.json`, the tied model's window 0 identical), and so did the structure check (28 → 27 layers, `layer_idx` 0..26, unique params 596,049,920 → 580,318,976). Skip PPL 21.154, ratio 1.0822 to the original (descriptive). NLL_tied − NLL_skip per token: mean +0.0714 nats, paired 95 % [+0.0665, +0.0763]. The lower bound is above 0, so the registered verdict is **FAIL**. The tied model is worse than the skip on all 40 windows. The R14 kill test PASS (1.162 ≤ 1.25) therefore reflects that layer 13 can be removed at +8.22 % PPL, not that running layer 12 twice helps.

**Decision.** The owner chose to stop R14 (2026-12-14). Under the owner's closing rule, an independent review first checked whether there is a realistic prospect of improvement. Its verdict: no realistic prospect; the FAIL can be made final. Its reasons: the published weight-sharing and looping results it found used pretraining or large-scale uptraining, which is outside ORIGAMI's budget; within this project's budget (no training beyond budget, local compute only) it found no realistic option that beats removing the layer.

**Effect.** R14 is **ended (FAIL, final)**. Nothing is re-run or re-scored, and no rule or threshold is changed. Options 2 and 3 of "R14 next-step scope" are not pursued. The caveats stay: this covers Qwen3-0.6B, the pair (12, 13), and the 40-window WikiText-2 PPL profile only. It says nothing about Gate 2's 1.05×, other layer pairs or models, or task performance. R19 is unchanged. Its "R14 and R17 both fail" clause also needs R17, which has not run.

## Owner decision: compute location (2026-12-14)

**Compute location.** Owner pick, verbatim: 「学習と品質評価だけ使う」. It narrows the earlier "no paid cloud" rule, forward-only, with these terms (also in `success-criteria.md`, "Compute location (owner decision 2026-12-14)", and `README.md`):
- Allowed: Google Colab, on the owner's existing Google AI Pro plan only. No extra purchases (no extra compute units, no other paid cloud).
- Scope: training/distillation and quality evals (PPL, NLL per byte, benchmarks) only. Speed and memory measurements stay on the Mac mini M4.
- Colab numbers are recorded separately and are never mixed with Mac numbers in the same comparison or table column.
- The owner runs the notebooks in Colab.
- Defaults until the owner says otherwise: `evals/eval_v2` and unpublished code stay on the Mac, never uploaded to Colab or Drive. Colab jobs do not count toward the Mac's "one memory/timing-heavy job at a time" rule.
- A Colab result is pre-registered with the GPU type, the CUDA and torch versions and the determinism settings; its baseline is measured in the same Colab environment.
- Anything outside this still needs the owner: other clouds, purchases, speed or memory on cloud, `eval_v2` off the Mac. DeepSeek still needs the owner's approval.

No finished result is re-scored, and no other threshold or registered rule changes.

## R13 kill test pre-registration (Learnable Architecture, Colab, 2026-12-14)

The first Colab job under "Compute location (owner decision 2026-12-14)". Source: `research-backlog.md`, R13 kill-test row: "L0 / learned gates over FFN neurons in layers 12–15, 2 h of training, vs activation + LS at the same keep, and vs fixed structure + same-budget LoRA. **Pass:** beats both by > 2 SE on PPL. **Fail:** otherwise." Its "2 h of training" is replaced by an equal budget of 4,194,304 training tokens per trained arm (owner decision 2026-12-14; see "R13 pre-run amendment 3: Owner decisions (2026-12-14)" below). This entry fixes everything before any run. Nothing has been run, on the Mac or on Colab. Code: `src/origami/r13/`, notebook `notebooks/r13_colab.ipynb`, CPU tests `tests/test_r13.py`. The model, budget, training, gate, LS, scoring and statistic constants below are in `src/origami/r13/config.py`. The split pins (file sha256s) are in `r13/data.py` and `public/pins.py`; the test-token count and window count are in `config.py`, and the runner refuses a first session whose test split has any other token count; the token counts of train and validation are records read on 2026-12-14, not constants; environment versions are recorded at run time (see "Colab environment record"). A change to any of these after a run starts makes it a different experiment.

- **Model.** Qwen3-0.6B at the pinned revision `c1899de2…`, fp32 weights and compute, eager attention.
- **Where and keep.** Layers 12–15, the same as all of Phase 1. Keep 0.5, so k = 1,536 of 3,072 neurons per layer. This keep was chosen because the existing activation + LS row (E03), R11's student and Q5 all use it. It is the most-studied keep, and it leaves the most room for a learned selection to differ from activation scores.
- **Data.** WikiText-2 raw v1 at the pinned dataset commit `b08601e0…`. Every split is read from one parquet file whose sha256 must match its pin, or the run refuses to start. The three splits are disjoint:
  - Train (`e83889ba…`, 2,518,423 tokens), used for the training sequences of both trained arms and for the Gram that selects neurons and fits the LS map. There are 4,918 chunks of 512 tokens; the tail is dropped.
  - Validation (`204929b7…`, 262,337 tokens), used only for the hold-out Gram that picks the LS ridge.
  - Test (`5f1bea06…`, the existing pin, 299,078 tokens), used only for scoring.
  - Documents are joined with "\n\n" and tokenized without special tokens, as in `public/wikitext.py`. The token counts were read on 2026-12-14 with the pinned tokenizer; this is tokenization only, with no model run. The train and validation pins live in `r13/data.py`, so the manifest that existing WikiText-2 results record does not change.
- **Scoring windows and metric.** Every full window of the test split at context 2,048 and stride 2,048 (the public convention with `max_windows` = 0): 146 windows of 2,047 scored tokens each. Each window's statistic is m_i = summed token NLL / scored tokens, which is its log-PPL. Pooled PPL per arm is reported, but descriptively only.
- **Arms.** Every arm starts from a fresh load of the original weights. Each of the three reduced arms (`ls`, `lora`, `l0`) has exactly k = 1,536 neurons in each of layers 12–15 at scoring time, so the deployed parameter count is the same for every reduced arm; `base` keeps all 3,072.
  - `base`: the unreduced model. It is the same-environment baseline the compute rule requires. It is reported, but it is not part of the verdict.
  - `ls` (activation + LS):
    - Activation selection uses the Gram of the first 262,144 train tokens (128 windows of 2,048, from the original model, through `ffn/rawgram`).
    - The LS map M = W_down G[:,S](G_SS + λI)⁻¹ is fitted on the same Gram.
    - λ comes from {1e-6, 1e-4, 1e-2, 1e-1} (relative to the mean diag of G_SS). The pick is the lowest mean hold-out output error over the four layers, on the validation Gram; an exact tie goes to the larger λ. This is the D21 / Q5 F1 procedure, `ffn/q5.fit`.
    - No training.
  - `lora` (fixed structure + same-budget LoRA):
    - The `ls` model with LoRA on `gate_proj`, `up_proj` and `down_proj` of layers 12–15: rank 16, α 32, A uniform ±1/√fan_in from a seeded generator, B = 0, so training starts exactly at `ls`.
    - Base weights are frozen. AdamW at lr 2e-4 with weight decay 0.
    - After training, the adapters are merged into the weights before scoring.
  - `l0` (the candidate): hard-concrete gates (β 2/3, γ −0.1, ζ 1.1; log α starts at 3, so every gate's deterministic value starts at 1; training samples the noisy gate from the first step, so sampled gates start near 1, not at 1) on all 3,072 neurons of each of layers 12–15. They multiply `act(gate(x)) · up(x)` before `down_proj`.
    - Base weights are frozen; only log α and the Lagrange multipliers train.
    - The loss is LM cross-entropy plus a per-layer CoFi Lagrangian λ₁(e − t) + λ₂(e − t)², where e is the layer's expected kept fraction.
    - The target t goes linearly from 1.0 to 0.5 over the first 75 % of steps, then holds.
    - Gates use AdamW at lr 1e-2 with weight decay 0. The multipliers use AdamW gradient ascent at lr 1e-2.
    - Noise: one uniform draw per neuron per micro-batch, from a CPU generator seeded by (seed, step, micro-batch).
    - At the end, each layer keeps exactly the top 1,536 log α (ties go to the lower index). Each kept neuron's deterministic gate value is folded into its `down_proj` column. There is no LS refit and no LoRA.
- **Equal training budget, in tokens and steps.** Both trained arms run:
  - 1,024 optimizer steps × 8 sequences × 512 tokens = **4,194,304 input tokens**: about 1.67 passes over the train chunks.
  - The same chunk order, which is a pure function of (seed, step).
  - Micro-batch 4 with 2 accumulation steps, linear warmup over 32 steps for the main parameters and then constant lr, and a gradient-norm clip at 1.0.

  **Mapping "2 h".** Superseded by the owner's decision of 2026-12-14 (「トークン量でそろえる」; see "R13 pre-run amendment 3: Owner decisions (2026-12-14)" below); the estimate is kept as the reasoning behind the budget. The backlog's "2 h" was written for the Mac mini M4. It was not measured, because timing runs are out of scope here. Estimate: a frozen-base step costs about 4N FLOPs per token (forward plus input gradients, with N ≈ 0.6 B). At 1.3–2.2 TFLOPS effective fp32 on the M4 GPU, that is roughly 500–900 tokens/s, so 2 h is about 3–6 M tokens. Earlier, cruder estimates gave about 3 M. 4,194,304 sits inside this range.

  **Does this change the test's meaning? Judged no.** The claim is relative: at an equal, small training budget, does learning the structure beat a fixed structure with LoRA? Both trained arms get exactly the same tokens, and the budget is the same order as 2 h on the M4. Equal tokens is not equal FLOPs: `l0` runs the full-width FFN in four layers while training, about 3 % more compute per token. Colab elapsed time is not measured or recorded (each session's start time is, in `sessions.jsonl`), and time plays no part in the verdict.
- **Statistic and verdict.** For each comparison arm a ∈ {`ls`, `lora`}: d_i = m_i(`l0`) − m_i(a) over the 146 windows. mean d; SE = sample sd (ddof 1) / √146. "Beats a by > 2 SE on PPL" means mean d < −2 SE (log is monotone, so a lower mean log-PPL is a lower PPL).
  - **PASS:** `l0` beats both `ls` and `lora`.
  - **FAIL:** a valid run in which it does not.
  - **INCONCLUSIVE:** the run is invalid, and no comparison is read. Any one of these makes it invalid:
    - an arm is missing, or an arm's rows or facts are not its own (every row and the facts file must name the arm whose slot they are in, the facts must hold the sha256 of those rows, and no two arms may share rows);
    - the arms were scored on different windows, or any arm's windows are not exactly the registered 146 (begin, end, first scored position and 2,047 scored tokens of each; a row missing any of these fields counts as off-grid);
    - an NLL is not finite;
    - a reduced arm does not have k = 1,536 in every layer;
    - the two trained arms' token counts differ, or either arm's record is not exactly 1,024 steps and 4,194,304 tokens;
    - an input does not match its pin;
    - a training loss or gradient norm is not finite (the run stops);
    - the environment changed during the run (see below).

  The kill-test row has only PASS and FAIL. INCONCLUSIVE adds no third outcome for a valid run; it only names a run that cannot give a verdict.
- **Colab environment record.** `env.json` is the first file the runner writes. It records:
  - the GPU name, compute capability and memory, and the driver;
  - the CUDA and cuDNN versions;
  - torch, transformers, tokenizers, safetensors, huggingface-hub, numpy, scipy, pyarrow and psutil versions;
  - Python and the platform;
  - the commit, the registered constants and their sha256;
  - the determinism settings: `torch.use_deterministic_algorithms(True)`, cuDNN deterministic and no benchmark, TF32 off, float32 matmul precision "highest", `CUBLAS_WORKSPACE_CONFIG=:4096:8`, eager attention, fp32, seed 0.

  torch is Colab's own. The other recorded packages are pinned to `uv.lock`: transformers 5.27.0, tokenizers 0.23.3, safetensors 0.8.0, huggingface-hub 2.6.0, pyarrow 26.0.1, numpy 2.5.5, scipy 1.18.1, psutil 7.2.2. Their own dependencies are whatever pip resolves on Colab and are not pinned or recorded. Any CUDA GPU the owner's existing plan gives may be used, with no purchase. Whichever GPU type the first session gets is fixed for the whole run (owner decision 2026-12-14, 「最初のもので固定」; see "R13 pre-run amendment 3: Owner decisions (2026-12-14)" below). All four arms, including `base`, are measured by one runner in that one environment.
- **Session cut-off: checkpoint and resume.**
  - Every stage writes its output atomically (tmp + rename) to the run folder in Drive, and a stage whose output exists is skipped. The stages are: env, inputs, LS fit, each arm's training, and each arm's scoring rows. A trained arm is complete only when all its files exist (`lora`: `train.json`, then `adapter.safetensors`; `l0`: `gates.safetensors`, `train.json`, then `maps.safetensors`, in that write order); an incomplete arm is rebuilt from its final checkpoint without another step. An arm that has any record (a training file, rows or facts) but no final checkpoint is refused, never retrained from step 0.
  - Training is checkpointed every 128 steps and at the end. A checkpoint holds the trainable tensors, both optimizer states, the multipliers and the step log. Data order and gate noise need no state, so a resumed run reproduces the uninterrupted one; the CPU tests check this bit for bit on both training paths (for `l0`: cut right after a mid-run checkpoint at a fixed total step count, then compared on logs, multipliers, final indices and maps).
  - To resume, rerun the notebook with the same `RUN` name. The runner refuses the folder if any of these differs from `env.json`: GPU name or capability, CUDA, cuDNN, torch, Python, package versions, commit, constants or determinism settings. It also refuses if the token ids or model file hashes differ from `inputs.json`. A new run needs an empty folder. A folder whose `env.json` is gone while anything else is in it, or whose `inputs.json` is gone while anything besides `env.json` is in it, is refused: the records are never re-created over existing outputs. Every reusable output (LS fit and maps, checkpoints, adapter, gates, L0 maps, training records, facts) carries the run id, the sha256 of `env.json`'s must-match fields and `inputs.json`; rows are tied to their facts file by sha256, and both name their arm. An output with another run id, or rows or facts naming another arm, are refused; a facts file is checked for its arm also when its rows are not written yet (a session cut between the two recovers: the arm is scored again and its facts rewritten). The LS fit and maps must be present once anything used them. Before the first `manifest.json` is written, every evidence file (`env.json`, `inputs.json`, the LS fit and maps, both checkpoints at the final step, both training records, the adapter, the gates, the L0 maps, every arm's rows and facts) must exist and carry the run id. If `manifest.json` exists, every listed file still present must match it before anything is reused, and a rebuilt file that does not reproduce its listed sha256 is not put in place (`sessions.jsonl` is append-only and exempt).
  - Before a session writes anything, the runner makes every check the files on disk allow: environment, inputs, the manifest, run ids, arm bindings, the presence of what cannot be rebuilt, and `stats.json` against the statistics of its rows once every arm's rows and facts and both `train.json` files are present. The statistics read no adapter, gates or maps, so a missing tensor does not delay this check: a differing `stats.json` is refused before the session line and before any tensor is rebuilt. A session is appended to `sessions.jsonl` only after these pass; a finished folder (one with `manifest.json`) appends it only after it has finished again. A refusal from these checks leaves the folder byte for byte as it was. When a rebuilt file differs from the manifest, that file is not put in place and no session line is written; files rebuilt before it in the same session stay only if they match their listed sha256. Two checks can only run after this session rebuilt something in an unfinished folder: `stats.json` against rows, facts or a `train.json` rebuilt this session (one of them was missing when the session began), and the evidence check before the first manifest. A refusal there keeps this session's line and the files it rebuilt. A refused folder is kept as it is and recorded here as abandoned. A new run then starts from nothing in a new folder.
  - The result is the first run folder that completes. Every folder that was started is listed in the result entry. No completed run is re-run or replaced.
- **Outputs: one folder per run.** It holds:
  - `env.json` and `sessions.jsonl` (one line per accepted session: start time, driver, and whether it resumed);
  - `inputs.json` (dataset file pins, token-id sha256 per split, model file sha256s);
  - `ls/fit.json` and `ls/maps.safetensors`;
  - `ckpt/*.pt`;
  - `lora/adapter.safetensors` and `lora/train.json`;
  - `l0/gates.safetensors`, `l0/maps.safetensors` and `l0/train.json`;
  - `rows/<arm>.jsonl`: the raw per-window rows (begin, end, score_from, summed NLL, scored tokens, mean NLL);
  - `facts/<arm>.json` (the arm, kept per layer, parameter counts, pooled PPL, sha256 of the arm's rows);
  - `stats.json` (checks, comparisons, verdict);
  - `manifest.json` (sha256 of every file).

  The owner keeps the folder in Drive or downloads the zip the last cell makes.
- **Colab and Mac stay apart.** R13's numbers are Colab numbers. They are never put in the same comparison, table or column as a Mac number. In particular, R13's `base` PPL is not compared with E00's 19.55, and its `ls` PPL is not compared with E03's.
- **Public only.** The data is WikiText-2 only. Nothing from `evals/` (no `eval_v2`, no own calibration set), and no unpublished code. The committed Gram (`artifacts/ffn/gram`, made from the project's own calibration text) is not used; `ls` refits from public train text instead.
- **Commit pin.** The notebook ships with `COMMIT = ""` and refuses to run until it is set to a full 40-hex commit of the published repository. It checks that commit out detached. The runner checks again that HEAD equals `--commit` and that the tree is clean. Published commits are squashed, so the pin is the public commit, not a local one.
- **What publishing needs.** New files: `src/origami/r13/{__init__,config,data,gates,lora,stats,train,run}.py`, `notebooks/r13_colab.ipynb`, `tests/test_r13.py`, and this entry. Everything they import is already published, byte for byte the same as local (checked against the publish tree at `59389ab`): `paths`, `envinfo`, `modeling`, `ffn/{reduce,q5,rawgram,variants}`, `public/{pins,datafiles,wikitext}`, and `pyproject.toml`.
- **Rough Colab cost (estimate, not measured).** About 1 × 10¹⁶ FLOPs per trained arm. On a T4 in fp32 that is very roughly 1 h per trained arm and 2–3 h in total; it is much less on an L4 or A100. Scoring and the Grams take minutes.

## R13 pre-run amendment (2026-12-14): resume binding, registered grid, records

Made before any R13 run, after an independent pre-run check of `234693d` found that a resume could attribute old outputs to new conditions. Nothing has been run on Colab or the Mac. The hypothesis, arms, budget (4,194,304 tokens), constants, statistic and the PASS/FAIL rule (mean d < −2 SE against both `ls` and `lora`) are unchanged. The wording on GPU, CUDA and torch being fixed by the first session is unchanged, as is the log scale for the 2 SE rule; the owner confirmed both, and the token budget, on 2026-12-14 (see "R13 pre-run amendment 3: Owner decisions (2026-12-14)" below). The entry above was edited in place for the changes below; each is listed here.

- **Resume binding (runner).** A folder that lost `env.json` while holding other files, or lost `inputs.json` while holding anything besides `env.json`, is refused instead of being re-recorded. An empty folder starts a run; a folder with only `env.json` (a session cut right after it) resumes. Every reusable output carries the run id (sha256 of `env.json`'s must-match fields and `inputs.json`): LS fit and maps, checkpoints (the id replaces the constants digest there), adapter, gates, L0 maps, training records and facts; rows are tied to their facts by sha256. An output with another run id is refused. An existing `manifest.json` is checked before reuse, and a rebuilt file must reproduce its listed sha256 before the manifest is rewritten; `stats.json` must equal its recomputation.
- **LoRA completion.** `train.json` is written first and the adapter last, and an arm is complete only when both exist. An incomplete arm (for example the adapter and the final checkpoint without `train.json`) is rebuilt from the final checkpoint with no further step. `l0` follows the same rule, with its maps last.
- **Registered grid.** The comparison is read only if every arm was scored on exactly the 146 registered windows (begin, end, first scored position and 2,047 scored tokens each) and both trained arms record exactly 1,024 steps and 4,194,304 tokens. Otherwise the run is INCONCLUSIVE and no comparison is output. This adds two items to the existing invalidity list; it is not a new outcome. The test-token count (299,078) and the window count (146) are now constants in `config.py`, which changes the constants digest; no run used the old digest.
- **Sessions.** `sessions.jsonl` gets a line only after the environment and inputs are accepted, and its `resume` flag is computed before anything is written (it was true on every session before).
- **Packages.** numpy 2.5.5, scipy 1.18.1 and psutil 7.2.2 (the `uv.lock` versions) are now pinned in the notebook, and psutil is added to the recorded packages. Packages pulled in only as dependencies are not pinned.
- **Time.** The entry no longer says Colab wall-clock is recorded: only each session's start time is. No speed or memory measurement is added.
- **Wording.** The entry now says which numbers live in `config.py` and which are pins, records or run-time values. It says k = 1,536 applies to the three reduced arms. It says only the deterministic gate value starts at 1 (training samples noisy gates from the first step).
- **Evidence (CPU only).** New tests in `tests/test_r13.py` cover these cases: the two lost-record cases, artifacts from another run, a changed manifest, the LoRA cut-off (with and without later outputs), the three off-grid cases (one moved `score_from`, 40 windows, a 1-token or 1-step budget), the sessions flag, and the `l0` resume after a mid-run checkpoint at a fixed total step count.

## R13 pre-run amendment 2 (2026-12-14): arm binding, evidence before the manifest, test length, no silent retraining

Made before any R13 run, after an independent re-check of `cb09ad0`. That re-check found that the verdict took file names as arm names, that evidence the verdict does not read could be missing or another run's when the first manifest was written, that the test-token count was not checked, and that an arm with records but no final checkpoint restarted training from step 0. Nothing has been run on Colab or the Mac. The hypothesis, arms, budget (4,194,304 tokens), constants, statistic and the PASS/FAIL rule (mean d < −2 SE against both `ls` and `lora`, on mean NLL per window) are unchanged. The wording on GPU, CUDA and torch being fixed by the first session is unchanged, as is the log scale for the 2 SE rule; the owner confirmed both, and the token budget, on 2026-12-14 (see "R13 pre-run amendment 3: Owner decisions (2026-12-14)" below). The entry above was edited in place for the changes below.

- **Arm binding.** Each row and each facts file now names its arm. The runner refuses rows or facts naming another arm. The verdict also checks that every arm's rows and facts are its own and that no two arms share rows; otherwise the run is INCONCLUSIVE and no comparison is output. This widens the existing "an arm is missing" invalidity item; it is not a new outcome.
- **Evidence before the first manifest.** Every evidence file must exist and carry the run id before the first `manifest.json`, including those the verdict does not read: the LS fit and maps, the gates, and both checkpoints, which must be at the final step. `l0`'s gates are now part of its completeness, so lost gates are rebuilt from the final checkpoint like its other files.
- **Test length.** The first session refuses a test split whose token count is not 299,078 and writes no `inputs.json`. A row missing begin, end or scored tokens is off-grid (INCONCLUSIVE), like a missing first scored position; before, it raised an error.
- **No silent retraining.** A trained arm with any record (training file, rows or facts) but no final checkpoint is refused instead of trained again from step 0.
- **Refusals and the folder.** Every check the files allow now runs before the session is logged or anything is written. A finished folder logs its session only after it has finished again. A rebuilt file that differs from the manifest is never put in place. The entry now says exactly which two late refusals keep the session line and the rebuilt files. (Amendment 4 below narrows the first of them and adds the facts check without rows.)
- **Evidence (CPU only).** New tests in `tests/test_r13.py` cover these cases: LoRA's rows in the LS slot, and LS and L0 swapped, both on disk and in the verdict; another run's or missing LS fit, LS maps, gates and checkpoints before the first manifest; lost gates rebuilt; a 299,077-token test split; rows missing a window field; a scored arm without its record or checkpoint; and four refusals (manifest, rows, stats, another run's facts), each leaving the folder byte for byte unchanged. One more test covers a rebuilt adapter that differs from the manifest.

## R13 pre-run amendment 3: Owner decisions (2026-12-14)

The owner answered the three open R13 questions on 2026-12-14. All three choices match what the entry above and `src/origami/r13/` already do, so no code, constant or test changes. Nothing has been run on Colab or the Mac. The hypothesis, arms, constants, statistic and the PASS/FAIL rule are unchanged. This entry only records the answers; the text above now points here instead of saying the points await the owner.

1. **Training budget: 「トークン量でそろえる」.** The backlog kill test's "2 h of training" (written for the Mac mini M4) is replaced by an equal budget of **4,194,304 training tokens per trained arm**: 1,024 optimizer steps × 8 sequences × 512 tokens (`config.STEPS`, `BATCH`, `SEQ_LEN`, `TOKENS`). Elapsed time plays no part in the verdict. The backlog's R13 row and its "2 h" wording are kept as written, with a pointer to this entry.
2. **Pass line: 「その方法で判定」.** The "> 2 SE" margin is judged on the log scale, on the mean NLL per window: for each comparison arm a ∈ {`ls`, `lora`}, d_i = m_i(`l0`) − m_i(a) over the 146 registered windows, with m_i = summed token NLL / scored tokens; SE = sample sd (ddof 1) / √146. `l0` wins against a iff mean d < −2·SE, and PASS needs a win against both `ls` and `lora`.
3. **GPU record: 「最初のもので固定」.** The GPU type and the CUDA and torch versions of the first allocation are recorded as part of the pre-registration (`env.json`: `gpu_name`, `gpu_capability`, `cuda`, `cudnn`, `torch`, with the other must-match fields), and every compared run must use that same environment. A resume in a changed environment is refused, as the runner already does; all four arms are measured in that one environment.

## R13 pre-run amendment 4 (2026-12-14): stats before any rebuild, facts arm without rows

Made before any R13 run, after an independent third check of `61c7f50`. That check found two gaps. First, when every rows file, facts file and both `train.json` were present but one tensor (the LoRA adapter, the gates or the L0 maps) was missing, a `stats.json` that differed from its rows was refused only after the session line was appended and the tensor rebuilt. Second, a facts file without its rows was checked for its run id but not its arm. Nothing has been run on Colab or the Mac. The hypothesis, arms, budget (4,194,304 tokens), constants, statistic, the 2 SE rule on mean NLL per window, the GPU, CUDA and torch wording and the PASS/FAIL rule are unchanged. The entry above was edited in place for the changes below.

- **Stats before any rebuild.** The check of `stats.json` against the statistics of its rows runs before the session line once every arm's rows and facts and both `train.json` files are present. It no longer waits for the adapter, gates and maps, which the statistics never read. So a differing `stats.json` with one missing tensor leaves the folder byte for byte unchanged. The late stats check now covers only rows, facts or a `train.json` rebuilt in this session.
- **Facts arm without rows.** Every facts file present must name its own arm, whether or not its rows exist. Correct facts whose rows were not written yet still recover: the arm is scored again.
- **Evidence (CPU only).** New tests in `tests/test_r13.py` cover these cases: a differing `stats.json` with the adapter, the gates or the L0 maps missing, each leaving every file's sha256 unchanged; LoRA's facts in the L0 slot without L0 rows, refused with the folder unchanged; and L0's own facts without its rows, which recovers to the same statistics and rows.

## R13 pre-run amendment 5 (2026-12-14): Colab install on Python 3.13

The first Colab attempt (folder `run1`, an L4 runtime with Python 3.13) stopped at the notebook's install cell, before the runner started: `pip install -e` of the project failed, most likely because `pyproject.toml` requires Python 3.12 (pip's message was hidden by `--quiet`, so this is not confirmed). No `env.json`, training, scoring or result was produced, and no result has been seen. The hypothesis, arms, scoring rule, budget (4,194,304 tokens), the 2 SE rule on mean NLL per window, the fixed-environment rule and the PASS/FAIL rule are unchanged.

- **Install.** The notebook no longer pip-installs the project. It installs only the eight pinned packages and runs the runner with the checkout's `src/` on `PYTHONPATH`. `pyproject.toml` and `uv.lock` are unchanged, so the Mac stays on Python 3.12. Nothing the runner records reads the installed metadata of `origami`; the commit and clean-checkout check still read the checkout itself.
- **Output.** Every git, pip and runner command in the notebook shows its full output (stdout and stderr) if it fails, and the failure raises after that output. All but the `git rev-parse HEAD` check also print it as they run; that check returns its stdout on success.
- **Environment.** The registration never pinned the Python version; it is recorded at run time. Under "GPU record: 「最初のもので固定」", the first session's GPU (here an L4), CUDA, cuDNN, torch and Python (here 3.13) are recorded in `env.json` and fixed for the run, and a resume in another environment is refused.
- **Folder.** `run1` is empty, so it is accepted as a new run: an existing empty folder starts a run, as before.
- **Evidence (CPU only).** `tests/test_r13.py` passes under CPython 3.13 with the notebook's pinned packages, a CPU torch 2.15.0 and the project from `src/`. New tests cover an existing empty folder running as a first session, and a notebook that does not pip-install the project and shows a failing command's output.
