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
- **Not ended:** H11 stays open as H11′ (Q5). H13 stays as a descriptive diagnostic only. E01 stays the size/runtime comparator; its Gate 2 failure stands, no waiver.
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
- **Result: 71/200 = 35.50 %, Wilson 95 % [29.20 %, 42.35 %].** 56 subjects, 3 or 4 items each; per-subject k/n and per-item records (doc_id, subject, subject row, chosen, gold, correct, the four letter log-likelihoods) are in `results/jb/qwen3-0.6b/jb.json` and `jb_records.jsonl`. The argmax matched lm-eval's `acc` on every item.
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
- Gate 2 byte-level WikiText-2 (`results/q3/ppl_bytes_*.json`, `gate2_ppl_bytes_*.json`).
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
  - 14 of the 300 frozen items had a control count above 14 and were replaced in place: convc-010, 049, 136, 140, 173, 180, 184, 216, 254, 259, 261, 263, 268, 291.
  - 16 candidates were written for them. Two first candidates were rejected: convc-216 matched eval_v2 under both A (near) and B, and convc-254 matched convc-152 internally under A or B. Their second candidates were accepted. Every accepted replacement had a control count of 0 or 1.
  - convc-257 (control count 14, = T) is not above the threshold and was kept, as the rule says.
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
- **imatrix settings (owner pick B1, "defaults with stated values").** `llama-imatrix -m <tied BF16> -f ls1_fit.txt -o .cache/armI/ls1_fit.imatrix.gguf -c 512 -ngl 99 -t 4`, plus `--process-output` or not as the owner picks below (PENDING OWNER).
  - Every chunk of the fit part: no `--chunks` is given, so the tool takes all of them (about 447 at 512).
  - It is computed on the tied BF16, the file that is then quantized.
  - Threads: 4, as `experiments/e01_tiers.toml` (`threads = 4`; "seed and threads as in the E01 tier config"). imatrix does no sampling, so no seed applies.
  - Output format: the tool's default (GGUF imatrix). It is hashed before use.
  - **Output tensors: PENDING OWNER (amended after codex FAIL of 7413d54).** The adopted B1 text says "the output tensor collected (the tool's default)". That text contradicts itself in b13151: the default is `process_output = false`, so output-side tensors are not collected, and `--process-output` sets it to true (`common/common.h`). The b13151 collection rule counts `output.weight` and `token_embd.weight` as output-side tensors (`tools/imatrix/imatrix.cpp`, the `is_output` test). The tied Qwen3 loader uses `token_embd.weight` as the LM head (`src/models/qwen3.cpp`). So for the tied layout the setting decides whether `token_embd.weight` gets imatrix statistics. Collection also depends on the tool's own type and batch conditions. Neither the imatrix nor any quantized file has been made, so the size of the effect is unmeasured. The owner picks one of:
    - **(a)** the default: no `--process-output`; output-side tensors (here `token_embd.weight`) are not collected.
    - **(b)** `--process-output`: output-side tensors (here `token_embd.weight`) are collected.
  - Until the owner picks, `scripts/armI_run.py` has `PROCESS_OUTPUT = None` and its imatrix stage refuses to run. The pick is then set in that one constant, committed and re-verified before any run. Arm I does not run before that.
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

**Q8. R08 / R16 tool calling** (backlog rules unchanged; scoring per both reviews). Score call / no-call, tool name and exact arguments separately, on E00 and E01, including the no-call items (eval v2 has 30 of 200). Report call-expected and no-call items separately and count end-to-end time. For R16's one-pass pick, offer "no call" as one of the candidate options beside the tool names (Fable §7, R16: "Score 'no call' as one of the options").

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
