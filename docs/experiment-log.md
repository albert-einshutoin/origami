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

### H2: bf16 on CPU is uniformly faster than fp32 (2026-12-10): rejected (quick profile)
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

---
<!-- Phase 1 entries go below. Each must cite the baseline row it compares against. -->
