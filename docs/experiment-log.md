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
* **Status**: rejected as stated. Check against the full-profile numbers in `results/baseline.md`.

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

---
<!-- Phase 1 entries go below. Each must cite the baseline row it compares against. -->
