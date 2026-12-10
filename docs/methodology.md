# Phase 0 measurement methodology

Everything here is implemented in `src/origami/` and parameterized by
`experiments/baseline.toml`. `uv run origami-baseline` runs it end to end.

## Process isolation
Each row (device, dtype) runs in a **fresh Python process** (`origami.worker`):
load → perf cases → eval. Activation capture runs in another fresh process.
So load time and the kernel's peak-memory counters belong to that row only.
Workers run with `HF_HUB_OFFLINE=1`.

## Timing
* **Load time** (`load_s`): `AutoTokenizer.from_pretrained` + `AutoModelForCausalLM.from_pretrained(dtype=…)` + `.to(device)` + device sync, `time.perf_counter`. Warm OS file cache (the weights were read before); cold-cache load is not measured. `load_s` varied 0.5–9 s between runs on a shared machine (experiment-log H5), so treat it as indicative only.
* **Prompt**: first N tokens of `evals/prompts/perf_text_ja.txt` (self-written, 649 tokens), raw ids, no chat template. N ∈ {128, 512}.
* **Output**: exactly 128 tokens (`min_new_tokens = max_new_tokens = 128`, greedy).
* **TTFT**: from just before `generate()` to the moment HF hands the first generated token to the streamer. HF moves each token to the CPU before `streamer.put`, so this includes a device sync.
* **Decode tok/s**: `(128 − 1) / (t_last_token − t_first_token)`.
* **End-to-end**: `generate()` call including the final device sync.
* **Repeats**: 2 warmup runs (discarded; they also absorb MPS kernel compilation), then 5 measured runs. Reported as median [min–max]; stdev is in `baseline.json`.

## Memory
Measured on the worker process only (`src/origami/memory.py`):
* **RSS** (psutil): resident pages. Includes clean file-backed pages of the mmap'd safetensors file; on MPS it does **not** reliably include Metal buffers.
* **phys_footprint** (`proc_pid_rusage(RUSAGE_INFO_V4)`): the kernel's per-process accounting (Activity Monitor's "Memory"). Includes dirty anonymous memory and GPU/IOKit allocations; excludes clean file-backed pages.
* "after load": snapshot right after loading. "during gen (sampled)": max of a 10 ms poller over the measured runs. "(process)": kernel-tracked peaks over load + perf (`ri_lifetime_max_phys_footprint`, `getrusage ru_maxrss`), read before eval starts.

How to read them:
* cpu/fp32: weights are converted bf16→fp32 at load, so they are anonymous memory: RSS ≈ footprint ≈ 2× the file. Peak RSS is higher because the mmap'd bf16 file is resident during conversion.
* cpu/bf16: no conversion, so weights can stay as **mmap'd file pages**. They count in RSS (once touched) but not in footprint. **RSS during generation** is the fair "RAM used" number for this row.
* mps/bf16: weights are copied into Metal buffers, which count in footprint but not RSS. **Footprint** is the fair number for this row.

## Quality eval
See `evals/README.md` for data and scoring rules. Batch 1, greedy, thinking off, one fixed prompt builder per category (`src/origami/evals/prompts.py`). Outputs are decoded with `skip_special_tokens=True` (`<tool_call>` tags are normal added tokens and stay in the text). Per-item outputs are saved, so rows can be diffed item by item.

## Activation capture
See `src/origami/capture.py` docstring. Calibration items (separate from the eval set) are rendered with the same builders plus their reference answer and run through one teacher-forced forward pass on cpu/fp32. Hooks are forward-pre-hooks on `model.model.layers[i].mlp.down_proj`, and they store its input. The values are cast to fp16 after an overflow check (counts of |x| > 65504 and non-finite values are recorded per layer). Storage is safetensors chunks plus `manifest.json`, which holds the model revision, data-file SHA-256s, seed, layers, tensor definition, token counts, devices, dtypes, library versions, git state and chunk hashes. Per-token metadata (`token_ids`, `item_index`, `category`, `position`, `is_assistant`) is stored alongside. The size cap stops before the first item that would exceed it (a deterministic prefix).

## Determinism
Seeds are fixed (`torch.manual_seed`, `torch.mps.manual_seed`) and decoding is greedy, so CPU runs are expected to repeat exactly. Small differences between cpu/bf16 and mps/bf16 are expected from different kernels and accumulation order. `torch.use_deterministic_algorithms` is not enabled because some MPS ops do not support it.

## Controlled CPU comparisons (`make h2`)

Baseline rows run one after another in separate processes, so a load change between them
shows up as a speed difference. For a CPU speed claim, `src/origami/dtype_bench.py` loads both
variants in one process, discards warm-up runs, then interleaves them round by round (order
flipped every round). Torch intra-op threads and OMP/MKL/VECLIB thread env vars are fixed and
recorded. A quiet-machine gate (`src/origami/quiet.py`) blocks the start while a heavy job runs
(re-check every 5 min, give up after 45 min, never kill anything). A separate monitor process logs
load average and the busiest other processes every 5 s; a run with heavy jobs in more than 5 % of
samples is reported as not quiet. Each cell reports n, median, IQR, min, max and stdev.

## Public benchmarks (`make public-bench`)

* **Entry point**: `uv run origami-public-bench [--quick]` (`src/origami/public/`), settings in `experiments/public_bench.toml`. Output: `results/public_bench/public_bench.{md,json}` and per-item log-likelihoods in `results/public_bench/samples/<task>.jsonl` (for item-level comparison with Phase 1). `--quick` takes the first 100 items per task and the first 8 WikiText windows (`results/quick/public_bench/`, gitignored); it is a smoke test, not a number to compare.
* **Model and device**: the same pinned snapshot and loader as the baseline (`origami.modeling.load`), on cpu/fp32 (D15), passed to lm-eval's `HFLM` with batch 4 and `softmax_dtype=float32`.
* **WikiText-2** (D16): token-level PPL = exp(total NLL / scored tokens) over full 2048-token windows at stride 2048 (146 windows, the 299,078-token text's partial tail of 70 tokens is dropped). Each window scores the 2047 tokens it can predict. The windowing code (`origami/public/wikitext.py`) also supports stride < context (each token scored once, with at least context − stride tokens of left context), unit-tested but not used for the reported number.
* **lm-eval tasks** (D17): stock lm-eval 0.4.13 YAMLs are loaded with includes and `!function` hooks resolved and passed inline with `dataset_kwargs.revision` set to the pinned commit and a `custom_dataset` hook that reads the task's parquet files from that commit (`hf_hub_download(revision=<sha>)`) and refuses any file whose sha256 differs from `pins.py` — WikiText-2 and JMMLU load the same way, so datasets' offline "latest cached version" fallback is never used; `summarize()` refuses results whose config does not carry the pinned revision, ran with n-shot ≠ 0, or lacks a metric. Reported metrics: `acc` and `acc_norm` where lm-eval defines both (ARC, HellaSwag, PIQA), `acc` otherwise. Error bars are lm-eval's standard errors.
* **JMMLU**: 56 subjects, 7,536 questions, read from the pinned `JMMLU.zip` (malformed rows raise). `acc` is the micro average over all questions; the macro average over subjects is reported too. License CC BY-NC-ND 4.0: the data stays in the local HF cache and is not committed.
* **No chat template, no thinking**: every task scores continuations by log-likelihood on raw text; thinking mode (D4) does not apply. The published references do not state their prompt format.
* **Caches**: the Makefile exports `UV_CACHE_DIR`, `PIP_CACHE_DIR`, `HF_HOME` and `HF_DATASETS_CACHE` under `.cache/` on the project volume.
