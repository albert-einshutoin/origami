# Phase 0 decisions

Each decision is fixed for all Phase 0 numbers. Changing one is a new experiment
and must be logged in `experiment-log.md`.

| # | decision | choice | why |
|---|---|---|---|
| D1 | model | `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` | concept §7 initial target; exact commit so weights/tokenizer/chat template cannot drift |
| D2 | runtime | transformers 5.27.0 + torch 2.15.0, `attn_implementation="sdpa"` | reuse existing tools (concept §10); sdpa is the library default, pinned explicitly |
| D3 | rows / dtype policy | `cpu/fp32`, `cpu/bf16`, `mps/bf16` | fp32 on CPU is the full-precision reference. bf16 is the checkpoint's native dtype (no conversion) and works on both CPU and MPS. Adjacent rows differ in exactly one variable: fp32→bf16 (dtype), cpu→mps (device). fp16 on MPS was not added: it would be a dtype change and a lossy cast of bf16 weights |
| D4 | thinking mode | **off** (`enable_thinking=False`) for eval, calibration and capture | target tasks (chat, extraction, tool calls) are latency-bound on small devices; thinking multiplies output tokens and makes fixed-budget scoring depend on think length. The template still emits an empty `<think></think>` block, which is part of every prompt |
| D5 | decoding | greedy (`do_sample=False`), batch 1, seeds fixed (`seed=0`) | deterministic scoring; Qwen3's sampling defaults in generation_config are explicitly cleared |
| D6 | perf input | raw token ids from a fixed self-written Japanese text, prompt 128 and 512 tokens, output forced to exactly 128 | identical input for every row; no chat-template or EOS variance in timing |
| D7 | memory metric | report both RSS and macOS phys_footprint | RSS misses Metal buffers (MPS); footprint misses clean file-backed mmap pages (CPU bf16 weights). See methodology |
| D8 | eval budget | max new tokens: conversation 512, extraction 192, tool calling 128 | at 256 every conversation answer in a smoke test was truncated (see experiment log H3) |
| D9 | capture tensor | input of `mlp.down_proj` (= `silu(gate_proj(x)) * up_proj(x)`), layers 12–15, cpu/fp32 compute, fp16 storage, 2 GiB cap | this is the 3072-d FFN state that down_proj maps back; the snapshot matrix for POD/DEIM. Middle layers as a neutral default; configurable |
| D10 | CPU threads | torch default (4 = performance cores), recorded, not overridden | avoid inventing a setting; record it |
| D11 | tool-call date | tool prompts state "today is 2026-04-01 (Wed)" | relative dates ("明日", "来週の月曜") get one correct answer |
| D12 | tool-call strictness | malformed output (unbalanced/unclosed tool tags, non-JSON block, non-object `arguments`, including a JSON string like `"{}"`) fails every tool metric of the item | a broken call must not count as a correct "no call" or as matching arguments; adopted after the verifier's minimal repros (experiment log H7). Re-score of all saved outputs: no change |
| D13 | CPU dtype comparison | H2 is judged from `make h2` (fp32 and bf16 interleaved in one process, 40 runs per cell, 4 threads fixed, quiet-machine gate), not from the baseline's CPU rows | baseline rows run minutes apart and gave contradictory H2 results across runs (experiment log H2b) |
| D14 | project location | `/Volumes/Satechi/Developer/origami` (moved from the internal disk on 2026-12-10) | all paths in code and results are project-relative; the project-local HF cache moved with it |
| D15 | public-benchmark device | `cpu/fp32`, batch 4, lm-eval `softmax_dtype=float32` | both cpu/fp32 and mps/bf16 gave bit-identical log-likelihoods across two runs, and mps/bf16 was only ≈ 1.5× faster. fp32 is the full-precision reference: bf16 rounding alone moved log-likelihoods by up to 0.83 nats and flipped 4 of 100 HellaSwag acc_norm answers, which would blur Phase 1 deltas (experiment log H8) |
| D16 | WikiText-2 PPL convention | `Salesforce/wikitext` `wikitext-2-raw-v1` test, documents joined with `"\n\n"`, tokenized once without special tokens, context 2048, stride 2048 (non-overlapping), full windows only, token-level PPL with fp32 log-softmax | the GPTQ-style setting that compression papers report, including the Qwen3 quantization paper used as the published reference (seqlen 2048) |
| D17 | public tasks | lm-eval 0.4.13 stock configs for arc_easy, arc_challenge, hellaswag, piqa, winogrande; JMMLU as a custom lm-eval task (lm-eval's `global_mmlu` ja prompt, letters A–D). All 0-shot, raw text, no chat template, every dataset pinned to an HF commit (`src/origami/public/pins.py`) | lm-eval has no JMMLU task and the HF repo is a loading script that datasets ≥ 4 refuses to run, so the pinned zip is parsed directly. JMMLU has no dev split, so 0-shot like the rest |
