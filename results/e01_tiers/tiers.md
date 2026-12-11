# E01 per RAM tier (plain Q4_K_M, llama.cpp b13151) and E19

Machine: Apple M4, macOS 27.0. Budget = 0.6 × tier RAM (GiB). Own eval eval_v2, greedy, thinking off. Loops = conversation items failing `no_loop`, out of n. Peak memory with load-time conversion: not applicable (stock GGUF, no conversion step). Peak RSS: CPU, weights read into process memory (`-lm none`), one 2048-token context, f16 KV.

## Per tier

| tier | budget MB | model | file MB | peak RSS MB (CPU, 2k ctx) | TTFT ms p512 (Metal / CPU) | decode tok/s (Metal / CPU) | conversation % (Wilson LB) | extraction % (LB) | tool % (LB) | public avg % | WikiText-2 PPL Q4 (÷BF16) | loops none | loops +repeat | loops +DRY |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T1 | 644 | lfm2.5-230m | 153 | 383 | 63 / 250 | 420.5 / 420.7 | 49.0 (≥42.2) | 50.5 (≥43.6) | 48.5 (≥41.7) | 45.8 | 39.41 (1.000×) | 55/200 | 13/200 | 8/200 |
| T2 | 1288 | lfm2.5-230m | 153 | 383 | 63 / 250 | 420.5 / 420.7 | 49.0 (≥42.2) | 50.5 (≥43.6) | 48.5 (≥41.7) | 45.8 | 39.41 (1.000×) | 55/200 | 13/200 | 8/200 |
| T4 | 2577 | lfm3-1.7b | 1100 | 1580 | 510 / 2034 | 80.8 / 61.9 | 72.5 (≥65.9) | 89.0 (≥83.9) | 86.5 (≥81.1) | 42.2 | 19.80 (1.066×) | 12/200 | 4/200 | 7/200 |
| T8 | 5154 | lfm3-1.7b | 1100 | 1580 | 510 / 2034 | 80.8 / 61.9 | 72.5 (≥65.9) | 89.0 (≥83.9) | 86.5 (≥81.1) | 42.2 | 19.80 (1.066×) | 12/200 | 4/200 | 7/200 |

## All candidates

| model | file MB | peak RSS MB (CPU, 2k ctx) | TTFT ms p512 (Metal / CPU) | decode tok/s (Metal / CPU) | conversation % (Wilson LB) | extraction % (LB) | tool % (LB) | public avg % | WikiText-2 PPL Q4 (÷BF16) | loops none | loops +repeat | loops +DRY |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen3-0.6b | 484 | 899 | 181 / 763 | 178.2 / 154.5 | 23.5 (≥18.2) | 57.5 (≥50.6) | 27.0 (≥21.3) | 43.7 | 21.19 (1.084×) | 127/200 | — | — |
| lfm2.5-230m | 153 | 383 | 63 / 250 | 420.5 / 420.7 | 49.0 (≥42.2) | 50.5 (≥43.6) | 48.5 (≥41.7) | 45.8 | 39.41 (1.000×) | 55/200 | 13/200 | 8/200 |
| qwen3.5-0.8b | 547 | 1021 | 238 / 955 | 132.1 / 110.2 | 3.5 (≥1.7) | 75.5 (≥69.1) | 41.5 (≥34.9) | 49.5 | 16.53 (1.031×) | 166/200 | — | — |
| lfm3-1.7b | 1100 | 1580 | 510 / 2034 | 80.8 / 61.9 | 72.5 (≥65.9) | 89.0 (≥83.9) | 86.5 (≥81.1) | 42.2 | 19.80 (1.066×) | 12/200 | 4/200 | 7/200 |
| qwen3.5-2b | 1323 | 1984 | 521 / 2167 | 66.9 / 50.4 | 4.5 (≥2.4) | 85.0 (≥79.4) | 89.0 (≥83.9) | 53.0 | 11.74 (1.050×) | 62/200 | — | — |
| qwen3.5-4b | 2816 | 3639 | 1364 / 5160 | 32.8 / 23.8 | 8.0 (≥5.0) | 96.0 (≥92.3) | 95.5 (≥91.7) | 63.2 | 9.36 (1.051×) | 25/200 | — | — |
| gemma-4-e4b-it | 5332 | 6394 | 902 / 4121 | 27.8 / 19.7 | 8.0 (≥5.0) | 87.5 (≥82.2) | 66.5 (≥59.7) | 59.8 | 58.73 (1.014×) | 10/200 | — | — |

## Verdicts

- E01-F qwen3-0.6b: predicted smallest fit T2, measured T2 → **pass**
- E01-F lfm2.5-230m: predicted smallest fit T1, measured T1 → **pass**
- E01-F qwen3.5-0.8b: predicted smallest fit T2, measured T2 → **pass**
- E01-F lfm3-1.7b: predicted smallest fit T2, measured T4 → **fail**
- E01-F qwen3.5-2b: predicted smallest fit T4, measured T4 → **pass**
- E01-F qwen3.5-4b: predicted smallest fit T8, measured T8 → **pass**
- E01-F gemma-4-e4b-it: predicted smallest fit T8, measured None → **fail**
- E01-T T1: predicted pick lfm2.5-230m, measured lfm2.5-230m → **pass**
- E01-T T2: predicted pick lfm3-1.7b, measured lfm2.5-230m → **fail**
- E01-T T4: predicted pick qwen3.5-2b, measured lfm3-1.7b → **fail**
- E01-T T8: predicted pick gemma-4-e4b-it, measured lfm3-1.7b → **fail**
- E01-S scaling: [{'lower': 'lfm2.5-230m', 'higher': 'lfm3-1.7b', 'categories_better': 3}] → **pass**
- E01-Q qwen3-0.6b: PPL ratio 1.0837, predicted ≤ 1.05: False → **pass**
- E01-Q lfm2.5-230m: PPL ratio 0.9999, predicted ≤ 1.05: False → **fail**
- E01-Q qwen3.5-0.8b: PPL ratio 1.0312, predicted ≤ 1.05: False → **fail**
- E01-Q lfm3-1.7b: PPL ratio 1.0662, predicted ≤ 1.05: True → **fail**
- E01-Q qwen3.5-2b: PPL ratio 1.0495, predicted ≤ 1.05: True → **pass**
- E01-Q qwen3.5-4b: PPL ratio 1.0513, predicted ≤ 1.05: True → **fail**
- E01-Q gemma-4-e4b-it: PPL ratio 1.0144, predicted ≤ 1.05: True → **pass**
- E19-1 (R22, original BF16): base 89 loops, pass 39.0 %; repeat: 24 loops, pass 66.0 %, no-harm True, dry: 8 loops, pass 61.5 %, no-harm True; best dry → **removed**
- E19-2 lfm2.5-230m: base 55 loops, pass 49.0 %; repeat: 13 loops, pass 63.5 %, no-harm True, dry: 8 loops, pass 55.5 %, no-harm True; best dry → **removed**
- E19-2 lfm3-1.7b: base 12 loops, pass 72.5 %; repeat: 4 loops, pass 74.5 %, no-harm True, dry: 7 loops, pass 70.5 %, no-harm True; best repeat → **not_removed**

Total HF download: 35.65 GB.
