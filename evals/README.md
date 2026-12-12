# Evals

All data in this directory was written for this project (no third-party datasets).

| path | purpose |
|---|---|
| `eval/conversation.jsonl` | 25 Japanese daily-conversation prompts with keyword groups |
| `eval/extraction.jsonl` | 25 Japanese texts, a key schema, and expected field values |
| `eval/tool_calling.jsonl` | 28 requests (24 should call exactly one tool, 4 should call none); kept private |
| `eval_v2/*.jsonl` | larger eval set, 200 + 200 + 200 items; private, not in the repo (see below) |
| `tools_v2.json` | `tools.json` plus three more tools; used only with `eval_v2`; kept private |
| `tools.json` | tool library (JSON schema) passed via Qwen3's chat template `tools=`; kept private |
| `calibration/*.jsonl` | **separate** 15+15+15 items with reference answers, used only for activation capture; `calibration/tool_calling.jsonl` is kept private |
| `prompts/perf_text_ja.txt` | fixed text whose first N tokens are the perf-benchmark prompt |

**Published `eval/extraction.jsonl` differs from the scored file.** In the public tree, the example email address in item `ext-020` is replaced by the non-address placeholder `EMAIL_PLACEHOLDER`, in both the text and the expected value. Nothing else differs. All recorded scores (for example `results/baseline.json`) were computed on the scored original.

| `eval/extraction.jsonl` | SHA-256 |
|---|---|
| scored original (kept private) | `6f88cfb263bb1eefd247722f201205aa49edd2d1e5b7d993e534bdf4ee40797c` |
| published copy | `bd6599a4d9887451d32dff729339502be735dc4af16b867e493670743514082b` |

Prompts are built in `src/origami/evals/prompts.py`; thinking mode is off.
Scoring is in `src/origami/evals/scoring.py` (unit-tested in `tests/test_scoring.py`).
It is deterministic and rule-based. There is no LLM judge and no network.

## Value matching (extraction fields, tool arguments)
Both sides are normalized: Unicode NFKC, trimmed, case-folded, surrounding brackets/quotes stripped.
* literal: equal; numeric expectations compare numerically (`"28"` matches `28`)
* `{"$any": [...]}`: equal to any listed literal
* `{"$contains": "..."}`: the value contains the substring (used for free-text fields such as message bodies)
* `null`: the value is null, empty, or missing

## Conversation (rubric, 6 checks per item)
| check | rule |
|---|---|
| non_empty | non-blank output |
| japanese | kana / (kana + latin + CJK) ≥ 0.2 and latin share ≤ 0.3 (rejects English and kana-less Chinese) |
| finished | the model emitted EOS within 512 new tokens |
| no_loop | no 20-character span (sampled every 10 chars) occurs ≥ 3 times |
| no_think_tag | no `<think>` / `</think>` in the answer |
| on_topic | every keyword group in `must_include_any` has at least one keyword present |

Reported: **pass rate** (all 6 checks pass), **rubric mean** (mean fraction of checks passed), per-check rates.
These checks catch the failures a small model really has (truncation, loops, wrong language, off-topic).
They do not judge helpfulness, so a high score is necessary but not sufficient.

## Extraction
The output is parsed as the first JSON object (code fences allowed). Reported: **exact rate** (all fields of an item correct),
**field accuracy** (correct fields / all fields), JSON parse rate.

## Tool calling
`<tool_call>{"name": ..., "arguments": {...}}</tool_call>` blocks are parsed from the output.
* call items: exactly one call, `name` equal, and every expected argument matches. Arguments not listed in the expectation (optional ones) are ignored.
* no-call items: no `<tool_call>` block and no stray tool tag.
* malformed output fails every metric of the item (parse, decision, name, exact): tool tags that are
  unbalanced or unclosed (e.g. `<tool_call>` with no `</tool_call>`), a block that is not JSON with a
  `name`, or `arguments` that is not a JSON object (`[]`, `null`, a number, a string, including a
  JSON-encoded string such as `"{}"`…). A missing `arguments` key
  is read as `{}`. Strict since the Phase 0 re-score (`docs/experiment-log.md`, H7).

Reported: **exact rate**, **name accuracy**, **decision accuracy** (right number of calls: 1 or 0), parse rate.

## eval_v2 (larger set)
**Kept private (owner decision 2026-12-11).** `eval_v2/` is not published, to keep it out of training data (contamination). The item files and every per-item record of an eval_v2 run (`own_records.jsonl`, `*_own_records.jsonl`, `e19_*_records.jsonl` under `results/`) stay local as ignored files (see `.gitignore`) and were removed from the published history. Aggregate results (counts and rates) stay in the repo. The tests and runners still read the files at the same paths when they are present locally. Per-item outputs of an eval_v2 run through the torch path (`eval_outputs/*.jsonl`) are not covered by these patterns; do not commit them. SHA-256 of the private files, so results stay checkable:

| File | SHA-256 |
|---|---|
| `eval_v2/conversation.jsonl` | `ebbd817b81270d9521e59d72edca6b66db36485d1a1c51ce5c4e525f3f3823d5` |
| `eval_v2/extraction.jsonl` | `723ab2d0f74a544b54fb5344cfca6f67c58f141782218ce93c33693e7a47a7c6` |
| `eval_v2/tool_calling.jsonl` | `390323b52c818ba45a57d00745c224a49801fa2e3ac638f7a43dec45e1fb2c7e` |

`eval_v2/` has the same schema and scoring rules as `eval/`, with 200 items per category
(ids `conv2-*`, `ext2-*`, `tool2-*`): 200 conversation prompts, 200 extraction texts, and 200 tool-calling
requests (170 call items, 30 no-call items) that use `tools_v2.json`.
It adds harder cases: several fields, numbers and dates that need normalization (kanji numerals, 万円, wareki, 午後),
distractor values, negation and cancellation, absent fields (null) and two-tool choices.
No item duplicates or paraphrases `eval/` or `calibration/` (checked in `tests/test_eval_v2.py`).
The v1 files are unchanged.

* Standard error at p = 0.5 is sqrt(0.25 / 200) = 0.035, i.e. about 3.5 points per category (v1: about 9-10 points).
* Not yet used for any Phase 1 verdict. First use: the E01-per-RAM-tier step.
* Run it by passing `eval_set="eval_v2"` to `origami.evals.runner.run`, or `eval_set = "eval_v2"` in a profile
  (read by `worker.py` and `ffn/row.py`). The default `"eval"` keeps the current behaviour and outputs.
