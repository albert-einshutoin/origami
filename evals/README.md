# Evals

All data in this directory was written for this project (no third-party datasets).

| path | purpose |
|---|---|
| `eval/conversation.jsonl` | 25 Japanese daily-conversation prompts with keyword groups |
| `eval/extraction.jsonl` | 25 Japanese texts, a key schema, and expected field values |
| `eval/tool_calling.jsonl` | 28 requests (24 should call exactly one tool, 4 should call none) |
| `tools.json` | tool library (JSON schema) passed via Qwen3's chat template `tools=` |
| `calibration/*.jsonl` | **separate** 15+15+15 items with reference answers, used only for activation capture |
| `prompts/perf_text_ja.txt` | fixed text whose first N tokens are the perf-benchmark prompt |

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
