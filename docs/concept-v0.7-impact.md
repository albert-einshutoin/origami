# Concept v0.7 (SIDA): impact of the relaxed memory target

Status: read-only analysis of [`concept-v0.7-sida.md`](concept-v0.7-sida.md), written 2026-12-11. It changes no
gate, threshold, queue item or ended verdict, reopens nothing and starts no work. Every "proposal" below is a
**proposal, owner decides**. Line numbers refer to the files at commit `a56400d`; for `concept-v0.7-sida.md` they are file lines (owner line + 2). The rule is still "drop only what
is proven wrong": a drop that was right only under 1–8 GB becomes a *candidate* for reopening, not reopened.

What changed (v0.7 §2–3, §13): the main inference target is 12–32 GB PCs and Apple Silicon Macs (Personal 12–16 GB,
Workstation 24–32 GB); 1–8 GB (Nano / Edge) is extra research; applied going forward only (v0.7 §10, l. 293).
v0.7 §2 does not prohibit external GPUs or cloud for offline work, but the standing rule is still **no paid cloud**,
and DeepSeek needs the owner's approval. Nothing here plans on cloud use.

## Usable memory (assumption for the arithmetic)

Model budget = RAM × 0.6 (E01's working convention, log l. 243, "not a gate") to RAM × 0.75 (estimate for macOS,
leaving room for the OS and other apps). KV cache for Qwen3-30B-A3B (48 layers, 4 KV heads, head dim 128, BF16;
from the public config, not re-checked here): 2 × 48 × 4 × 128 × 2 B ≈ 96 KiB per token, ≈ 0.4 GB at 4,096 tokens.

| RAM | budget at 0.6 | budget at 0.75 |
|---|---|---|
| 12 GB | 7.2 GB | 9.0 GB |
| 16 GB | 9.6 GB | 12.0 GB |
| 32 GB | 19.2 GB | 24.0 GB |

## a. Impact list

| # | Item (citation) | Rested on 1–8 GB? | Still holds under 12–32 GB? (arithmetic) | Proposal (owner decides) |
|---|---|---|---|---|
| 1 | Dropped item 1: raw 30–35B weights at 4-bit in 1–8 GB (backlog l. 151–156; criteria l. 161–162) | Yes, entirely | The statement as worded is still true. At Workstation: 30.5B plain 4-bit 15.25 GB and Q4_K_M ≈ 18.5 GB fit 32 GB (≤ 19.2–24.0 GB; + ≈ 0.4 GB KV, tight at 0.6). 35B Q4_K_M ≈ 21.2 GB fits only the 0.75 budget. At Personal (≤ 12.0 GB) neither fits. | **Keep** the drop as worded. **Re-scope candidate:** "30–35B at 4-bit resident at Workstation" is true but is the stock baseline, not a compression result (v0.7 §4, l. 122), so it is a comparator, not an area. |
| 2 | Dropped item 4, MOE30 fully resident on 1–4 GB (backlog l. 176–178; criteria l. 165) | Yes | Still true: ≈ 4.6–5.2 GB vs ≈ 2.5–3.0 GB free on 4 GB. It is now a Nano question. | **Keep** (Nano, extra research). |
| 3 | Dropped item 4, full 2-bit MOE30 resident at 8 GB (backlog l. 179–181; criteria l. 165–166) | Yes | Still true at 8 GB. At 16 GB: IQ2_XXS 8.15 GB fits (≤ 9.6–12.0); Q2_K 10.9–11.3 GB fits only at 0.75. At 12 GB: IQ2_XXS fits only at 0.75; Q2_K does not. At 32 GB both fit. | **Keep** the drop as worded (Edge). **Candidate for reopening** as "full 2-bit MOE30 resident at Personal 16 GB". |
| 4 | MOE30 narrow target "8 GB tier with NVMe" (backlog l. 145, l. 201–204; criteria l. 172–174); MOE30 state "dropped parts" (backlog l. 193–195) | Yes | The target was chosen because 8 GB was the ceiling. Under 12–32 GB, 50 % REAP + ≈ 2.3 bit (≈ 4.6–5.2 GB) and unpruned 2-bit (≈ 8.5–10 GB) are both fully resident (class A) at 16 GB; NVMe streaming (class B) is no longer needed for 30B. | **Re-scope candidate:** move the narrow target to Personal / Workstation, fully resident. The kill test (2-bit 30B vs stock 8B Q4_K_M, backlog l. 145) and its pass / fail rule are not memory-bound and stay. A stronger dense comparator that fits 16 GB (≈ 14B at Q4_K_M ≈ 8.5 GB) is a possible addition, not proposed as a threshold. |
| 5 | P5 "large MoE" wording (backlog l. 11–13) | Yes (its "1–8 GB" clause) | True as worded; it points to items 1 and 4. | **Keep**; update its pointer only if the owner re-scopes item 4. |
| 6 | E01 per-tier candidate exclusions: Qwen3.5-9B "cannot fit T8" (log l. 258); Gemma 4 E2B "no tier needs them" (l. 259) | Yes | Recorded and correct for T1–T8. Qwen3.5-9B Q4_K_M ≈ 5.5 GB fits every Personal budget. | **Keep** E01 as recorded. A Personal / Workstation tier step would be a **new pre-registered step**, not a reopening. |
| 7 | E01 fit convention 0.6 × RAM (log l. 243) and RAM tiers (criteria l. 145–149) | Defines it | Recorded; the request says they stay. The 0.6 factor came from phone OS limits. | **Keep.** A Mac / PC factor for any new step is for the owner to set (no value proposed). |
| 8 | Editor notes, 2026-12-11 re-review (concept-v0.1 l. 264, 548 incl. the `--ram-budget 4GiB` 30B example; concept-update-v0.2 l. 365, 511, 569; concept-update-v0.3 l. 330) | Yes | True as worded (they restate items 1, 2, 3). | **Keep**; if the owner re-scopes item 4, add one dated pointer to this file. |
| 9 | Owner bodies naming 1–8 GB as the goal (concept-v0.1 l. 409; concept-update-v0.5 l. 720, 819; concept-v0.6-hria l. 1253) | Yes | Superseded going forward by v0.7 §1 (l. 24) and §12 (l. 319); owner text stays verbatim. | **Keep** unchanged. |
| 10 | R09 expert LRU cache at 25 % (backlog l. 121) | No (a hit-rate test) | Holds. Its use for MOE30 streaming matters less if item 4 is re-scoped to class A; for 70–120B (see b) streaming is class B, not compression (v0.7 §4). | **Keep.** |
| 11 | Dropped items 2 (R04), 3 ("10.6×"), 5 (R22) and item 4's R25 prefix-KV claim (backlog l. 157–175, 182) | No | Not memory-based; unchanged. | **Keep.** |
| 12 | Ended list (backlog l. 218–238), Gates 1–3, plain 4-bit comparator, QR, floors, R01 pre-registration | No | Unchanged (v0.7 §10, l. 293; §13, l. 337). | **Keep.** |

No other memory-based narrowing was found in research-backlog.md, experiment-log.md, success-criteria.md or
concept v0.1–v0.6 (searched for "GB", "1〜8", "tier", "ram-budget"). The log's batch-size note (l. 84) is about disk
swap, not the target.

## b. Large-model sizes (estimates)

Formula: bytes ≈ params × bpw ÷ 8. BF16 = 16 bpw, Q8_0 ≈ 8.5 bpw, Q4_K_M ≈ 4.85 bpw (the backlog uses 4.5–4.85;
real files vary with the tensor mix). Download size ≈ disk size. GB = 10⁹ B, GiB = 2³⁰ B. **Estimates, not
measured.** v0.7 names no specific MoE model (only "大型MoE", §11); Qwen3-30B-A3B is the one the backlog names.

| Model | BF16 GB (GiB) | Q8_0 GB (GiB) | Q4_K_M GB (GiB) | Q4_K_M fully resident at 32 GB? |
|---|---|---|---|---|
| 30B dense | 60.0 (55.9) | 31.9 (29.7) | 18.2 (16.9) | yes, tight at 0.6 |
| Qwen3-30B-A3B (30.5B MoE) | 61.0 (56.8) | 32.4 (30.2) | 18.5 (17.2) | yes, tight at 0.6 |
| 70B | 140.0 (130.4) | 74.4 (69.3) | 42.4 (39.5) | no (class B / C only) |
| 80B | 160.0 (149.0) | 85.0 (79.2) | 48.5 (45.2) | no |
| 120B | 240.0 (223.5) | 127.5 (118.7) | 72.8 (67.8) | no |

**Analysis without loading the whole model.** Yes, for weights-only work:
- Safetensors: each shard has a JSON header with tensor offsets, and `model.safetensors.index.json` maps tensors to
  shards. `safe_open` (mmap) reads one tensor at a time, so peak RAM is one tensor or one layer: one Qwen3-30B-A3B
  expert is 3 × 2,048 × 768 × 2 B ≈ 9.4 MB, all 128 experts of a layer ≈ 1.2 GB (BF16); one 70B dense FFN layer
  (8,192 × 28,672, Llama-style) ≈ 1.4 GB.
- GGUF: the header lists every tensor's type and offset; `gguf-py`'s reader memory-maps the file, so a tensor is read
  without loading the rest (it is already quantized, so it suits analysis of the shipped quant, not of BF16).
- Disk is the limit, not RAM: the file must be on disk. Downloading only the shards that hold the chosen layers cuts
  this, but shards do not align with layers. HTTP range reads of single tensors are possible in principle; not tried.
- Activation-based analysis (Grams, routing traces) needs a forward pass, i.e. a model run; at 70–120B that is
  class B / C on this machine and is out of scope here.

## c. Storage needs

Free now (checked 2026-12-11): Satechi ≈ 26 GiB (98 % full); internal ≈ 42 GiB, but caches go to Satechi and work
stops if internal free space drops below 10 GiB, so the internal disk is not planned for. **Nothing large is
downloaded until the owner provides storage.** Nothing was downloaded for this note.

| Step (none is queued by this note) | Needs (estimate) | Fits 26 GiB now? | Extra storage needed |
|---|---|---|---|
| MOE30 kill test as already written (IQ2_XXS 8.15 + 8B Q4_K_M ≈ 5 + 4B Q4_K_M ≈ 2.5 GB) | ≈ 15.7 GB (14.6 GiB) | yes, leaves ≈ 11 GiB | none, but little headroom |
| 30B-class layer / expert analysis, BF16, selected shards only | ≈ 10–20 GiB | partly | ≈ 0–10 GiB |
| 30B-class analysis, full BF16 | ≈ 57 GiB + ≈ 10 % work space | no | ≈ 40 GiB |
| 30B-class compression experiment (BF16 source + Q4_K_M reference + 1–2 candidates) | ≈ 57 + 17 + 17–34 ≈ 90–110 GiB | no | ≈ 70–90 GiB |
| 70–80B analysis, full BF16 | ≈ 130–150 GiB | no | ≈ 110–130 GiB |
| 70–80B compression experiment | ≈ 220–260 GiB | no | ≈ 200–240 GiB |
| 120B analysis, full BF16 | ≈ 225 GiB | no | ≈ 200 GiB |
| 120B compression experiment | ≈ 350–400 GiB | no | ≈ 330–380 GiB |

v0.7 §13 (l. 338) asks for a separate pre-registration for large-model work, and §11 (l. 315) asks for storage,
licence and compute to be checked first. Both are owner steps; this note only sizes them. FITQ / TensorFold (§8)
are being researched separately and are not covered here.
