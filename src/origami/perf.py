"""Latency / throughput benchmark with fixed prompt and output lengths.

The prompt is the first ``prompt_tokens`` tokens of a fixed self-written Japanese
text (repeated cyclically if needed), fed as raw token ids (no chat template),
so every row sees byte-identical input. Output length is forced to exactly
``output_tokens`` with ``min_new_tokens == max_new_tokens`` under greedy decoding.

Timing uses ``generate`` with a streamer: HF calls ``streamer.put`` once with the
prompt and then once per generated token after moving it to the CPU (an implicit
device sync), so the timestamp of the first generated-token ``put`` is TTFT.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass

import torch
from transformers.generation.streamers import BaseStreamer

from origami.memory import MemorySnapshot, PeakSampler
from origami.modeling import Loaded, greedy_kwargs, sync
from origami.paths import EVALS_DIR

PERF_TEXT = EVALS_DIR / "prompts" / "perf_text_ja.txt"


class _TimingStreamer(BaseStreamer):
    def __init__(self) -> None:
        self.stamps: list[float] = []
        self._seen_prompt = False

    def put(self, value: torch.Tensor) -> None:
        if not self._seen_prompt:
            self._seen_prompt = True
            return
        self.stamps.append(time.perf_counter())

    def end(self) -> None:
        pass


def prompt_ids(tokenizer, n_tokens: int) -> torch.Tensor:
    base = tokenizer(PERF_TEXT.read_text(encoding="utf-8"), add_special_tokens=False).input_ids
    reps = -(-n_tokens // len(base))
    return torch.tensor([(base * reps)[:n_tokens]], dtype=torch.long)


@dataclass(frozen=True)
class RunTiming:
    ttft_s: float
    decode_tok_s: float
    e2e_s: float


def _one_run(loaded: Loaded, ids: torch.Tensor, output_tokens: int) -> RunTiming:
    streamer = _TimingStreamer()
    attention = torch.ones_like(ids)
    sync(loaded.device)
    start = time.perf_counter()
    with torch.inference_mode():
        out = loaded.model.generate(
            input_ids=ids,
            attention_mask=attention,
            max_new_tokens=output_tokens,
            min_new_tokens=output_tokens,
            streamer=streamer,
            **greedy_kwargs(loaded.tokenizer),
        )
    sync(loaded.device)
    end = time.perf_counter()
    generated = out.shape[1] - ids.shape[1]
    if generated != output_tokens or len(streamer.stamps) != output_tokens:
        raise RuntimeError(f"expected {output_tokens} tokens, got {generated} ({len(streamer.stamps)} stamps)")
    decode_span = streamer.stamps[-1] - streamer.stamps[0]
    return RunTiming(
        ttft_s=streamer.stamps[0] - start,
        decode_tok_s=(output_tokens - 1) / decode_span if decode_span > 0 else float("nan"),
        e2e_s=end - start,
    )


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "n": len(values),
    }


def bench_case(loaded: Loaded, prompt_tokens: int, output_tokens: int, warmup: int, repeats: int) -> dict:
    ids = prompt_ids(loaded.tokenizer, prompt_tokens).to(loaded.device)
    for _ in range(warmup):
        _one_run(loaded, ids, output_tokens)
    with PeakSampler() as sampler:
        runs = [_one_run(loaded, ids, output_tokens) for _ in range(repeats)]
        during = MemorySnapshot.now()
    return {
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "warmup": warmup,
        "repeats": repeats,
        "ttft_s": summarize([r.ttft_s for r in runs]),
        "decode_tok_s": summarize([r.decode_tok_s for r in runs]),
        "e2e_s": summarize([r.e2e_s for r in runs]),
        "rss_end_bytes": during.rss,
        "peak_rss_sampled_bytes": sampler.peak_rss,
        "peak_footprint_sampled_bytes": sampler.peak_footprint,
    }
