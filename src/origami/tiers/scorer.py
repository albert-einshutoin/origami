"""Log-likelihood scoring through ``llama-score`` (native/llama_score.cpp, pinned libllama).

Used for WikiText-2 PPL and for the lm-eval public tasks on a GGUF, with the model's own
tokenizer (the GGUF vocabulary). lm-eval's context/continuation split is TemplateLM's own
``_encode_pair``; BOS is added exactly when the GGUF says the model wants it (``add_bos``).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from origami.ffn.llamacpp import BIN
from origami.public import wikitext

SCORE_BIN = BIN / "llama-score"


class ScorerError(RuntimeError):
    pass


class Scorer:
    """A persistent ``llama-score`` process; use as a context manager."""

    def __init__(self, model: Path, n_ctx: int, n_gpu_layers: int = 99, threads: int = 4):
        self.args = [str(SCORE_BIN), str(model), str(n_ctx), str(n_gpu_layers), str(threads)]
        self.proc: subprocess.Popen | None = None
        self.info: dict = {}

    def __enter__(self) -> Scorer:
        self.proc = subprocess.Popen(self.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
        self.info = self.call({"op": "info"})
        return self

    def __exit__(self, *exc) -> None:
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait(timeout=60)
            self.proc = None

    def call(self, req: dict) -> dict:
        if self.proc is None:
            raise ScorerError("scorer not started")
        self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise ScorerError(f"llama-score exited (code {self.proc.poll()}) on {req.get('op')}")
        out = json.loads(line)
        if "error" in out:
            raise ScorerError(out["error"])
        return out

    def tokenize(self, text: str, add_special: bool) -> list[int]:
        return self.call({"op": "tokenize", "text": text, "add_special": add_special})["ids"]

    def score(self, ids: list[int], start: int) -> tuple[float, int, bool]:
        """Sum of log p(ids[i] | ids[:i]) for i >= start, the count, and whether all were the argmax."""
        out = self.call({"op": "score", "ids": ids, "from": start})
        return float(out["logprob"]), int(out["n"]), bool(out["greedy"])


def wikitext_ppl(scorer: Scorer, context: int, stride: int, max_windows: int) -> dict:
    """WikiText-2 PPL with the same windows as ``origami.public.wikitext`` (tokens from the GGUF vocab).

    The text is tokenized without special tokens, as in the torch harness. A model whose GGUF asks for
    BOS gets it prepended to every window (outside the window, so the scored tokens are unchanged).
    """
    ids = scorer.tokenize(wikitext.load_text(), add_special=False)
    ws = wikitext.windows(len(ids), context, stride)[: max_windows or None]
    bos = [scorer.info["bos"]] if scorer.info["add_bos"] else []
    total, scored, n_bytes = 0.0, 0, 0
    for w in ws:
        lp, n, _ = scorer.score(bos + ids[w.begin : w.end], len(bos) + w.score_from - w.begin)
        total -= lp
        scored += n
    return {"context": context, "stride": stride, "n_tokens": len(ids), "n_windows": len(ws), "n_scored": scored,
            "total_nll": total, "ppl": wikitext.perplexity(total, scored), "bos_prepended": bool(bos)}


def make_lm(scorer: Scorer):
    """An lm-eval ``TemplateLM`` backed by the scorer (log-likelihood requests only)."""
    from lm_eval.api.model import TemplateLM

    class LlamaScoreLM(TemplateLM):
        def __init__(self) -> None:
            super().__init__()
            self.scorer = scorer

        @property
        def eot_token_id(self) -> int:
            return int(scorer.info["eos"])

        @property
        def prefix_token_id(self) -> int:
            return int(scorer.info["bos"] if scorer.info["add_bos"] else scorer.info["eos"])

        def tok_encode(self, string: str, add_special_tokens: bool | None = None, **kwargs) -> list[int]:
            add = scorer.info["add_bos"] if add_special_tokens is None else add_special_tokens
            return scorer.tokenize(string, add_special=bool(add))

        def _loglikelihood_tokens(self, requests, disable_tqdm: bool = False, **kwargs) -> list[tuple[float, bool]]:
            out = []
            for key, ctx_ids, cont_ids in requests:
                lp, _, greedy = scorer.score(list(ctx_ids) + list(cont_ids), len(ctx_ids))
                out.append((lp, greedy))
                self.cache_hook.add_partial("loglikelihood", key, (lp, greedy))
            return out

        def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
            raise NotImplementedError("not used: WikiText-2 PPL is computed by wikitext_ppl")

        def generate_until(self, requests, disable_tqdm: bool = False):
            raise NotImplementedError("not used: the public tasks are log-likelihood only")

    return LlamaScoreLM()


def public_tasks(scorer: Scorer, tasks: list[str], limit: int, samples_dir: Path) -> dict:
    """Same tasks, items, n-shot and seeds as the Phase 1 public profile (D23), scored on the GGUF."""
    from lm_eval import simple_evaluate
    from lm_eval.tasks import TaskManager

    from origami.public import harness, jmmlu
    from origami.public.bench import SEED

    out = simple_evaluate(model=make_lm(scorer), tasks=harness.task_specs(tasks, TaskManager()),
                          num_fewshot=harness.NUM_FEWSHOT, limit=limit or None, log_samples=True, random_seed=SEED,
                          numpy_random_seed=SEED, torch_random_seed=SEED, fewshot_random_seed=SEED,
                          bootstrap_iters=100000)
    rows = harness.summarize(out)
    samples_dir.mkdir(parents=True, exist_ok=True)
    for task, samples in out["samples"].items():
        lines = (json.dumps(r) for r in harness.sample_rows(samples))
        (samples_dir / f"{task}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        if task == jmmlu.TASK:
            rows[task]["macro"] = jmmlu.macro_accuracy(samples)
    return rows


def public_average(rows: dict) -> float:
    """Mean plain accuracy over the tasks (the Phase 1 acc_mean)."""
    return sum(r["metrics"]["acc"]["value"] for r in rows.values()) / len(rows)
