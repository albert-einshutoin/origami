"""The one training loop both trained arms share, with checkpoint and resume.

Equal budget: both arms run the same ``Budget`` (steps x batch x sequence length tokens) over the same train
sequences in the same order (``data.step_chunks``). A checkpoint holds everything the next step depends on: the
trainable tensors, optimizer states, the Lagrange multipliers and the step log. Data order and gate noise are
pure functions of (seed, step), so they need no state. The file is replaced atomically. Each checkpoint carries
the run id (``run.run_id``: the environment and inputs it was made under) and is refused under any other id, so a
checkpoint from another run with the same constants is never resumed.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch

from origami.r13 import config, data


@dataclass(frozen=True)
class Budget:
    steps: int = config.STEPS
    batch: int = config.BATCH
    micro_batch: int = config.MICRO_BATCH
    seq_len: int = config.SEQ_LEN
    warmup: int = config.WARMUP
    clip: float = config.CLIP
    checkpoint_every: int = config.CHECKPOINT_EVERY

    def __post_init__(self) -> None:
        if self.batch % self.micro_batch:
            raise ValueError(f"batch {self.batch} is not a multiple of micro-batch {self.micro_batch}")

    @property
    def tokens(self) -> int:
        return self.steps * self.batch * self.seq_len


@dataclass
class Spec:
    """What one arm trains. ``main`` gets the warmup; ``others`` (e.g. multipliers) run at their own fixed lr."""

    params: dict[str, torch.nn.Parameter]
    main: torch.optim.Optimizer
    others: dict[str, torch.optim.Optimizer] = field(default_factory=dict)
    extra_modules: dict[str, torch.nn.Module] = field(default_factory=dict)  # state saved with the checkpoint
    before_micro: Callable[[int, int], None] = lambda step, micro: None
    extra_loss: Callable[[int], tuple[torch.Tensor, dict]] | None = None


class NonFinite(RuntimeError):
    """A loss or gradient norm was not finite; the run cannot give a verdict."""


def save(path: Path, state: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def checkpoint_state(arm: str, run_id: str, step: int, spec: Spec, log: list[dict]) -> dict:
    return {"arm": arm, "run_id": run_id, "step": step,
            "params": {k: p.detach().to("cpu").clone() for k, p in spec.params.items()},
            "main": spec.main.state_dict(), "others": {k: o.state_dict() for k, o in spec.others.items()},
            "extra_modules": {k: m.state_dict() for k, m in spec.extra_modules.items()}, "log": log}


def restore(path: Path, arm: str, run_id: str, spec: Spec) -> tuple[int, list[dict]]:
    """Next step and the log so far; 0 and [] if there is no checkpoint. Refuses another arm's or run's file."""
    if not path.exists():
        return 0, []
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("arm") != arm or state.get("run_id") != run_id:
        raise ValueError(f"{path.name}: checkpoint is for arm {state.get('arm')!r} / run {state.get('run_id')}, "
                         f"not {arm!r} / {run_id}")
    if set(state["params"]) != set(spec.params):
        raise ValueError(f"{path.name}: checkpoint tensors differ from the arm's trainable tensors")
    with torch.no_grad():
        for k, p in spec.params.items():
            p.copy_(state["params"][k].to(p.device))
    spec.main.load_state_dict(state["main"])
    for k, o in spec.others.items():
        o.load_state_dict(state["others"][k])
    for k, m in spec.extra_modules.items():
        m.load_state_dict(state["extra_modules"][k])
    return int(state["step"]), list(state["log"])


def train(model, ids: list[int], arm: str, spec: Spec, ckpt: Path, run_id: str, budget: Budget = Budget(),
          seed: int = config.SEED) -> list[dict]:
    """Run (or finish) ``budget.steps`` optimizer steps; returns the per-step log.

    A checkpoint at the last step restores the final tensors and log without another step."""
    model.eval()  # Qwen3 has no dropout; eval keeps it that way
    model.requires_grad_(False)
    for p in spec.params.values():
        p.requires_grad_(True)
    n = data.n_chunks(len(ids), budget.seq_len)
    accum = budget.batch // budget.micro_batch
    base_lr = [g["lr"] for g in spec.main.param_groups]
    device = next(iter(spec.params.values())).device
    start, log = restore(ckpt, arm, run_id, spec)
    for step in range(start, budget.steps):
        warm = min(1.0, (step + 1) / budget.warmup) if budget.warmup else 1.0
        for g, lr in zip(spec.main.param_groups, base_lr):
            g["lr"] = lr * warm
        for o in (spec.main, *spec.others.values()):
            o.zero_grad(set_to_none=True)
        x = torch.from_numpy(data.batch_ids(ids, data.step_chunks(step, n, seed, budget.batch), budget.seq_len))
        ce_total, loss_total, extra_info = 0.0, 0.0, {}
        for micro in range(accum):
            spec.before_micro(step, micro)
            xb = x[micro * budget.micro_batch:(micro + 1) * budget.micro_batch].to(device)
            loss = model(input_ids=xb, labels=xb).loss
            ce_total += float(loss.detach()) / accum
            if spec.extra_loss is not None:
                extra, extra_info = spec.extra_loss(step)
                loss = loss + extra
            loss_total += float(loss.detach()) / accum
            (loss / accum).backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(list(spec.params.values()), budget.clip))
        if not (math.isfinite(loss_total) and math.isfinite(grad_norm)):
            raise NonFinite(f"arm {arm} step {step}: loss {loss_total}, grad norm {grad_norm}")
        spec.main.step()
        for o in spec.others.values():
            o.step()
        log.append({"step": step, "ce": ce_total, "loss": loss_total, "grad_norm": grad_norm, "lr_scale": warm,
                    **extra_info})
        if (step + 1) % budget.checkpoint_every == 0 or step + 1 == budget.steps:
            save(ckpt, checkpoint_state(arm, run_id, step + 1, spec, log))
    for p in spec.params.values():
        p.requires_grad_(False)
    return log
