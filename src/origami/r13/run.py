"""R13 kill test runner for Colab (docs/experiment-log.md, "R13 pre-registration").

One output folder holds everything: the environment record (written first), input sha256s, the LS fit, training
checkpoints and logs, raw per-window rows per arm, the statistics and verdict, and a manifest of every file's
sha256. Each stage writes its output atomically and is skipped when that output exists, so a cut-off session
resumes by running the same command on the same folder. A resume in a different environment (GPU type, CUDA,
torch or package versions, commit, registered constants) is refused: that folder is abandoned and a new run starts
from nothing in a new folder.

Binding: the run id is the sha256 of env.json's must-match fields and inputs.json. Every artifact the runner may
reuse (LS fit and maps, checkpoints, adapter, gates, L0 maps, training records, facts) carries it, and rows are
bound to their facts by sha256 and name their arm; a reused file with another id or arm is refused. A folder whose
env.json or inputs.json is gone while later outputs exist is refused, never re-recorded, and a finished manifest is
checked before anything is reused or rewritten.

Refusals come first: ``Runner.verify`` makes every check the files on disk allow before the session is logged or
anything is written (``run_session``). A finished folder logs its session only after it finished again, and a
rebuilt file that differs from manifest.json is never put in place.

    python -m origami.r13.run --out <folder> --commit <40-hex commit the notebook pinned>
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch

from origami.ffn import q5, rawgram, variants
from origami.paths import PROJECT_ROOT
from origami.public import wikitext
from origami.r13 import config, data, gates, lora, stats, train

PACKAGES = ("torch", "transformers", "tokenizers", "safetensors", "huggingface-hub", "numpy", "scipy", "pyarrow",
            "psutil")
MUST_MATCH = ("gpu_name", "gpu_capability", "cuda", "cudnn", "torch", "python", "packages", "commit",
              "config_digest", "determinism", "device")
MODEL_FILES = ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json",
               "tokenizer_config.json", "vocab.json", "merges.txt")
SHA_RE = re.compile(r"[0-9a-f]{40}")
APPEND_ONLY = ("sessions.jsonl",)  # grows every session, so the manifest check skips it
# Each trained arm's files in the order they are written; the last marks the arm complete. All of them are rebuilt
# together from the arm's final checkpoint.
TRAINED = {"lora": ("lora/train.json", "lora/adapter.safetensors"),
           "l0": ("l0/gates.safetensors", "l0/train.json", "l0/maps.safetensors")}
CKPT = {a: f"ckpt/{a}.pt" for a in TRAINED}
LS_FILES = ("ls/fit.json", "ls/maps.safetensors")
RECORDS = ("ls/fit.json", "lora/train.json", "l0/train.json", *(f"facts/{a}.json" for a in config.ARMS))
TENSORS = ("ls/maps.safetensors", "lora/adapter.safetensors", "l0/gates.safetensors", "l0/maps.safetensors")
ROWS = tuple(f"rows/{a}.jsonl" for a in config.ARMS)
# Everything a finished folder must hold before its manifest is written; all but env.json and inputs.json carry
# the run id.
EVIDENCE = ("env.json", "inputs.json", *RECORDS, *TENSORS, *CKPT.values(), *ROWS)


class EnvironmentMismatch(RuntimeError):
    """The folder was started in another environment; it cannot be resumed here."""


# ---- records -------------------------------------------------------------------------------------------------

def config_dict() -> dict:
    return {k: v for k, v in vars(config).items() if k.isupper() and isinstance(v, (int, float, str, tuple))}


def config_digest() -> str:
    return hashlib.sha256(json.dumps(config_dict(), sort_keys=True).encode()).hexdigest()


def determinism(device: str) -> dict:
    """Set and return the determinism settings; CUDA needs CUBLAS_WORKSPACE_CONFIG before CUDA starts."""
    if device == "cuda" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("set CUBLAS_WORKSPACE_CONFIG=:4096:8 before importing torch (the notebook's first cell)")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return {"use_deterministic_algorithms": True, "cudnn_deterministic": True, "cudnn_benchmark": False,
            "tf32": False, "float32_matmul_precision": "highest", "dtype": "float32",
            "attn_implementation": config.ATTN_IMPLEMENTATION,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "seed": config.SEED}


def _cmd(args: list[str], cwd: Path = PROJECT_ROOT) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, check=True, cwd=cwd).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def git_commit() -> tuple[str, bool]:
    """(HEAD, clean) of the checkout this package runs from."""
    return _cmd(["git", "rev-parse", "HEAD"]), _cmd(["git", "status", "--porcelain"]) == ""


def environment(device: str, commit: str, det: dict) -> dict:
    cuda = device == "cuda"
    return {
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if cuda else None,
        "gpu_capability": list(torch.cuda.get_device_capability(0)) if cuda else None,
        "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory if cuda else None,
        "driver": _cmd(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]) if cuda else None,
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if cuda else None,
        "torch": torch.__version__, "python": platform.python_version(), "platform": platform.platform(),
        "packages": {p: importlib.metadata.version(p) for p in PACKAGES},
        "colab": "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ,
        "commit": commit, "config": config_dict(), "config_digest": config_digest(), "determinism": det,
        "model": config.MODEL, "model_revision": config.REVISION,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def files(out: Path) -> list[str]:
    """The folder's finished files (unfinished ``.tmp`` files are not outputs), relative to it."""
    if not out.exists():
        return []
    return sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file() and not p.name.endswith(".tmp"))


def manifest(out: Path) -> dict:
    return {f: sha256_file(out / f) for f in files(out) if f != "manifest.json"}


def run_id(out: Path) -> str:
    """Identity of a run: its environment's must-match fields and its inputs record."""
    env = json.loads((out / "env.json").read_text())
    inputs = json.loads((out / "inputs.json").read_text())
    blob = json.dumps({"env": {k: env.get(k) for k in MUST_MATCH}, "inputs": inputs}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


# ---- model I/O (replaced by fakes in the CPU tests) ----------------------------------------------------------

def load_model(device: str):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(config.MODEL, revision=config.REVISION, dtype=torch.float32,
                                                 attn_implementation=config.ATTN_IMPLEMENTATION)
    return model.to(device).eval()


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(config.MODEL, revision=config.REVISION)


def model_files() -> dict[str, str]:
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(config.MODEL, revision=config.REVISION, allow_patterns=list(MODEL_FILES)))
    return {name: sha256_file(root / name) for name in MODEL_FILES if (root / name).exists()}


def split_ids(tokenizer) -> dict[str, list[int]]:
    return {s: list(tokenizer(data.read_text(data.fetch(s)), add_special_tokens=False)["input_ids"])
            for s in data.SPLITS}


# ---- the run -------------------------------------------------------------------------------------------------

@dataclass
class Runner:
    out: Path
    device: str
    env: dict
    ids: dict[str, list[int]]
    load: Callable[[], torch.nn.Module]
    budget: train.Budget = field(default_factory=train.Budget)
    k: int = config.K
    layers: tuple[int, ...] = config.LAYERS
    gram_fit_tokens: int = config.GRAM_FIT_TOKENS
    grid: stats.Grid = field(default_factory=stats.registered_grid)
    log: Callable[[str], None] = print

    def __post_init__(self) -> None:
        self.run_id = run_id(self.out)
        self.old: dict | None = None  # the earlier manifest, once verify() checked it

    def _refuse(self, why: str) -> EnvironmentMismatch:
        return EnvironmentMismatch(f"{self.out.name}: {why}; leave the folder as abandoned and start a new one")

    # -- bound artifacts --------------------------------------------------------------------------------------
    def _check(self, found: str | None, path: Path) -> None:
        if found != self.run_id:
            raise self._refuse(f"{path.relative_to(self.out)} belongs to run {found}, not {self.run_id}")

    def _read_record(self, path: Path) -> dict | None:
        if not path.exists():
            return None
        rec = json.loads(path.read_text())
        self._check(rec.get("run_id"), path)
        return rec

    def _put(self, path: Path, write: Callable[[Path], None]) -> None:
        """Write atomically; in a finished folder a file listed in manifest.json must come back byte for byte, or
        it is not put in place (its tmp is removed) and the folder is refused."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        write(tmp)
        want = (self.old or {}).get(str(path.relative_to(self.out)))
        if want is not None and sha256_file(tmp) != want:
            tmp.unlink()
            raise self._refuse(f"rebuilding changed {path.relative_to(self.out)}; manifest.json is left as it was")
        os.replace(tmp, path)

    def _write_record(self, path: Path, rec: dict) -> None:
        text = json.dumps({**rec, "run_id": self.run_id}, indent=1, sort_keys=True) + "\n"
        self._put(path, lambda tmp: tmp.write_text(text))

    def _check_tensors(self, path: Path) -> None:
        from safetensors import safe_open

        with safe_open(str(path), framework="pt") as f:
            self._check((f.metadata() or {}).get("run_id"), path)

    def _load_tensors(self, path: Path) -> dict[str, torch.Tensor]:
        from safetensors.torch import load_file

        self._check_tensors(path)
        return load_file(str(path))

    def _save_tensors(self, path: Path, tensors: dict[str, torch.Tensor]) -> None:
        from safetensors.torch import save_file

        cpu = {k: v.detach().to("cpu").contiguous() for k, v in tensors.items()}
        self._put(path, lambda tmp: save_file(cpu, str(tmp), metadata={"run_id": self.run_id}))

    def _ckpt_step(self, arm: str) -> int:
        """The step of this run's checkpoint of ``arm`` (refusing another run's or arm's file)."""
        path = self.out / CKPT[arm]
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state.get("arm") != arm:
            raise self._refuse(f"{CKPT[arm]} is a checkpoint of arm {state.get('arm')!r}")
        self._check(state.get("run_id"), path)
        return int(state["step"])

    def _bound_rows(self, arm: str) -> list[dict]:
        """An arm's rows, after checking they are the file its facts recorded and both name this arm."""
        path, fpath = self.out / "rows" / f"{arm}.jsonl", self.out / "facts" / f"{arm}.json"
        facts = self._read_record(fpath)
        if facts is None or facts.get("rows_sha256") != sha256_file(path):
            raise self._refuse(f"rows/{arm}.jsonl is not the file facts/{arm}.json recorded")
        rows = read_rows(path)
        if facts.get("arm") != arm or any(r.get("arm") != arm for r in rows):
            raise self._refuse(f"rows/{arm}.jsonl or facts/{arm}.json holds another arm's results")
        return rows

    def trained(self, arm: str) -> bool:
        """Whether a trained arm is complete: all its files exist (the last one is written last).

        A session cut before the last file leaves the arm incomplete, and the next call rebuilds all of them from
        the final checkpoint without another step; verify() refuses an arm that has records but no final
        checkpoint, so this never restarts training from step 0 under existing records."""
        return all((self.out / rel).exists() for rel in TRAINED[arm])

    # -- refusals before anything is written ------------------------------------------------------------------
    def verify(self) -> None:
        """Every refusal the files on disk allow, made before this session writes anything.

        Checks the earlier manifest, the run id of every bound file present, the arm and sha256 binding of every
        rows file, that rows are not shared between arms, that what cannot be rebuilt is present (the LS fit and
        maps once anything used them, a trained arm's final checkpoint once the arm has any record), that every
        facts file present names its own arm (with or without its rows), and that an existing stats.json equals the
        statistics of its rows once every rows file, facts file and train.json is present (no tensor is needed)."""
        self.old = self.finished()
        present = set(files(self.out))
        for rel in RECORDS:
            if rel in present:
                rec = self._read_record(self.out / rel)
                arm = rel.removeprefix("facts/").removesuffix(".json")
                if rel.startswith("facts/") and rec.get("arm") != arm:  # also when its rows are not written yet
                    raise self._refuse(f"{rel} holds another arm's results (arm {rec.get('arm')!r})")
        for rel in TENSORS:
            if rel in present:
                self._check_tensors(self.out / rel)
        for arm, rel in CKPT.items():
            if rel in present:
                self._ckpt_step(arm)
        rows = {a: self._bound_rows(a) for a in config.ARMS if f"rows/{a}.jsonl" in present}
        shas = [stats.rows_sha256(r) for r in rows.values()]
        if len(set(shas)) != len(shas):
            raise self._refuse("two arms hold the same rows")
        ls_users = {"rows/ls.jsonl", "facts/ls.json", "rows/lora.jsonl", "facts/lora.json", CKPT["lora"],
                    *TRAINED["lora"]}
        if (present & ls_users or "ls/maps.safetensors" in present) and not set(LS_FILES) <= present:
            raise self._refuse(f"{' and '.join(f for f in LS_FILES if f not in present)} missing, but used")
        for arm, written in TRAINED.items():
            records = {*written, f"rows/{arm}.jsonl", f"facts/{arm}.json"} & present
            if records and (CKPT[arm] not in present or self._ckpt_step(arm) != self.budget.steps):
                raise self._refuse(f"{arm} has {min(records)} but no final checkpoint to rebuild it from")
        # The statistics need only rows, facts and each train.json, never a tensor, so a differing stats.json is
        # refused here, before a session line or any rebuilt adapter, gates or maps.
        if "stats.json" in present and len(rows) == len(config.ARMS) and \
                all(f"{a}/train.json" in present for a in TRAINED):
            self._check_stats(self._result(rows))

    def _check_stats(self, result: dict) -> None:
        spath = self.out / "stats.json"
        if spath.exists() and json.loads(spath.read_text()) != json.loads(json.dumps(result)):
            raise self._refuse("stats.json differs from the statistics of its own rows")

    def _check_evidence(self) -> None:
        missing = [f for f in EVIDENCE if not (self.out / f).exists()]
        if missing:
            raise self._refuse(f"{', '.join(missing)} missing before the manifest")
        for rel in RECORDS:
            self._read_record(self.out / rel)
        for rel in TENSORS:
            self._check_tensors(self.out / rel)
        for arm, rel in CKPT.items():
            if self._ckpt_step(arm) != self.budget.steps:
                raise self._refuse(f"{rel} is not the final checkpoint")

    # -- activation + LS --------------------------------------------------------------------------------------
    def ls_maps(self) -> dict[str, torch.Tensor]:
        path = self.out / "ls" / "maps.safetensors"
        if path.exists():
            if self._read_record(self.out / "ls" / "fit.json") is None:
                raise self._refuse("ls/maps.safetensors without ls/fit.json")
            return self._load_tensors(path)
        model = self.load()
        n = model.config.intermediate_size
        fit = rawgram.accumulate(model.model, self.ids["train"][:self.gram_fit_tokens], list(self.layers), n,
                                 self.device, config.GRAM_WINDOW)
        hold = rawgram.accumulate(model.model, self.ids["validation"], list(self.layers), n, self.device,
                                  config.GRAM_WINDOW)
        weights = {i: tuple(getattr(model.model.layers[i].mlp, p).weight.detach().to("cpu", torch.float64)
                            for p in ("gate_proj", "up_proj", "down_proj")) for i in self.layers}
        res = q5.fit(weights, fit["grams"], fit["grams"], hold["grams"], self.k, config.RIDGE_GRID)
        maps = {}
        for i in self.layers:
            maps[f"layer_{i:02d}.index"] = res["index"][i].to(torch.int64)
            maps[f"layer_{i:02d}.down"] = res["maps"][i].double()
        self._write_record(self.out / "ls" / "fit.json", {
            "ridge": res["ridge"], "table": res["table"], "fit_tokens": fit["n_tokens"],
            "fit_windows": fit["n_windows"], "holdout_tokens": hold["n_tokens"], "holdout_windows": hold["n_windows"]})
        self._save_tensors(path, maps)
        return maps

    # -- arms -------------------------------------------------------------------------------------------------
    def arm_model(self, arm: str):
        model = self.load()
        if arm == "base":
            return model
        if arm == "l0":
            return self.l0(model)
        variants.apply_maps(model, list(self.layers), self.ls_maps())
        return self.lora(model) if arm == "lora" else model

    def lora(self, model):
        adapters = lora.attach(model, self.layers)
        params = {f"{k}.{p}": getattr(m, p) for k, m in adapters.items() for p in ("lora_a", "lora_b")}
        rec, path = (self.out / rel for rel in TRAINED["lora"])
        if self.trained("lora"):
            self._read_record(rec)
            saved = self._load_tensors(path)
            with torch.no_grad():
                for k, p in params.items():
                    p.copy_(saved[k].to(p.device))
        else:
            spec = train.Spec(params, torch.optim.AdamW(list(params.values()), lr=config.LORA_LR, weight_decay=0.0))
            steps = self.train("lora", model, spec)
            self._write_record(rec, {"tokens": self.budget.tokens, "steps": self.budget.steps, "log": steps})
            self._save_tensors(path, params)  # last: the adapter marks the arm complete
        lora.merge(model, self.layers)
        return model

    def l0(self, model):
        gpath, rec, path = (self.out / rel for rel in TRAINED["l0"])
        if not self.trained("l0"):
            gs, spec = l0_spec(model, self.layers, self.k, self.budget.steps, self.device)
            steps = self.train("l0", model, spec)
            maps, facts = gates.final_maps(model, gs, self.k)
            gates.detach(model, gs)
            self._save_tensors(gpath, spec.params)
            self._write_record(rec, {"tokens": self.budget.tokens, "steps": self.budget.steps, "log": steps,
                                     "final": facts})
            self._save_tensors(path, maps)  # last: the maps mark the arm complete
        variants.apply_maps(model, list(self.layers), self._load_tensors(path))
        return model

    def train(self, arm: str, model, spec: train.Spec) -> list[dict]:
        ckpt = self.out / CKPT[arm]
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        (self.out / arm).mkdir(parents=True, exist_ok=True)
        self.log(f"train {arm}: {self.budget.steps} steps, {self.budget.tokens} tokens")
        return train.train(model, self.ids["train"], arm, spec, ckpt, self.run_id, self.budget)

    # -- scoring ----------------------------------------------------------------------------------------------
    def score(self, arm: str) -> list[dict]:
        path, fpath = self.out / "rows" / f"{arm}.jsonl", self.out / "facts" / f"{arm}.json"
        if path.exists():
            rows = self._bound_rows(arm)
            if arm in TRAINED and not self.trained(arm):
                self.arm_model(arm)  # scored, but cut before the last training file: rebuild from the checkpoint
            return rows
        model = self.arm_model(arm)
        model.eval()
        test = torch.tensor(self.ids["test"], dtype=torch.long)
        rows = []
        for j, w in enumerate(data.scoring_windows(len(test))):
            nll, n = wikitext.window_nll(model, test, w)
            rows.append({"arm": arm, "window": j, "begin": w.begin, "end": w.end, "score_from": w.score_from,
                         "nll": nll, "n": n, "mean_nll": nll / n})
        kept = {str(i): int(model.model.layers[i].mlp.down_proj.weight.shape[1]) for i in self.layers}
        self._write_record(fpath, {
            "arm": arm, "kept": kept, "params": variants.param_counts(model, list(self.layers)),
            "n_windows": len(rows), "ppl": stats.pooled_ppl(rows), "rows_sha256": stats.rows_sha256(rows)})
        text = stats.rows_text(rows)
        self._put(path, lambda tmp: tmp.write_text(text))
        del model
        if self.device == "cuda":
            torch.cuda.empty_cache()
        self.log(f"scored {arm}: {len(rows)} windows, PPL {stats.pooled_ppl(rows):.4f}")
        return rows

    def finished(self) -> dict | None:
        """The manifest of an earlier finish, after checking every listed file that still exists against it."""
        path = self.out / "manifest.json"
        if not path.exists():
            return None
        old = json.loads(path.read_text())
        changed = sorted(f for f, h in old.items()
                         if f not in APPEND_ONLY and (self.out / f).exists() and sha256_file(self.out / f) != h)
        if changed:
            raise self._refuse(f"{', '.join(changed)} changed since manifest.json was written")
        return old

    def _result(self, rows: dict[str, list[dict]]) -> dict:
        facts = {a: self._read_record(self.out / "facts" / f"{a}.json") for a in config.ARMS}
        for a in TRAINED:
            rec = self._read_record(self.out / a / "train.json")
            facts[a]["tokens"] = rec["tokens"]
            contiguous = [r["step"] for r in rec["log"]] == list(range(rec["steps"]))
            facts[a]["steps"] = rec["steps"] if contiguous else None
        facts["inputs_match_pins"] = (self.out / "inputs.json").exists()  # record_inputs compared it this session
        facts["single_environment"] = True  # start() refused another environment; every reused file has this run id
        return stats.verdict(rows, facts, self.layers, self.k, self.grid)

    def finish(self) -> dict:
        self.verify()
        rows = {a: self.score(a) for a in config.ARMS}
        self._check_evidence()
        result = self._result(rows)
        self._check_stats(result)
        text = json.dumps(result, indent=1, sort_keys=True) + "\n"
        self._put(self.out / "stats.json", lambda tmp: tmp.write_text(text))
        new = manifest(self.out)
        if self.old is not None:
            changed = sorted(f for f, h in self.old.items() if f not in APPEND_ONLY and new.get(f) != h)
            if changed:
                raise self._refuse(f"rebuilding changed {', '.join(changed)}; manifest.json is left as it was")
        write_json(self.out / "manifest.json", new)
        return result


def l0_spec(model, layers: tuple[int, ...], k: int, steps: int, device: str) -> tuple[dict, train.Spec]:
    """Attach the gates and build arm "l0"'s training spec (gates, multipliers, noise, keep constraint)."""
    gs = gates.attach(model, layers)
    lag = gates.Lagrangian(layers).to(device)
    params = {f"layer_{i:02d}.log_alpha": g.log_alpha for i, g in gs.items()}

    def before(step: int, micro: int) -> None:
        gates.set_sampled(model, gs, gates.noise_seed(step, micro))

    def extra(step: int) -> tuple[torch.Tensor, dict]:
        target = gates.target_keep(step, steps, k / model.config.intermediate_size)
        keep = {str(i): float(g.expected_keep().detach()) for i, g in gs.items()}
        return lag(gs, target), {"target": target, "expected_keep": keep}

    spec = train.Spec(params, torch.optim.AdamW(list(params.values()), lr=config.GATE_LR, weight_decay=0.0),
                      others={"lagrangian": torch.optim.AdamW(lag.parameters(), lr=config.LAMBDA_LR,
                                                              weight_decay=0.0, maximize=True)},
                      extra_modules={"lagrangian": lag}, before_micro=before, extra_loss=extra)
    return gs, spec


def start(out: Path, env: dict) -> bool:
    """Write the environment record first, or check it on resume; returns whether this session resumes.

    A new run needs an empty folder. A folder with any output but no env.json has lost its record, so the
    environment its outputs came from is unknown: it is refused, never re-recorded."""
    path = out / "env.json"
    if path.exists():
        first = json.loads(path.read_text())
        diff = sorted(k for k in MUST_MATCH if first.get(k) != env.get(k))
        if diff:
            raise EnvironmentMismatch(f"{out.name} was started in another environment ({', '.join(diff)}); "
                                      "leave it as abandoned and start a new folder")
        return True
    present = files(out)
    if present:
        raise EnvironmentMismatch(f"{out.name} holds {present[0]} (and {len(present) - 1} more) but no env.json; "
                                  "leave it as abandoned and start a new folder")
    write_json(path, env)
    return False


def record_inputs(out: Path, ids: dict[str, list[int]], model_files: dict[str, str],
                  test_tokens: int = config.TEST_TOKENS) -> None:
    """Write inputs.json on the first session; on a resume the token ids and model files must be identical.

    Only env.json may precede it (a session cut right after start); with any other output and no inputs.json
    the inputs those outputs came from are unknown, and the folder is refused. The first session also refuses a
    test split of any length but the registered one (``test_tokens``; the CPU tests pass their own)."""
    rec = {"data": data.manifest(), "ids_sha256": {s: data.ids_sha256(v) for s, v in ids.items()},
           "n_tokens": {s: len(v) for s, v in ids.items()}, "model_files_sha256": model_files}
    path = out / "inputs.json"
    if not path.exists():
        later = [f for f in files(out) if f != "env.json"]
        if later:
            raise EnvironmentMismatch(f"{out.name} holds {later[0]} (and {len(later) - 1} more) but no inputs.json; "
                                      "leave it as abandoned and start a new folder")
        if len(ids["test"]) != test_tokens:
            raise EnvironmentMismatch(f"{out.name}: the test split has {len(ids['test'])} tokens, registered "
                                      f"{test_tokens}; no inputs.json was written")
        write_json(path, rec)
    elif json.loads(path.read_text()) != json.loads(json.dumps(rec)):
        raise EnvironmentMismatch(f"{out.name}: inputs differ from the first session's inputs.json")


def log_session(out: Path, env: dict, resume: bool) -> None:
    """Append this session to sessions.jsonl, once its environment and inputs were accepted."""
    with (out / "sessions.jsonl").open("a") as f:
        f.write(json.dumps({"start_unix": time.time(), "driver": env.get("driver"), "resume": resume}) + "\n")


def run_session(runner: Runner, env: dict, resume: bool) -> dict:
    """One accepted session: verify, log it, finish.

    verify() makes every refusal the folder allows before the session line is written. A finished folder (one
    with manifest.json) logs its session only after finishing again, since a rebuilt file can disagree with the
    manifest only once rebuilt; such a file is never put in place."""
    runner.verify()
    done = runner.old is not None
    if not done:
        log_session(runner.out, env, resume)
    result = runner.finish()
    if done:
        log_session(runner.out, env, resume)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--commit", required=True, help="the full commit the notebook pinned")
    args = ap.parse_args(argv)
    if not SHA_RE.fullmatch(args.commit):
        raise SystemExit(f"--commit must be a full 40-hex commit, got {args.commit!r}")
    head, clean = git_commit()
    if head != args.commit or not clean:
        raise SystemExit(f"checkout is at {head} (clean={clean}), not the pinned {args.commit}")
    if not torch.cuda.is_available():
        raise SystemExit("R13 is registered for a CUDA GPU on Colab; no CUDA device found")
    det = determinism("cuda")
    env = environment("cuda", head, det)
    resume = start(args.out, env)
    tok = load_tokenizer()
    ids = split_ids(tok)
    record_inputs(args.out, ids, model_files())
    runner = Runner(args.out, "cuda", env, ids, lambda: load_model("cuda"))
    result = run_session(runner, env, resume)
    print(json.dumps({"verdict": result["verdict"], "checks": result["checks"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
