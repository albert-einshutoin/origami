"""R13 (Colab kill test) on CPU: data order, gates, LoRA, checkpoint/resume, statistics, and a whole run on a tiny
synthetic Qwen3 (no pretrained weights, no downloads)."""

from __future__ import annotations

import ast
import json
import math
import re
import shutil
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from origami.ffn import variants
from origami.public import pins, wikitext
from origami.r13 import config, data, gates, lora, run, stats, train

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "r13_colab.ipynb"
LAYERS = (1, 2)
N = 48
K = 24
TINY = train.Budget(steps=4, batch=4, micro_batch=2, seq_len=16, warmup=2, checkpoint_every=2)


def tiny(seed: int = 0) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=N, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=4096,
                      tie_word_embeddings=True, attn_implementation="eager")
    return Qwen3ForCausalLM(cfg).eval()


def ids(n: int, seed: int) -> list[int]:
    return torch.randint(0, 64, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


def out(model, x):
    with torch.no_grad():
        return model(x).logits


X = torch.arange(1, 17).unsqueeze(0)


# ---- registered constants and data ---------------------------------------------------------------------------

def test_registered_budget_and_keep():
    assert config.K == 1536 and config.LAYERS == (12, 13, 14, 15)
    assert config.TOKENS == 4_194_304 == train.Budget().tokens
    assert config.BATCH % config.MICRO_BATCH == 0
    assert config.MODEL == "Qwen/Qwen3-0.6B" and config.REVISION.startswith("c1899de2")
    assert run.config_digest() == run.config_digest()


def test_splits_are_pinned_disjoint_files_at_one_revision():
    assert set(data.SPLITS) == {"train", "validation", "test"}
    assert data.SPLITS["test"] == pins.files(wikitext.DATASET, wikitext.CONFIG)["test"]
    assert len({f.path for f in data.SPLITS.values()}) == 3
    assert all(re.fullmatch(r"[0-9a-f]{64}", f.sha256) for f in data.SPLITS.values())
    assert data.manifest()["revision"] == pins.revision(wikitext.DATASET)


def test_existing_wikitext_pins_are_unchanged():
    assert set(pins.files(wikitext.DATASET, wikitext.CONFIG)) == {"test"}


def test_epoch_covers_every_chunk_once_and_order_is_reproducible():
    n = 10
    seen = [c for s in range(5) for c in data.step_chunks(s, n, seed=0, batch=2)]
    assert sorted(seen) == list(range(n))
    assert data.step_chunks(7, n, seed=0, batch=2) == data.step_chunks(7, n, seed=0, batch=2)
    assert data.step_chunks(0, n, seed=0, batch=2) != data.step_chunks(0, n, seed=1, batch=2)


def test_batch_ids_and_chunk_floor():
    seq = list(range(100))
    b = data.batch_ids(seq, [0, 3], size=10)
    assert b.tolist() == [list(range(10)), list(range(30, 40))]
    assert data.n_chunks(100, 10) == 10
    with pytest.raises(ValueError):
        data.n_chunks(70, 10)  # 7 chunks < one batch of 8


def test_scoring_windows_follow_the_public_convention():
    ws = data.scoring_windows(3 * 2048 + 5)
    assert ws == wikitext.windows(3 * 2048 + 5, 2048, 2048)
    assert [w.end - w.score_from for w in ws] == [2047, 2047, 2047]


# ---- gates ---------------------------------------------------------------------------------------------------

def test_hard_concrete_at_init_keeps_everything():
    g = gates.HardConcrete(8)
    assert torch.equal(g.deterministic(), torch.ones(8))
    expected = 1 / (1 + math.exp(-(3.0 - (2 / 3) * math.log(0.1 / 1.1))))
    assert float(g.expected_keep().detach()) == pytest.approx(expected)
    z = g.sample(torch.rand(8).clamp(1e-6, 1 - 1e-6))
    assert bool(((z >= 0) & (z <= 1)).all())


def test_gated_mlp_with_unit_gates_equals_the_original():
    model = tiny()
    ref = out(model, X)
    gs = gates.attach(model, LAYERS)
    gates.set_deterministic(model, gs)
    assert torch.allclose(out(model, X), ref, atol=1e-6)
    gates.detach(model, gs)
    assert torch.allclose(out(model, X), ref, atol=1e-6)


def test_gate_noise_is_a_function_of_step_and_micro():
    model = tiny()
    gs = gates.attach(model, LAYERS)
    gates.set_sampled(model, gs, gates.noise_seed(3, 1))
    a = model.model.layers[1].mlp.z.clone()
    gates.set_sampled(model, gs, gates.noise_seed(3, 1))
    assert torch.equal(a, model.model.layers[1].mlp.z)
    gates.set_sampled(model, gs, gates.noise_seed(3, 0))
    assert not torch.equal(a, model.model.layers[1].mlp.z)


def test_target_keep_ramps_then_holds():
    assert gates.target_keep(0, 100, 0.5, 0.75) == 1.0
    assert gates.target_keep(75, 100, 0.5, 0.75) == 0.5
    assert gates.target_keep(99, 100, 0.5, 0.75) == 0.5
    assert gates.target_keep(30, 100, 0.5, 0.75) == pytest.approx(0.8)


def test_lagrangian_ascends_on_the_gap():
    g = {1: gates.HardConcrete(4)}
    lag = gates.Lagrangian((1,))
    loss = lag(g, 0.5)
    loss.backward()
    gap = float(g[1].expected_keep().detach()) - 0.5
    assert float(lag.lambda1.grad[0]) == pytest.approx(gap)
    assert float(lag.lambda2.grad[0]) == pytest.approx(gap * gap)


def test_final_maps_keep_top_k_with_gate_scaled_down_columns():
    model = tiny()
    gs = gates.attach(model, LAYERS)
    with torch.no_grad():
        for g in gs.values():
            g.log_alpha.copy_(torch.linspace(-4, 4, N))
    maps, facts = gates.final_maps(model, gs, K)
    idx = maps["layer_01.index"]
    assert idx.tolist() == list(range(N - K, N))  # the K largest log alphas
    down = model.model.layers[1].mlp.mlp.down_proj.weight.detach().double()
    z = gs[1].deterministic().detach().double()[idx]
    assert torch.allclose(maps["layer_01.down"], down[:, idx] * z)
    assert facts[1]["k"] == K
    gates.detach(model, gs)
    variants.apply_maps(model, list(LAYERS), maps)
    assert model.model.layers[1].mlp.down_proj.weight.shape == (32, K)


# ---- LoRA ----------------------------------------------------------------------------------------------------

def test_lora_starts_at_the_base_and_merges_exactly():
    model = tiny()
    ref = out(model, X)
    ad = lora.attach(model, LAYERS)
    assert len(ad) == 2 * 3
    assert torch.allclose(out(model, X), ref, atol=1e-6)
    with torch.no_grad():
        for m in ad.values():
            m.lora_b.normal_(0, 0.1)
    wrapped = out(model, X)
    assert not torch.allclose(wrapped, ref, atol=1e-4)
    lora.merge(model, LAYERS)
    assert isinstance(model.model.layers[1].mlp.up_proj, torch.nn.Linear)
    assert torch.allclose(out(model, X), wrapped, atol=1e-5)


def test_lora_init_is_seeded():
    a, b = tiny(), tiny()
    ma, mb = lora.attach(a, LAYERS, seed=0), lora.attach(b, LAYERS, seed=0)
    assert all(torch.equal(ma[k].lora_a, mb[k].lora_a) for k in ma)


# ---- training, checkpoint and resume -------------------------------------------------------------------------

def _lora_spec(model):
    ad = lora.attach(model, LAYERS)
    params = {f"{k}.{p}": getattr(m, p) for k, m in ad.items() for p in ("lora_a", "lora_b")}
    return train.Spec(params, torch.optim.AdamW(list(params.values()), lr=1e-2, weight_decay=0.0)), params


def test_resume_after_a_cutoff_matches_an_uninterrupted_run(tmp_path):
    seq = ids(400, 1)
    model_a = tiny()
    spec_a, pa = _lora_spec(model_a)
    log_a = train.train(model_a, seq, "lora", spec_a, tmp_path / "a.pt", "d", TINY)

    model_b = tiny()
    spec_b, _ = _lora_spec(model_b)
    half = train.Budget(**{**TINY.__dict__, "steps": 2})
    train.train(model_b, seq, "lora", spec_b, tmp_path / "b.pt", "d", half)  # session cut after step 2
    model_c = tiny()  # a new session: fresh model and optimizer, state only from the checkpoint
    spec_c, pc = _lora_spec(model_c)
    log_c = train.train(model_c, seq, "lora", spec_c, tmp_path / "b.pt", "d", TINY)

    assert [r["ce"] for r in log_c] == [r["ce"] for r in log_a]
    assert all(torch.equal(pa[k], pc[k]) for k in pa)
    assert len(log_a) == 4


class Cut(Exception):
    pass


def _l0_run(seq, ckpt, cut_at=None):
    model = tiny()
    gs, spec = run.l0_spec(model, LAYERS, K, TINY.steps, "cpu")
    if cut_at is not None:
        inner = spec.before_micro

        def before(step, micro):
            if step == cut_at:
                raise Cut  # the session dies right after the checkpoint of step cut_at
            inner(step, micro)

        spec.before_micro = before
    log = train.train(model, seq, "l0", spec, ckpt, "d", TINY)
    lag = spec.extra_modules["lagrangian"]
    maps, _ = gates.final_maps(model, gs, K)
    return log, lag.lambda1.detach().clone(), lag.lambda2.detach().clone(), spec.params, maps


def test_l0_resume_after_a_mid_run_checkpoint_matches_an_uninterrupted_run(tmp_path):
    seq = ids(400, 1)
    full = _l0_run(seq, tmp_path / "full.pt")
    with pytest.raises(Cut):
        _l0_run(seq, tmp_path / "cut.pt", cut_at=TINY.checkpoint_every)
    assert torch.load(tmp_path / "cut.pt", weights_only=False)["step"] == TINY.checkpoint_every < TINY.steps
    resumed = _l0_run(seq, tmp_path / "cut.pt")  # fresh model, gates and optimizers; same total steps
    log_f, l1_f, l2_f, p_f, maps_f = full
    log_r, l1_r, l2_r, p_r, maps_r = resumed
    assert log_r == log_f and len(log_f) == TINY.steps
    assert torch.equal(l1_r, l1_f) and torch.equal(l2_r, l2_f) and bool(l1_f.abs().sum() > 0)
    assert all(torch.equal(p_r[k], p_f[k]) for k in p_f)
    assert maps_r.keys() == maps_f.keys() and all(torch.equal(maps_r[k], maps_f[k]) for k in maps_f)


def test_training_moves_only_the_trainable_tensors(tmp_path):
    model = tiny()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    spec, _ = _lora_spec(model)
    train.train(model, ids(400, 1), "lora", spec, tmp_path / "c.pt", "d", TINY)
    for k, v in model.state_dict().items():
        if "lora_" in k:
            continue
        name = k.replace(".base.weight", ".weight")
        assert torch.equal(v, before[name]), k


def test_checkpoint_of_another_arm_or_config_is_refused(tmp_path):
    model = tiny()
    spec, _ = _lora_spec(model)
    train.train(model, ids(400, 1), "lora", spec, tmp_path / "x.pt", "d1", TINY)
    spec2, _ = _lora_spec(tiny())
    with pytest.raises(ValueError, match="checkpoint is for"):
        train.restore(tmp_path / "x.pt", "lora", "d2", spec2)
    with pytest.raises(ValueError, match="checkpoint is for"):
        train.restore(tmp_path / "x.pt", "l0", "d1", spec2)


def test_non_finite_loss_stops_the_run(tmp_path):
    model = tiny()
    spec, _ = _lora_spec(model)
    spec.extra_loss = lambda step: (torch.tensor(float("nan")), {})
    with pytest.raises(train.NonFinite):
        train.train(model, ids(400, 1), "lora", spec, tmp_path / "n.pt", "d", TINY)


# ---- statistics ----------------------------------------------------------------------------------------------

def _rows(means: list[float], n: int = 10) -> list[dict]:
    return [{"begin": i * 4, "end": i * 4 + 4, "score_from": i * 4, "n": n, "nll": m * n} for i, m in enumerate(means)]


def _bound(rows: dict[str, list[dict]], facts: dict) -> tuple[dict, dict]:
    """Rows and facts as the runner writes them: every row and the facts name the arm, facts hold the rows' sha256."""
    rows = {a: [{**r, "arm": a} for r in rs] for a, rs in rows.items()}
    return rows, {**facts, **{a: {**facts.get(a, {}), "arm": a, "rows_sha256": stats.rows_sha256(rs)}
                              for a, rs in rows.items()}}


def _grid(rows: list[dict], steps: int = 4, tokens: int = 64) -> stats.Grid:
    return stats.Grid(stats.window_keys(rows), steps, tokens)


def test_paired_se_and_the_two_se_rule():
    cand = _rows([1.0, 1.1, 0.9, 1.0])
    other = _rows([1.2, 1.2, 1.2, 1.2])
    p = stats.paired(cand, other)
    d = [-0.2, -0.1, -0.3, -0.2]
    mean = sum(d) / 4
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / 3)
    assert p["mean_diff"] == pytest.approx(mean) and p["se"] == pytest.approx(sd / 2)
    assert p["beats"] is True
    assert stats.paired(other, cand)["beats"] is False


def test_paired_refuses_different_windows():
    with pytest.raises(ValueError, match="different windows"):
        stats.paired(_rows([1, 1]), _rows([1, 1, 1]))


def _facts(k=K, layers=LAYERS, tokens=(64, 64), steps=(4, 4)):
    kept = {str(i): k for i in layers}
    return {"ls": {"kept": kept}, "lora": {"kept": kept, "tokens": tokens[0], "steps": steps[0]},
            "l0": {"kept": kept, "tokens": tokens[1], "steps": steps[1]}, "inputs_match_pins": True,
            "single_environment": True}


def test_verdict_pass_fail_inconclusive():
    good = {"base": _rows([1.0] * 4), "ls": _rows([1.3] * 4), "lora": _rows([1.2, 1.25, 1.2, 1.25]),
            "l0": _rows([1.0, 1.05, 1.0, 1.02])}
    grid = _grid(good["base"])
    assert stats.verdict(*_bound(good, _facts()), LAYERS, K, grid)["verdict"] == "PASS"
    close = {**good, "lora": _rows([1.0, 1.06, 1.01, 1.0])}
    assert stats.verdict(*_bound(close, _facts()), LAYERS, K, grid)["verdict"] == "FAIL"
    assert stats.verdict(*_bound(good, _facts(tokens=(64, 32))), LAYERS, K, grid)["verdict"] == "INCONCLUSIVE"
    assert stats.verdict(*_bound(good, _facts(k=K - 1)), LAYERS, K, grid)["verdict"] == "INCONCLUSIVE"
    missing = {a: r for a, r in good.items() if a != "base"}
    res = stats.verdict(*_bound(missing, _facts()), LAYERS, K, grid)
    assert res["verdict"] == "INCONCLUSIVE" and res["comparisons"] is None


# The registered grid, written out from the pre-registration rather than from stats: 146 windows of 2,048 over
# the 299,078-token test split, each scoring its last 2,047 tokens; 1,024 steps and 4,194,304 tokens per arm.
REGISTERED_WINDOWS = [(b, b + 2048, b + 1, 2047) for b in range(0, 146 * 2048, 2048)]


def _registered_rows(arm_mean, windows=REGISTERED_WINDOWS):
    return [{"begin": b, "end": e, "score_from": f, "n": n, "nll": arm_mean(i) * n}
            for i, (b, e, f, n) in enumerate(windows)]


def _registered_case():
    rows = {"base": _registered_rows(lambda i: 1.0), "ls": _registered_rows(lambda i: 1.3),
            "lora": _registered_rows(lambda i: 1.2 + 0.01 * (i % 5)),
            "l0": _registered_rows(lambda i: 1.0 + 0.01 * (i % 3))}
    facts = _facts(k=config.K, layers=config.LAYERS, tokens=(4_194_304,) * 2, steps=(1024, 1024))
    return rows, facts


def test_the_registered_grid_is_the_pre_registered_one():
    grid = stats.registered_grid()
    assert list(grid.windows) == REGISTERED_WINDOWS and grid.windows[-1][:2] == (296960, 299008)
    assert (grid.steps, grid.tokens) == (1024, 4_194_304)
    assert run.Runner.__dataclass_fields__["grid"].default_factory() == grid


def test_verdict_on_the_registered_grid_passes_a_registered_run():
    rows, facts = _registered_case()
    assert stats.verdict(*_bound(rows, facts))["verdict"] == "PASS"


def test_a_changed_score_from_gives_no_comparison():  # codex case 1: ls's first score_from moved
    rows, facts = _registered_case()
    rows["ls"][0] = {**rows["ls"][0], "score_from": rows["ls"][0]["score_from"] + 1}
    res = stats.verdict(*_bound(rows, facts))
    assert res["verdict"] == "INCONCLUSIVE" and res["comparisons"] is None


def test_forty_windows_give_no_comparison():  # codex case 2: every arm cut to the first 40 windows
    rows, facts = _registered_case()
    res = stats.verdict(*_bound({a: r[:40] for a, r in rows.items()}, facts))
    assert res["verdict"] == "INCONCLUSIVE" and res["comparisons"] is None


def test_off_registration_budgets_give_no_comparison():  # codex case 3: both arms trained on 1 token
    rows, _ = _registered_case()
    for facts in (_facts(k=config.K, layers=config.LAYERS, tokens=(1, 1), steps=(1024, 1024)),
                  _facts(k=config.K, layers=config.LAYERS, tokens=(4_194_304,) * 2, steps=(1, 1))):
        res = stats.verdict(*_bound(rows, facts))
        assert res["verdict"] == "INCONCLUSIVE" and res["comparisons"] is None


# ---- the run -------------------------------------------------------------------------------------------------

def _env(**over):
    env = run.environment("cpu", "0" * 40, {"seed": 0})  # run.determinism would flip global torch flags
    return {**env, **over}


def test_environment_record_is_written_first_and_checked_on_resume(tmp_path):
    env = _env()
    assert run.start(tmp_path, env) is False
    assert json.loads((tmp_path / "env.json").read_text())["config_digest"] == run.config_digest()
    assert run.start(tmp_path, {**env, "driver": "other"}) is True  # recorded only
    with pytest.raises(run.EnvironmentMismatch, match="gpu_name"):
        run.start(tmp_path, {**env, "gpu_name": "Tesla T4"})
    with pytest.raises(run.EnvironmentMismatch, match="torch"):
        run.start(tmp_path, {**env, "torch": "0.0"})


SPLIT = {"train": [1, 2], "validation": [3], "test": [4]}


def test_sessions_record_resume_and_only_accepted_sessions(tmp_path):
    env = _env()
    for _ in range(2):
        resume = run.start(tmp_path, env)
        run.record_inputs(tmp_path, SPLIT, {"model.safetensors": "a"}, test_tokens=1)
        run.log_session(tmp_path, env, resume)
    resume = run.start(tmp_path, env)
    with pytest.raises(run.EnvironmentMismatch):
        run.record_inputs(tmp_path, SPLIT, {"model.safetensors": "b"}, test_tokens=1)
    lines = [json.loads(x) for x in (tmp_path / "sessions.jsonl").read_text().splitlines()]
    assert [x["resume"] for x in lines] == [False, True]  # the refused third session left no line


def test_an_env_only_folder_resumes_and_a_new_folder_starts(tmp_path):
    env = _env()
    assert run.start(tmp_path / "new", env) is False  # the folder need not exist
    assert run.start(tmp_path / "new", env) is True  # cut after env.json, before inputs.json
    run.record_inputs(tmp_path / "new", SPLIT, {"model.safetensors": "a"}, test_tokens=1)
    assert run.files(tmp_path / "new") == ["env.json", "inputs.json"]


def test_inputs_record_must_match_on_resume(tmp_path):
    run.record_inputs(tmp_path, SPLIT, {"model.safetensors": "a"}, test_tokens=1)
    run.record_inputs(tmp_path, SPLIT, {"model.safetensors": "a"}, test_tokens=1)
    with pytest.raises(run.EnvironmentMismatch):
        run.record_inputs(tmp_path, {**SPLIT, "test": [5]}, {"model.safetensors": "a"}, test_tokens=1)


def test_cuda_determinism_needs_the_cublas_setting(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG"):
        run.determinism("cuda")


def test_main_refuses_a_missing_or_short_commit(tmp_path):
    with pytest.raises(SystemExit, match="40-hex"):
        run.main(["--out", str(tmp_path), "--commit", ""])
    with pytest.raises(SystemExit, match="40-hex"):
        run.main(["--out", str(tmp_path), "--commit", "abc123"])


def _split():
    return {"train": ids(2400, 1), "validation": ids(2100, 2), "test": ids(2 * 2048 + 7, 3)}


def _runner(tmp_path, loads, env=None, model_files=None):
    split = _split()

    def load():
        loads.append(1)
        return tiny(seed=5)

    env = _env() if env is None else env
    resume = run.start(tmp_path, env)
    run.record_inputs(tmp_path, split, {} if model_files is None else model_files, test_tokens=len(split["test"]))
    run.log_session(tmp_path, env, resume)
    grid = stats.Grid(stats.window_grid(len(split["test"])), TINY.steps, TINY.tokens)
    return run.Runner(tmp_path, "cpu", env, split, load, budget=TINY, k=K, layers=LAYERS, gram_fit_tokens=2048,
                      grid=grid, log=lambda s: None)


def _no_load():
    raise AssertionError("the model was loaded")


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """One complete tiny run; tests copy it and never change it."""
    path = tmp_path_factory.mktemp("finished") / "run"
    _runner(path, []).finish()
    return path


@pytest.fixture(scope="module")
def other_run(tmp_path_factory):
    """A complete tiny run with the same constants but other inputs, so another run id."""
    path = tmp_path_factory.mktemp("other") / "run"
    _runner(path, [], model_files={"model.safetensors": "f" * 64}).finish()
    return path


def _unfinished(finished: Path, dst: Path, *drop: str) -> Path:
    """The finished run as it was after scoring, before stats.json and the first manifest."""
    return _copy(finished, dst, "stats.json", "manifest.json", *drop)


def _snapshot(out: Path) -> dict[str, str]:
    return {f: run.sha256_file(out / f) for f in run.files(out)}


def _copy(src: Path, dst: Path, *drop: str) -> Path:
    shutil.copytree(src, dst)
    bak = dst.parent / (dst.name + ".dropped")
    for rel in drop:  # moved aside, as if a session had died before writing them
        (bak / rel).parent.mkdir(parents=True, exist_ok=True)
        (dst / rel).rename(bak / rel)
    return dst


def test_whole_run_on_a_tiny_model_writes_one_complete_folder(tmp_path):
    loads: list[int] = []
    result = _runner(tmp_path, loads).finish()
    assert result["verdict"] in {"PASS", "FAIL"}
    assert all(result["checks"].values())
    for a in config.ARMS:
        rows = run.read_rows(tmp_path / "rows" / f"{a}.jsonl")
        assert len(rows) == 2 and all(r["n"] == 2047 for r in rows)
    facts = {a: json.loads((tmp_path / "facts" / f"{a}.json").read_text()) for a in config.ARMS}
    assert facts["base"]["kept"] == {"1": N, "2": N}
    assert all(facts[a]["kept"] == {"1": K, "2": K} for a in ("ls", "lora", "l0"))
    assert facts["ls"]["params"] == facts["lora"]["params"] == facts["l0"]["params"]
    lt = json.loads((tmp_path / "lora" / "train.json").read_text())
    gt = json.loads((tmp_path / "l0" / "train.json").read_text())
    assert lt["tokens"] == gt["tokens"] == TINY.tokens and len(lt["log"]) == len(gt["log"]) == TINY.steps
    assert json.loads((tmp_path / "ls" / "fit.json").read_text())["ridge"] in config.RIDGE_GRID
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert {"env.json", "inputs.json", "stats.json", "rows/l0.jsonl", "ls/maps.safetensors"} <= set(m)
    assert m["stats.json"] == run.sha256_file(tmp_path / "stats.json")

    again: list[int] = []
    assert _runner(tmp_path, again).finish() == json.loads((tmp_path / "stats.json").read_text())
    assert again == []  # every stage was done: nothing reloaded, nothing retrained or rescored


def _resume(out: Path, env: dict, model_files: dict, load=_no_load) -> dict:
    """Codex's resume: start, record_inputs, then the session (verify, log, finish), by default with any model load
    failing the test."""
    resume = run.start(out, env)
    split = _split()
    run.record_inputs(out, split, model_files, test_tokens=len(split["test"]))
    grid = stats.Grid(stats.window_grid(len(split["test"])), TINY.steps, TINY.tokens)
    runner = run.Runner(out, "cpu", env, split, load, budget=TINY, k=K, layers=LAYERS, gram_fit_tokens=2048,
                        grid=grid, log=lambda s: None)
    return run.run_session(runner, env, resume)


def test_a_lost_env_record_with_another_commit_is_refused(finished, tmp_path):
    out = _copy(finished, tmp_path / "run", "env.json")
    with pytest.raises(run.EnvironmentMismatch, match="no env.json"):
        _resume(out, _env(commit="1" * 40), {})
    assert not (out / "env.json").exists()


def test_a_lost_inputs_record_with_another_model_is_refused(finished, tmp_path):
    out = _copy(finished, tmp_path / "run", "inputs.json")
    with pytest.raises(run.EnvironmentMismatch, match="no inputs.json"):
        _resume(out, _env(), {"model.safetensors": "f" * 64})
    assert not (out / "inputs.json").exists()


def test_artifacts_of_another_run_are_refused(finished, tmp_path):
    other = tmp_path / "other"
    _runner(other, [], model_files={"model.safetensors": "f" * 64}).finish()  # same constants, other inputs
    out = _copy(other, tmp_path / "run", "rows/l0.jsonl", "facts/l0.json", "stats.json", "manifest.json")
    for rel in ("rows/l0.jsonl", "facts/l0.json"):
        shutil.copy(finished / rel, out / rel)
    with pytest.raises(run.EnvironmentMismatch, match="belongs to run"):
        _resume(out, _env(), {"model.safetensors": "f" * 64})


def test_a_finished_manifest_is_checked_before_reuse(finished, tmp_path):
    out = _copy(finished, tmp_path / "run")
    rows = (out / "rows" / "ls.jsonl").read_text().splitlines()
    (out / "rows" / "ls.jsonl").write_text("\n".join(rows[::-1]) + "\n")
    before = (out / "manifest.json").read_text()
    with pytest.raises(run.EnvironmentMismatch, match="changed since manifest.json"):
        _resume(out, _env(), {})
    assert (out / "manifest.json").read_text() == before


@pytest.mark.parametrize("drop", [
    ("lora/train.json",),  # cut after the adapter, before train.json; the other arms were scored later
    ("lora/train.json", "rows/lora.jsonl", "facts/lora.json", "rows/l0.jsonl", "facts/l0.json", "stats.json",
     "manifest.json"),  # the same cut with nothing after it
])
def test_lora_cut_before_its_training_record_is_rebuilt_from_the_final_checkpoint(finished, tmp_path, drop):
    out = _copy(finished, tmp_path / "run", *drop)
    ckpt = (out / "ckpt" / "lora.pt").read_bytes()
    loads: list[int] = []
    result = _runner(out, loads).finish()
    assert result == json.loads((finished / "stats.json").read_text())
    for rel in ("lora/train.json", "lora/adapter.safetensors", "rows/lora.jsonl", "manifest.json"):
        if rel == "manifest.json":
            new, old = (json.loads((p / rel).read_text()) for p in (out, finished))
            assert {f: h for f, h in new.items() if f in old and f != "sessions.jsonl"} == \
                {f: h for f, h in old.items() if f != "sessions.jsonl"}
        else:
            assert (out / rel).read_bytes() == (finished / rel).read_bytes(), rel
    assert (out / "ckpt" / "lora.pt").read_bytes() == ckpt  # no further training step was saved


def test_a_scored_arm_lost_mid_run_is_rebuilt_from_saved_artifacts_without_retraining(tmp_path):
    loads: list[int] = []
    _runner(tmp_path, loads).finish()
    first = (tmp_path / "rows" / "l0.jsonl").read_text()
    ckpt = (tmp_path / "ckpt" / "l0.pt").stat().st_mtime_ns
    (tmp_path / "rows" / "l0.jsonl").rename(tmp_path / "l0.rows.bak")  # as if the session died before writing it
    _runner(tmp_path, []).finish()
    assert (tmp_path / "rows" / "l0.jsonl").read_text() == first
    assert (tmp_path / "ckpt" / "l0.pt").stat().st_mtime_ns == ckpt


# codex re-check of cb09ad0, A: the verdict must read each arm from its own rows and facts.
@pytest.mark.parametrize("moves", [
    {"lora": "ls"},  # LoRA's rows and facts put in the LS slot (LS's own gone)
    {"ls": "l0", "l0": "ls"},  # LS and L0 swapped
])
def test_rows_and_facts_in_another_arms_slot_are_refused(finished, tmp_path, moves):
    out = _unfinished(finished, tmp_path / "run")
    for src, dst in moves.items():
        for rel in ("rows/{}.jsonl", "facts/{}.json"):
            shutil.copy(finished / rel.format(src), out / rel.format(dst))
    before = _snapshot(out)
    with pytest.raises(run.EnvironmentMismatch, match="another arm"):
        _resume(out, _env(), {})
    assert _snapshot(out) == before  # no stats, no manifest, no session line


@pytest.mark.parametrize("case", ["lora_in_ls", "ls_l0_swapped", "shared_rows_sha"])
def test_the_verdict_reads_each_arm_only_from_its_own_rows(case):
    rows, facts = _bound(*_registered_case())
    binding = {a: {k: facts[a][k] for k in ("arm", "rows_sha256")} for a in config.ARMS}
    if case == "lora_in_ls":  # rows and facts files moved; the training records stay where they are
        rows["ls"], facts["ls"] = rows["lora"], {**facts["ls"], **binding["lora"]}
    elif case == "ls_l0_swapped":
        rows["ls"], rows["l0"] = rows["l0"], rows["ls"]
        facts["ls"], facts["l0"] = {**facts["ls"], **binding["l0"]}, {**facts["l0"], **binding["ls"]}
    else:
        facts["ls"] = {**facts["ls"], "rows_sha256": facts["lora"]["rows_sha256"]}
    res = stats.verdict(rows, facts)
    assert res["verdict"] == "INCONCLUSIVE" and res["comparisons"] is None and res["checks"]["arms_bound"] is False


# B: every evidence file must be present and this run's before the first manifest.
@pytest.mark.parametrize("rel", ["ls/fit.json", "ls/maps.safetensors", "l0/gates.safetensors", "ckpt/lora.pt",
                                 "ckpt/l0.pt"])
def test_evidence_of_another_run_is_refused_before_the_first_manifest(finished, other_run, tmp_path, rel):
    out = _unfinished(finished, tmp_path / "run")
    shutil.copy(other_run / rel, out / rel)
    before = _snapshot(out)
    with pytest.raises(run.EnvironmentMismatch, match="belongs to run"):
        _resume(out, _env(), {})
    assert _snapshot(out) == before


@pytest.mark.parametrize("rel", ["ls/fit.json", "ls/maps.safetensors", "ckpt/lora.pt", "ckpt/l0.pt"])
def test_missing_evidence_is_refused_before_the_first_manifest(finished, tmp_path, rel):
    out = _unfinished(finished, tmp_path / "run", rel)
    before = _snapshot(out)
    with pytest.raises(run.EnvironmentMismatch, match="missing|no final checkpoint"):
        _resume(out, _env(), {})
    assert _snapshot(out) == before


def test_missing_l0_gates_are_rebuilt_from_the_final_checkpoint_before_the_manifest(finished, tmp_path):
    out = _unfinished(finished, tmp_path / "run", "l0/gates.safetensors")
    ckpt = (out / "ckpt" / "l0.pt").read_bytes()
    assert _runner(out, []).finish() == json.loads((finished / "stats.json").read_text())
    assert (out / "l0" / "gates.safetensors").read_bytes() == (finished / "l0" / "gates.safetensors").read_bytes()
    assert "l0/gates.safetensors" in json.loads((out / "manifest.json").read_text())
    assert (out / "ckpt" / "l0.pt").read_bytes() == ckpt


# C: the registered test length on the first session, and a row missing a window field.
def test_the_first_session_refuses_a_test_split_of_another_length(tmp_path):
    split = {"train": [1], "validation": [2], "test": [0] * (config.TEST_TOKENS - 1)}  # codex: 299,077
    with pytest.raises(run.EnvironmentMismatch, match="299077 tokens"):
        run.record_inputs(tmp_path, split, {})
    assert not (tmp_path / "inputs.json").exists()
    run.record_inputs(tmp_path, {**split, "test": [0] * config.TEST_TOKENS}, {})
    assert json.loads((tmp_path / "inputs.json").read_text())["n_tokens"]["test"] == 299_078


@pytest.mark.parametrize("key", ["begin", "end", "n", "score_from"])
def test_a_row_missing_a_window_field_gives_no_comparison(key):
    rows, facts = _registered_case()
    rows["ls"][0] = {k: v for k, v in rows["ls"][0].items() if k != key}
    res = stats.verdict(*_bound(rows, facts))
    assert res["verdict"] == "INCONCLUSIVE" and res["comparisons"] is None


# D: no silent retraining under existing records, and refusals leave the folder as it was.
@pytest.mark.parametrize("finished_before", [True, False])
def test_a_scored_arm_without_its_record_or_final_checkpoint_is_refused_not_retrained(finished, tmp_path,
                                                                                     finished_before):
    drop = ("lora/train.json", "ckpt/lora.pt")
    out = _copy(finished, tmp_path / "run", *drop) if finished_before else \
        _unfinished(finished, tmp_path / "run", *drop)
    before = _snapshot(out)
    with pytest.raises(run.EnvironmentMismatch, match="no final checkpoint"):
        _resume(out, _env(), {})  # any model load (step-0 training) fails the test
    assert _snapshot(out) == before


@pytest.mark.parametrize("case", ["manifest", "rows", "stats", "foreign_facts"])
def test_refusals_after_the_input_check_leave_the_folder_as_it_was(finished, other_run, tmp_path, case):
    if case == "manifest":  # a finished folder whose rows changed since its manifest
        out = _copy(finished, tmp_path / "run")
    elif case == "stats":  # stats.json written, manifest not yet, stats edited
        out = _copy(finished, tmp_path / "run", "manifest.json")
        res = json.loads((out / "stats.json").read_text())
        run.write_json(out / "stats.json", {**res, "verdict": "PASS" if res["verdict"] != "PASS" else "FAIL"})
    else:
        out = _unfinished(finished, tmp_path / "run")
    if case in ("manifest", "rows"):
        lines = (out / "rows" / "ls.jsonl").read_text().splitlines()
        (out / "rows" / "ls.jsonl").write_text("\n".join(lines[::-1]) + "\n")
    if case == "foreign_facts":
        shutil.copy(other_run / "facts" / "l0.json", out / "facts" / "l0.json")
    before = _snapshot(out)
    with pytest.raises(run.EnvironmentMismatch):
        _resume(out, _env(), {})
    assert _snapshot(out) == before  # sessions.jsonl included


def test_a_rebuilt_file_that_differs_from_the_manifest_is_not_kept(finished, tmp_path):
    out = _copy(finished, tmp_path / "run", "lora/adapter.safetensors")
    m = json.loads((out / "manifest.json").read_text())
    run.write_json(out / "manifest.json", {**m, "lora/adapter.safetensors": "0" * 64})
    before = _snapshot(out)
    with pytest.raises(run.EnvironmentMismatch, match="rebuilding changed lora/adapter"):
        _resume(out, _env(), {}, load=lambda: tiny(seed=5))
    assert _snapshot(out) == before  # no adapter, no session line; train.json came back byte for byte
    assert not (out / "lora" / "adapter.safetensors.tmp").exists()



# codex third check of 61c7f50, P2: with all rows, facts and both train.json present, a stats.json that differs is
# refused before the session line and before any missing tensor is rebuilt.
@pytest.mark.parametrize("rel", ["lora/adapter.safetensors", "l0/gates.safetensors", "l0/maps.safetensors"])
def test_a_differing_stats_is_refused_before_a_missing_tensor_is_rebuilt(finished, tmp_path, rel):
    out = _copy(finished, tmp_path / "run", "manifest.json", rel)
    res = json.loads((out / "stats.json").read_text())
    run.write_json(out / "stats.json", {**res, "verdict": "PASS" if res["verdict"] != "PASS" else "FAIL"})
    before = _snapshot(out)
    with pytest.raises(run.EnvironmentMismatch, match="stats.json differs"):
        _resume(out, _env(), {}, load=lambda: tiny(seed=5))
    assert _snapshot(out) == before  # no session line, no rebuilt tensor


# P3: facts present without their rows still name their own arm; correct facts without rows still recover.
def test_facts_of_another_arm_without_rows_are_refused(finished, tmp_path):
    out = _unfinished(finished, tmp_path / "run", "rows/l0.jsonl")
    shutil.copy(finished / "facts" / "lora.json", out / "facts" / "l0.json")
    before = _snapshot(out)
    with pytest.raises(run.EnvironmentMismatch, match="facts/l0.json holds another arm's results \\(arm 'lora'\\)"):
        _resume(out, _env(), {})
    assert _snapshot(out) == before


def test_own_facts_without_rows_recover(finished, tmp_path):
    out = _unfinished(finished, tmp_path / "run", "rows/l0.jsonl")
    assert _resume(out, _env(), {}, load=lambda: tiny(seed=5)) == json.loads((finished / "stats.json").read_text())
    assert (out / "rows" / "l0.jsonl").read_bytes() == (finished / "rows" / "l0.jsonl").read_bytes()


def test_an_existing_empty_folder_is_a_new_run(finished, tmp_path):
    out = tmp_path / "run1"
    out.mkdir()  # the notebook makes the Drive folder before installing; a failed install leaves it empty
    assert _resume(out, _env(), {}, load=lambda: tiny(seed=5)) == json.loads((finished / "stats.json").read_text())
    lines = [json.loads(x) for x in (out / "sessions.jsonl").read_text().splitlines()]
    assert [x["resume"] for x in lines] == [False]

# ---- the notebook --------------------------------------------------------------------------------------------

def _cells():
    nb = json.loads(NOTEBOOK.read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_notebook_pins_a_commit_and_fails_closed():
    src = "\n".join(_cells())
    assert re.search(r'^COMMIT = ""', src, re.MULTILINE), "the published notebook must ship with an empty pin"
    assert "fullmatch" in src and "40" in src
    assert "--commit" in src and "origami.r13.run" in src


def test_notebook_sets_determinism_before_torch_and_uses_public_data_only():
    cells = _cells()
    first_torch = next(i for i, c in enumerate(cells) if "import torch" in c or "origami.r13.run" in c)
    assert any("CUBLAS_WORKSPACE_CONFIG" in c for c in cells[:first_torch + 1])
    src = "\n".join(cells)
    assert "eval_v2" not in src and "evals/" not in src
    assert not re.search(r"/Users/|/Volumes/|@\w+\.(com|org)", src)


def test_notebook_runs_from_the_checkout_and_shows_failing_output():
    cells = _cells()
    src = "\n".join(cells)
    assert "-e" not in re.findall(r'"(-e)"', src), "no editable install: pyproject.toml pins the Mac's Python"
    assert "--quiet" not in next(c for c in cells if '"pip", "install"' in c)
    assert '"PYTHONPATH"' in src and '"/content/origami/src"' in src
    assert "check=True" not in src
    # Every subprocess call sits in a helper that prints the command's stdout and stderr before raising.
    tree = ast.parse(src)
    helpers = {f.name: f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)}
    for f in helpers.values():
        body = ast.unparse(f)
        if "subprocess." in body:
            assert "print(" in body and "raise subprocess.CalledProcessError" in body, f.name
            assert "subprocess.STDOUT" in body or ("r.stdout" in body and "r.stderr" in body), f.name
    inside = {id(n) for f in helpers.values() for n in ast.walk(f)}
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "subprocess" and n.func.attr != "CalledProcessError"]
    assert calls and all(id(n) in inside for n in calls), "a subprocess call outside sh()/out() hides its output"
