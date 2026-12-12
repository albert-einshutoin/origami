import json
import math

import numpy as np
import pytest
import torch
from torch import nn

from origami.ffn import gguf_weights, reduce, report
from origami.ffn.variants import Variant, ZeroMLP, apply_ffn, param_counts


def _layer(n=24, d=8, t=400, rank=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    gate, up, down = (torch.randn(n, d, generator=g, dtype=torch.float64),
                      torch.randn(n, d, generator=g, dtype=torch.float64),
                      torch.randn(d, n, generator=g, dtype=torch.float64))
    if rank is None:
        h = torch.randn(t, n, generator=g, dtype=torch.float64)
    else:
        h = torch.randn(t, rank, generator=g, dtype=torch.float64) @ torch.randn(rank, n, generator=g, dtype=torch.float64)
    return gate, up, down, h


def _direct_error(down, h, index, m):
    return math.sqrt(((h[:, index] @ m.T - h @ down.T) ** 2).sum() / ((h @ down.T) ** 2).sum())


# --- reduction math ---------------------------------------------------------------

def test_output_error_matches_direct_computation():
    gate, up, down, h = _layer()
    gram = h.T @ h
    for sel in reduce.SELECTIONS:
        for rec in reduce.RECOVERIES:
            red = reduce.reduce_layer(gate, up, down, gram, 10, sel, rec, 1e-3)
            assert reduce.output_error(down, gram, red.index, red.down) == pytest.approx(
                _direct_error(down, h, red.index, red.down), rel=1e-9)


def test_qdeim_is_exact_when_activations_lie_in_the_pod_span():
    gate, up, down, h = _layer(rank=5)
    red = reduce.reduce_layer(gate, up, down, h.T @ h, 5, "deim", "none", 0.0)
    assert _direct_error(down, h, red.index, red.down) < 1e-8


def test_ls_with_zero_ridge_is_the_least_squares_solution():
    gate, up, down, h = _layer()
    index = torch.tensor([1, 4, 7, 9, 15, 20])
    m = reduce.ls_map(down, h.T @ h, index, 0.0)
    expected = torch.linalg.lstsq(h[:, index], h @ down.T).solution.T
    assert torch.allclose(m, expected, atol=1e-9)


def test_ls_never_worse_than_slicing_in_sample():
    gate, up, down, h = _layer()
    gram = h.T @ h
    for sel in ("magnitude", "activation", "deim"):
        sliced = reduce.reduce_layer(gate, up, down, gram, 8, sel, "none", 0.0)
        fitted = reduce.reduce_layer(gate, up, down, gram, 8, sel, "ls", 0.0)
        assert torch.equal(sliced.index, fitted.index)
        assert reduce.output_error(down, gram, fitted.index, fitted.down) <= reduce.output_error(
            down, gram, sliced.index, sliced.down) + 1e-12


def test_reduced_layer_slices_gate_and_up_rows():
    gate, up, down, h = _layer()
    red = reduce.reduce_layer(gate, up, down, h.T @ h, 6, "magnitude", "none", 0.0)
    assert torch.equal(red.gate, gate[red.index]) and torch.equal(red.up, up[red.index])
    assert torch.equal(red.down, down[:, red.index])
    assert red.index.tolist() == sorted(red.index.tolist()) and len(set(red.index.tolist())) == 6


def test_selection_scores():
    gate, up, down, h = _layer()
    gram = h.T @ h
    i = 3
    assert reduce.magnitude_scores(gate, up, down)[i] == pytest.approx(
        float(gate[i].norm() * up[i].norm() * down[:, i].norm()))
    assert reduce.activation_scores(gram, down)[i] == pytest.approx(float(h[:, i].norm() * down[:, i].norm()))


def test_reduce_layer_rejects_bad_k():
    gate, up, down, h = _layer()
    with pytest.raises(ValueError):
        reduce.reduce_layer(gate, up, down, h.T @ h, 0, "magnitude", "none", 0.0)
    with pytest.raises(ValueError):
        reduce.reduce_layer(gate, up, down, h.T @ h, 25, "magnitude", "none", 0.0)


# --- variants ---------------------------------------------------------------------

def test_variant_parse_round_trip_and_validation():
    assert Variant.parse("orig").spec == "orig"
    v = Variant.parse("ffn:deim:ls:0.25")
    assert (v.selection, v.recovery, v.keep, v.kept(3072)) == ("deim", "ls", 0.25, 768)
    assert v.name == "ffn-deim-ls-0.25"
    assert Variant.parse("ffn:none:none:0").kept(3072) == 0
    assert Variant.parse("gguf:artifacts/e01/x-q4.gguf").name == "gguf-x-q4"
    for bad in ("ffn:deim:ls:1", "ffn:deim:ls:0", "ffn:foo:ls:0.5", "ffn:deim:bar:0.5", "quant", "ffn:deim:ls"):
        with pytest.raises(ValueError):
            Variant.parse(bad)


class _MLP(nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(d, n, bias=False), nn.Linear(d, n, bias=False)
        self.down_proj = nn.Linear(n, d, bias=False)

    def forward(self, x):
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _Toy(nn.Module):
    def __init__(self, d=8, n=20, layers=3):
        super().__init__()
        self.config = type("C", (), {"intermediate_size": n})()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(nn.Module() for _ in range(layers))
        for block in self.model.layers:
            block.mlp = _MLP(d, n)


def _hidden(mlp, x):
    return nn.functional.silu(mlp.gate_proj(x)) * mlp.up_proj(x)


def test_apply_ffn_output_equals_reduced_map_and_counts_params():
    torch.manual_seed(0)
    model, d, n = _Toy().double(), 8, 20
    x = torch.randn(300, d, dtype=torch.float64)
    grams = {i: (h := _hidden(model.model.layers[i].mlp, x).detach()).T @ h for i in (1, 2)}
    ref = {i: [p.weight.detach().clone() for p in (m.gate_proj, m.up_proj, m.down_proj)]
           for i, m in ((i, model.model.layers[i].mlp) for i in (1, 2))}
    h_ref = {i: _hidden(model.model.layers[i].mlp, x).detach() for i in (1, 2)}
    before = param_counts(model, [1, 2])
    facts = apply_ffn(model, Variant.parse("ffn:activation:ls:0.5"), [1, 2], grams, 1e-3)
    after = param_counts(model, [1, 2])
    assert before["ffn_layers"] == 2 * 3 * d * n and after["ffn_layers"] == 2 * 3 * d * 10
    assert before["total"] - after["total"] == 2 * 3 * d * 10
    for i in (1, 2):
        assert facts[i]["k"] == 10
        red = reduce.reduce_layer(*ref[i], grams[i], 10, "activation", "ls", 1e-3)
        expected = h_ref[i][:, red.index] @ red.down.T
        assert torch.allclose(model.model.layers[i].mlp(x), expected, atol=1e-10)
    assert isinstance(model.model.layers[0].mlp, _MLP)


def test_keep_zero_removes_the_ffn():
    model = _Toy()
    apply_ffn(model, Variant.parse("ffn:none:none:0"), [0], {}, 0.0)
    assert isinstance(model.model.layers[0].mlp, ZeroMLP)
    x = torch.randn(3, 8)
    assert torch.equal(model.model.layers[0].mlp(x), torch.zeros_like(x))
    assert param_counts(model, [0])["ffn_layers"] == 0


# --- GGUF names and the report rule ----------------------------------------------

def test_gguf_names_map_to_hf_modules():
    assert gguf_weights.hf_name("token_embd.weight") == "model.embed_tokens.weight"
    assert gguf_weights.hf_name("output.weight") == "lm_head.weight"
    assert gguf_weights.hf_name("blk.13.ffn_down.weight") == "model.layers.13.mlp.down_proj.weight"
    assert gguf_weights.hf_name("blk.0.attn_k_norm.weight") == "model.layers.0.self_attn.k_norm.weight"
    with pytest.raises(KeyError):
        gguf_weights.hf_name("blk.0.ffn_gate_exps.weight")


class _TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(5, 3)
        self.lm_head = nn.Linear(3, 5, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight
        self.config = type("C", (), {"tie_word_embeddings": True})()


def test_gguf_without_output_weight_keeps_head_tied(monkeypatch, tmp_path):
    emb = np.arange(15, dtype=np.float32).reshape(5, 3)
    monkeypatch.setattr(gguf_weights, "read", lambda path: ({"model.embed_tokens.weight": emb},
                                                            {"model.embed_tokens.weight": "Q6_K"}))
    f = tmp_path / "t.gguf"
    f.write_bytes(b"x")
    model = _TinyLM()
    gguf_weights.load_into(model, f)
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert model.config.tie_word_embeddings
    assert torch.equal(model.lm_head.weight, torch.from_numpy(emb))


def test_gguf_with_output_weight_unties_head(monkeypatch, tmp_path):
    emb = np.zeros((5, 3), dtype=np.float32)
    out = np.ones((5, 3), dtype=np.float32)
    monkeypatch.setattr(gguf_weights, "read", lambda path: (
        {"model.embed_tokens.weight": emb, "lm_head.weight": out},
        {"model.embed_tokens.weight": "Q4_K", "lm_head.weight": "Q6_K"}))
    f = tmp_path / "t.gguf"
    f.write_bytes(b"x")
    model = _TinyLM()
    gguf_weights.load_into(model, f)
    assert model.lm_head.weight is not model.model.embed_tokens.weight
    assert torch.equal(model.lm_head.weight, torch.from_numpy(out))
    assert torch.equal(model.model.embed_tokens.weight, torch.from_numpy(emb))


@pytest.mark.parametrize(("ppl", "acc", "status"), [
    (21.0, 50.0, "holds"), (25.0, 47.0, "holds"), (25.1, 50.0, "degraded"), (21.0, 46.9, "degraded"),
    (40.0, 45.0, "degraded"), (40.1, 50.0, "collapsed"), (21.0, 39.9, "collapsed"),
])
def test_collapse_rule(ppl, acc, status):
    assert report.classify({"ppl": ppl, "acc_mean": acc}, {"ppl": 20.0, "acc_mean": 50.0}) == status


def test_time_l_memory_lines_are_parsed():
    from origami.ffn.llamacpp import parse_time_l

    stderr = ("        1.23 real         0.50 user         0.10 sys\n"
              "           669204480  maximum resident set size\n"
              "                   0  average shared memory size\n"
              "           195051008  peak memory footprint\n")
    assert parse_time_l(stderr) == {"max_rss_bytes": 669204480, "peak_footprint_bytes": 195051008}


# --- Gate 2 (docs/success-criteria.md) ---------------------------------------------

def test_wilson_interval_matches_known_values():
    lo, hi = report.wilson(0.44, 25)
    assert lo == pytest.approx(0.2667, abs=1e-3) and hi == pytest.approx(0.6293, abs=1e-3)
    assert report.wilson(0.0, 25)[0] == 0.0 and report.wilson(1.0, 25)[1] == 1.0
    with pytest.raises(ValueError):
        report.wilson(0.5, 0)


def _g2row(ppl=20.0, acc=50.0, own=(0.44, 0.76, 0.61), n=200, drops=None):
    drops = drops or {}
    return {"ppl": ppl, "acc": {t: acc - drops.get(t, 0.0) for t in report.TASKS},
            "acc_n": {t: n for t in report.TASKS},
            "own": dict(zip(report.OWN, own)), "own_n": dict(zip(report.OWN, (25, 25, 28)))}


def test_gate2_meets_when_every_check_passes():
    g = report.gate2(_g2row(ppl=20.9), _g2row())
    assert g["verdict"] == "meets" and g["failed"] == []
    assert g["noise_limited"]  # at n = 200 every public check is within its CI


@pytest.mark.parametrize(("row", "needle", "noise"), [
    (_g2row(ppl=21.1), "PPL", False),                              # +5.5 % PPL: firm
    (_g2row(own=(0.08, 0.76, 0.61)), "conversation_pass", False),  # the 44 % -> 8 % loophole
    (_g2row(drops={"arc_easy": 4.5}), "arc_easy", True),           # within the +-9.7 pt CI
    (_g2row(drops={t: 20.0 for t in report.TASKS}), "mean drop", False),
])
def test_gate2_fails_and_flags_noise(row, needle, noise):
    g = report.gate2(row, _g2row())
    assert g["verdict"] == "fails" and any(needle in f for f in g["failed"])
    assert g["noise_limited"] is noise


def test_gate2_needs_public_and_own_eval():
    assert report.gate2({"ppl": 20.0}, _g2row()) is None


def test_summarize_row_reads_the_full_bench_stage(tmp_path):
    # the row writer stores each stage under its own name, so score_full.json holds a "score_full" key
    tasks = {t: {"n_samples": 200, "metrics": {"acc": {"value": 0.5}}} for t in report.TASKS}
    score = {"wikitext2": {"ppl": 20.0, "n_windows": 10}, "tasks": tasks}
    base = {"build": {"params": {"total": 100, "ffn_layers": 10}, "gguf": {"bytes": 50}},
            "env": {"git": {"commit": "x", "dirty": False}}, "profile": {"limit": 200}}
    name = "gguf-m"
    (tmp_path / f"{name}.score.json").write_text(json.dumps({**base, "score": score}))
    full = {**score, "wikitext2": {"ppl": 21.0, "n_windows": 99}}
    (tmp_path / f"{name}.score_full.json").write_text(json.dumps({**base, "score_full": full}))
    row = report.summarize_row("E01", "gguf:/x/m.gguf", tmp_path)
    assert row["full"]["ppl"] == 21.0
    assert row["full"]["acc"]["arc_easy"] == 50.0
