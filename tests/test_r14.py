"""R14 tie and step-1 skip on a tiny synthetic Qwen3 config (no pretrained weights) and the verdict arithmetic."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from origami import r14


def tiny(seed: int = 0, layers: int = 4) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
                      tie_word_embeddings=True)
    model = Qwen3ForCausalLM(cfg).eval()
    with torch.no_grad():  # make each layer's norms distinct so a missed norm tie changes the output
        for p in model.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return model


def logits(model, ids):
    with torch.no_grad():
        return model(ids).logits


IDS = torch.arange(1, 17).unsqueeze(0)


def test_tie_shares_every_tensor_of_the_source_layer():
    model = tiny()
    names = r14.tie_layer(model, 1, 2)
    s, d = model.model.layers[1], model.model.layers[2]
    assert len(names) == 11 and names == [n for n, _ in s.named_parameters()]
    for name in names:
        assert d.get_parameter(name) is s.get_parameter(name)
        assert d.get_parameter(name).data_ptr() == s.get_parameter(name).data_ptr()
    assert d.self_attn.layer_idx == 2  # own KV-cache slot


def test_tied_model_equals_a_copy_with_layer_weights_copied():
    model = tiny()
    reference = copy.deepcopy(model)
    with torch.no_grad():
        for (_, src), (_, dst) in zip(reference.model.layers[1].named_parameters(),
                                      reference.model.layers[2].named_parameters()):
            dst.copy_(src)
    before = logits(model, IDS)
    r14.tie_layer(model, 1, 2)
    after = logits(model, IDS)
    assert torch.equal(after, logits(reference, IDS))
    assert not torch.allclose(before, after)  # layer 2's own weights are no longer used


def test_unique_params_drop_by_one_block():
    model = tiny()
    block = sum(p.numel() for p in model.model.layers[2].parameters())
    n0 = r14.unique_params(model)
    r14.tie_layer(model, 1, 2)
    assert r14.unique_params(model) == n0 - block


def test_variant_keeps_own_norms():
    model = tiny()
    own = {n: model.model.layers[2].get_submodule(n).weight for n in r14.NORMS}
    names = r14.tie_layer(model, 1, 2, keep_own=r14.NORMS)
    assert len(names) == 7 and all(".weight" in n and "norm" not in n for n in names)
    for n, w in own.items():
        assert model.model.layers[2].get_submodule(n).weight is w
        assert model.model.layers[1].get_submodule(n).weight is not w


def test_generation_with_cache_runs_after_tie():
    model = tiny()
    r14.tie_layer(model, 1, 2)
    with torch.no_grad():
        out = model.generate(IDS, max_new_tokens=3, do_sample=False, pad_token_id=0)
    assert out.shape == (1, 19)


def run(window_nll):
    return {"n_scored": sum(n for _, n in window_nll), "total_nll": sum(x for x, _ in window_nll),
            "ppl": 0.0, "windows": [{"begin": i, "end": i + 1, "nll": x, "n": n} for i, (x, n) in enumerate(window_nll)]}


def test_ratio_and_verdict_at_the_bar():
    at_bar = r14.BASELINE_TOTAL_NLL + r14.BASELINE_SCORED * math.log(1.25)
    assert r14.ratio(r14.BASELINE_TOTAL_NLL) == 1.0
    assert r14.ratio(at_bar) == pytest.approx(1.25, rel=1e-12)
    assert r14.verdict(1.25) == "PASS" and r14.verdict(1.2500001) == "FAIL"


def test_compare_pairs_windows_and_flags_a_straddle():
    n = r14.BASELINE_SCORED // 40
    base = r14.BASELINE_TOTAL_NLL / 40
    orig = run([(base, n)] * 40)
    shifts = [math.log(1.25) + (0.05 if i % 2 else -0.05) for i in range(40)]
    cand = run([(base + n * s, n) for s in shifts])
    out = r14.compare(orig, cand)
    assert out["ratio"] == pytest.approx(1.25, rel=1e-9)
    assert out["interval_contains_bar"]
    with pytest.raises(ValueError):
        r14.compare(orig, run([(base, n)] * 39 + [(base, n - 1)]))


def test_descriptive_control_has_no_verdict():
    n = r14.BASELINE_SCORED // 40
    base = r14.BASELINE_TOTAL_NLL / 40
    orig = run([(base, n)] * 40)
    worse = run([(base + n * (2.3 + (0.01 if i % 2 else -0.01)), n) for i in range(40)])
    out = r14.describe(orig, worse, "PASS")
    assert "verdict" not in out
    assert out["ratio"] == pytest.approx(math.exp(2.3), rel=1e-9) and out["other_side_of_bar"]
    assert {"ppl", "total_nll", "interval_nats", "interval_ratio", "interval_contains_bar"} <= out.keys()
    assert not r14.describe(orig, worse, "FAIL")["other_side_of_bar"]
    assert r14.describe(orig, orig, "FAIL")["other_side_of_bar"]


def test_reproduction_check():
    assert r14.reproduces(r14.BASELINE_TOTAL_NLL)
    assert not r14.reproduces(r14.BASELINE_TOTAL_NLL * (1 + 2e-6))


# Step 1: loop vs skip.

def test_skip_removes_one_layer_and_keeps_cache_slots_contiguous():
    model = tiny()
    kept = [model.model.layers[i] for i in (0, 1, 3)]
    kept_params = [[p for p in layer.parameters()] for layer in kept]
    block = sum(p.numel() for p in model.model.layers[2].parameters())
    n0 = r14.unique_params(model)
    r14.skip_layer(model, 2)
    assert len(model.model.layers) == 3 and model.config.num_hidden_layers == 3
    assert len(model.config.layer_types) == 3
    assert [layer.self_attn.layer_idx for layer in model.model.layers] == [0, 1, 2]
    for layer, params in zip(model.model.layers, kept_params):
        assert all(a is b for a, b in zip(layer.parameters(), params, strict=True))
    assert r14.unique_params(model) == n0 - block
    with pytest.raises(ValueError):
        r14.skip_layer(model, 3)


def built_without_layer_2(model):
    """An independently built 3-layer model holding copies of layers 0, 1, 3 of ``model``."""
    reference = tiny(seed=1, layers=3)
    rename = {"model.layers.2.": "model.layers.3."}
    state = model.state_dict()
    new = {}
    for name in reference.state_dict():
        src = name
        for a, b in rename.items():
            src = src.replace(a, b)
        new[name] = state[src].clone()
    reference.load_state_dict(new)
    return reference


def test_skip_model_equals_a_model_built_without_the_layer():
    model = tiny()
    reference = built_without_layer_2(model)
    before = logits(model, IDS)
    r14.skip_layer(model, 2)
    after = logits(model, IDS)
    assert torch.allclose(after, logits(reference, IDS), rtol=0, atol=1e-6)
    assert not torch.allclose(before, after)


def test_generation_with_cache_after_skip_matches_the_reference():
    model = tiny()
    reference = built_without_layer_2(model)
    r14.skip_layer(model, 2)
    with torch.no_grad():
        out = model.generate(IDS, max_new_tokens=4, do_sample=False, pad_token_id=0)
        ref = reference.generate(IDS, max_new_tokens=4, do_sample=False, pad_token_id=0)
        cache = model(IDS, use_cache=True).past_key_values
    assert out.shape == (1, 20) and torch.equal(out, ref)
    assert len(cache.layers) == 3


def test_skip_verdict_bar():
    assert r14.skip_verdict({"lo": -0.2, "hi": -1e-12}) == "PASS"
    assert r14.skip_verdict({"lo": 1e-12, "hi": 0.2}) == "FAIL"
    assert r14.skip_verdict({"lo": -0.1, "hi": 0.0}) == "INCONCLUSIVE"
    assert r14.skip_verdict({"lo": 0.0, "hi": 0.1}) == "INCONCLUSIVE"


def test_loop_vs_skip_is_tied_minus_skip():
    n = r14.BASELINE_SCORED // 40
    skip = run([(3.0 * n, n)] * 40)
    better_loop = run([((3.0 - 0.1 + (0.01 if i % 2 else -0.01)) * n, n) for i in range(40)])
    out = r14.loop_vs_skip(better_loop, skip)
    assert out["interval_nats"]["mean_diff"] == pytest.approx(-0.1, rel=1e-9)
    assert out["verdict"] == "PASS" and out["mean_ratio"] == pytest.approx(math.exp(-0.1), rel=1e-9)
    assert r14.loop_vs_skip(skip, better_loop)["verdict"] == "FAIL"
    assert r14.loop_vs_skip(skip, skip)["verdict"] == "INCONCLUSIVE"
    with pytest.raises(ValueError):
        r14.loop_vs_skip(skip, run([(3.0 * n, n)] * 39))


def test_descriptive_skip_has_no_verdict_or_bar():
    n = r14.BASELINE_SCORED // 40
    orig = run([(3.0 * n, n)] * 40)
    out = r14.describe_skip(orig, run([((3.1 + (0.01 if i % 2 else -0.01)) * n, n) for i in range(40)]))
    assert "verdict" not in out and "interval_contains_bar" not in out
    assert {"ppl", "total_nll", "ratio", "interval_nats", "interval_ratio"} <= out.keys()


def test_window_mismatches():
    saved = run([(1000.0, 2047), (2000.0, 2047)])["windows"]
    assert r14.window_mismatches(saved, saved) == []
    assert r14.window_mismatches(saved, saved[:1]) == []
    close = [dict(saved[0], nll=1000.0 * (1 + 0.5e-6))]
    assert r14.window_mismatches(saved, close) == []
    far = [dict(saved[0], nll=1000.0 * (1 + 2e-6)), saved[1]]
    assert [m["window"] for m in r14.window_mismatches(saved, far)] == [0]
    moved = [saved[0], dict(saved[1], begin=7)]
    assert [m["window"] for m in r14.window_mismatches(saved, moved)] == [1]
    with pytest.raises(ValueError):
        r14.window_mismatches(saved[:1], saved)


def test_env_mismatches():
    env = {"packages": {"torch": "2.15.0", "transformers": "5.27.0", "numpy": "2.5.5"}, "model_revision": "abc"}
    assert r14.env_mismatches(env, env) == []
    assert r14.env_mismatches(env, dict(env, packages=dict(env["packages"], numpy="9"))) == []
    assert len(r14.env_mismatches(env, dict(env, packages=dict(env["packages"], torch="2.16.0")))) == 1
    assert len(r14.env_mismatches(env, dict(env, model_revision="def"))) == 1


# main_skip driven end to end with every model load and PPL pass replaced (no weights are read).

ORIG_PARAMS, SKIP_PARAMS = 596_049_920, 580_318_976
FAKE_ENV = {"packages": {"torch": "t", "transformers": "v"}, "model_revision": "rev"}


def grid(per_token: float) -> list[dict]:
    return [{"begin": 2048 * i, "end": 2048 * (i + 1), "n": 2047, "nll": 2047 * per_token} for i in range(40)]


def r14_bytes(tied_windows=None) -> bytes:
    return json.dumps({"env": FAKE_ENV, "original_rerun": {"windows": grid(3.0)},
                       "tied": {"windows": tied_windows or grid(3.1)},
                       "unique_params": {"tied": 580_318_976}}).encode()


class SkipReached(Exception):
    pass


class FakeR14:
    """Stand-in for the files, loads and passes ``main_skip`` touches; records the order of the passes."""

    def __init__(self, monkeypatch, tmp_path, *, raw=None, text=None, orig=None, tied0=None, skip=None,
                 params=(ORIG_PARAMS, SKIP_PARAMS), layers=28, stop_at_skip=True):
        self.raw = raw or r14_bytes()
        self.calls, self.reads = [], []
        self.orig, self.tied0, self.skip = orig or grid(3.0), tied0 or grid(3.1)[:1], skip or grid(3.2)
        self.params, self.layers, self.stop_at_skip = params, layers, stop_at_skip
        out = mock.Mock()
        out.read_bytes.side_effect = lambda: self.reads.append("bytes") or self.raw
        out.read_text.side_effect = lambda *a, **k: self.reads.append("text") or (text or self.raw.decode())
        self.out_file = tmp_path / "skip.json"
        for name, value in {
            "OUT": out, "SKIP_OUT": self.out_file, "R14_SHA256": hashlib.sha256(self.raw).hexdigest(),
            "competing_jobs": lambda: [], "rel": lambda p: "r14.json", "load": self.load,
            "tie_layer": self.tie, "skip_layer": self.drop, "unique_params": self.count, "_ppl": self.ppl,
        }.items():
            monkeypatch.setattr(r14, name, value)
        monkeypatch.setattr(r14.envinfo, "collect", lambda: FAKE_ENV)

    def load(self, device, dtype):
        layers = [SimpleNamespace(self_attn=SimpleNamespace(layer_idx=i)) for i in range(self.layers)]
        model = SimpleNamespace(model=SimpleNamespace(layers=layers), state="original")
        return SimpleNamespace(model=model, tokenizer=None)

    def tie(self, model, src, dst, keep_own=()):
        model.state = "tied"

    def drop(self, model, drop):
        del model.model.layers[drop]
        for i, layer in enumerate(model.model.layers):
            layer.self_attn.layer_idx = i
        model.state = "skip"

    def count(self, model):
        return self.params[0] if model.state != "skip" else self.params[1]

    def ppl(self, model, tokenizer, windows=r14.WINDOWS):
        self.calls.append((model.state, windows))
        if model.state == "skip" and self.stop_at_skip:
            raise SkipReached
        rows = {"original": self.orig, "tied": self.tied0, "skip": self.skip}[model.state]
        return {"windows": [dict(w) for w in rows], "n_scored": sum(w["n"] for w in rows),
                "total_nll": sum(w["nll"] for w in rows), "ppl": 1.0}, 0.0

    def record(self) -> dict:
        def strict(c):
            raise ValueError(f"non-standard JSON constant {c}")
        return json.loads(self.out_file.read_text(), parse_constant=strict)


def test_main_skip_reaches_the_skip_pass_on_clean_input(monkeypatch, tmp_path):
    fake = FakeR14(monkeypatch, tmp_path, stop_at_skip=False)
    r14.main_skip()
    rec = fake.record()
    assert rec["verdict"] == "PASS" and fake.calls[-1] == ("skip", 40)


def test_reproduction_runs_original_all_windows_then_tied_first_window(monkeypatch, tmp_path):
    fake = FakeR14(monkeypatch, tmp_path)
    with pytest.raises(SkipReached):
        r14.main_skip()
    assert fake.calls == [("original", 40), ("tied", 1), ("skip", 40)]


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_window_is_a_mismatch(bad):
    saved = grid(3.0)[:1]
    assert r14.window_mismatches(saved, [dict(saved[0], nll=bad)])
    assert r14.window_mismatches([dict(saved[0], nll=bad)], saved)
    assert r14.window_mismatches([dict(saved[0], nll=bad)], [dict(saved[0], nll=bad)])


@pytest.mark.parametrize("where", ["original", "tied"])
def test_nan_in_the_reproduction_check_stops_before_the_skip_pass(monkeypatch, tmp_path, where):
    rows = grid(3.0) if where == "original" else grid(3.1)[:1]
    rows[0]["nll"] = math.nan
    fake = FakeR14(monkeypatch, tmp_path, **({"orig": rows} if where == "original" else {"tied0": rows}))
    with pytest.raises(SystemExit):
        r14.main_skip()
    assert ("skip", 40) not in fake.calls
    rec = fake.record()  # valid JSON despite the NaN
    assert rec["verdict"] is None and rec["reproduction"]["mismatches"]


def test_non_finite_skip_run_gets_no_verdict(monkeypatch, tmp_path):
    skip = grid(3.2)
    skip[5]["nll"] = math.inf
    fake = FakeR14(monkeypatch, tmp_path, skip=skip, stop_at_skip=False)
    with pytest.raises(SystemExit):
        r14.main_skip()
    rec = fake.record()
    assert rec["verdict"] is None and "primary" not in rec
    with pytest.raises(ValueError):
        r14.loop_vs_skip({"windows": grid(3.1), "n_scored": 81880}, {"windows": skip, "n_scored": 81880})


def test_r14_record_is_hashed_and_parsed_from_one_read(monkeypatch, tmp_path):
    changed = grid(3.1)
    changed[39]["nll"] += 123.0
    fake = FakeR14(monkeypatch, tmp_path, text=r14_bytes(changed).decode(), stop_at_skip=False)
    r14.main_skip()
    assert fake.reads == ["bytes"]
    assert fake.record()["primary"]["interval_nats"]["mean_diff"] == pytest.approx(-0.1, rel=1e-9)


@pytest.mark.parametrize("params,layers", [((ORIG_PARAMS + 1, SKIP_PARAMS), 28),
                                           ((ORIG_PARAMS, SKIP_PARAMS - 1), 28),
                                           ((ORIG_PARAMS, SKIP_PARAMS), 29)])
def test_registered_layer_and_parameter_counts_are_hard_stops(monkeypatch, tmp_path, params, layers):
    fake = FakeR14(monkeypatch, tmp_path, params=params, layers=layers)
    with pytest.raises(SystemExit):
        r14.main_skip()
    assert ("skip", 40) not in fake.calls
    rec = fake.record()
    assert rec["verdict"] is None and rec["structure"]["mismatches"]


def test_registered_counts_are_recorded(monkeypatch, tmp_path):
    fake = FakeR14(monkeypatch, tmp_path, stop_at_skip=False)
    r14.main_skip()
    s = fake.record()["structure"]
    assert s["layers"] == {"original": 28, "skip": 27} and s["layer_idx_contiguous"]
    assert s["unique_params"] == {"original": ORIG_PARAMS, "skip": SKIP_PARAMS, "dropped": ORIG_PARAMS - SKIP_PARAMS}
    assert s["mismatches"] == []
