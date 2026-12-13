"""Arm I and Q5 pre-registered code: counting rules, verdicts, raw-text Gram, ridge pick, maps variant."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from origami import armi
from origami.ffn import q5, rawgram, reduce
from origami.ffn.variants import Variant, apply_maps
from origami.paths import PROJECT_ROOT

RECORDS = PROJECT_ROOT / "results"


def _records(path: str) -> list[dict]:
    if not (RECORDS / path).is_file():
        pytest.skip("per-item eval records are kept local in the public tree")
    return [json.loads(line) for line in (RECORDS / path).read_text(encoding="utf-8").splitlines()]


# --- counting rules on committed records ---

@pytest.mark.parametrize(("path", "own", "calls"), [
    ("ffn/eval_outputs/ffn-activation-none-0.5.jsonl", 35, 11),  # arm A
    ("ffn/eval_outputs/ffn-activation-ls-0.5.jsonl", 49, 16),  # arm B
    ("q2/qwen3-0.6b/T.eval_outputs.jsonl", 36, 7),  # T
    ("ffn/eval_outputs/gguf-qwen3-0.6b-q4_k_m.jsonl", 33, 6),  # E01
    ("ffn/eval_outputs/orig.jsonl", 47, 16),  # original
])
def test_counts_reproduce_committed_records(path, own, calls):
    records = _records(path)
    tc = armi.tool_calls(records, armi.expected_calls())
    assert armi.own_count(records) == own
    assert tc["calls_made_on_call_expected"] == calls
    assert (tc["call_expected_n"], tc["no_call_n"]) == (24, 4)


def test_own_count_rejects_missing_or_duplicate_items():
    records = _records("q2/qwen3-0.6b/T.eval_outputs.jsonl")
    with pytest.raises(ValueError):
        armi.own_count(records[:-1])
    with pytest.raises(ValueError):
        armi.own_count(records[:-1] + records[:1])


@pytest.mark.parametrize(("own", "ppl", "want"), [
    (41, 18.62, "PASS"), (78, 1.0, "PASS"), (41, 18.6201, "INCONCLUSIVE"), (40, 10.0, "INCONCLUSIVE"),
    (37, 18.0, "INCONCLUSIVE"), (36, 10.0, "FAIL"), (0, 99.0, "FAIL"),
])
def test_arm_i_verdict_boundaries(own, ppl, want):
    assert armi.verdict(own, ppl) == want


def test_parse_ppl():
    out = "chunk ...\nFinal estimate: PPL = 18.4321 +/- 0.51234\nllama_perf_context_print: ..."
    assert armi.parse_ppl(out) == (18.4321, 0.51234)
    with pytest.raises(ValueError):
        armi.parse_ppl("no estimate here")


@pytest.mark.parametrize(("ppl", "own", "ratios", "want"), [
    (20.762, 45, [1.2, 1.0, 1.0, 1.0], "PASS"),
    (20.7621, 45, [1.0] * 4, "INCONCLUSIVE"),
    (20.0, 44, [1.0] * 4, "INCONCLUSIVE"),
    (20.0, 50, [1.0, 1.0, 1.0, 1.2001], "INCONCLUSIVE"),
    (20.97, 42, [9.0] * 4, "INCONCLUSIVE"),
    (20.9701, 60, [1.0] * 4, "FAIL"),
    (20.0, 41, [1.0] * 4, "FAIL"),
])
def test_q5_verdict_boundaries(ppl, own, ratios, want):
    assert q5.verdict(ppl, own, dict(zip(q5.LAYERS, ratios))) == want


# --- ridge pick (owner pick F) ---

def test_pick_ridge_lowest_mean_and_tie_to_larger():
    assert q5.pick_ridge({1e-6: [3.0, 3.0], 1e-4: [1.0, 3.0], 1e-2: [2.5, 2.5]}) == 1e-4
    assert q5.pick_ridge({1e-6: [1.0, 3.0], 1e-4: [2.0, 2.0], 1e-1: [5.0, 5.0]}) == 1e-4
    with pytest.raises(ValueError):
        q5.pick_ridge({})


def test_fit_uses_select_gram_for_index_and_fit_gram_for_map():
    torch.manual_seed(0)
    d, n, k = 6, 12, 5
    weights = {3: tuple(torch.randn(*s, dtype=torch.float64) for s in ((n, d), (n, d), (d, n)))}
    grams = {}
    for name in ("select", "fit", "hold"):
        h = torch.randn(40, n, dtype=torch.float64)
        grams[name] = {3: h.T @ h}
    out = q5.fit(weights, grams["select"], grams["fit"], grams["hold"], k=k, grid=(1e-6, 1e-1))
    want_index, _ = reduce.select("activation", *weights[3], grams["select"][3], k)
    assert torch.equal(out["index"][3], want_index)
    m = reduce.ls_map(weights[3][2], grams["fit"][3], want_index, out["ridge"])
    assert torch.allclose(out["maps"][3], m)
    assert len(out["table"]) == 2 and out["ridge"] in (1e-6, 1e-1)
    row = out["at_ridge"][0]
    assert row["ratio"] == pytest.approx(row["held_out"] / row["in_sample"])


# --- raw-text Gram (owner pick E) ---

def test_windows_cover_every_token_once():
    assert rawgram.windows(5, 2) == [(0, 2), (2, 4), (4, 5)]
    assert rawgram.windows(4, 2) == [(0, 2), (2, 4)]
    assert rawgram.windows(0, 2) == []
    with pytest.raises(ValueError):
        rawgram.windows(3, 0)


def test_first_difference():
    assert rawgram.first_difference([1, 2, 3], [1, 2, 3]) is None
    assert rawgram.first_difference([1, 2, 3], [1, 9, 3]) == 1
    assert rawgram.first_difference([1, 2], [1, 2, 3]) == 2


class _MLP(nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(d, n, bias=False), nn.Linear(d, n, bias=False)
        self.down_proj = nn.Linear(n, d, bias=False)

    def forward(self, x):
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _Decoder(nn.Module):
    """Embedding + residual FFN blocks; called like ``model.model(input_ids=...)``."""

    def __init__(self, vocab=11, d=6, n=10, layers=3):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList(nn.Module() for _ in range(layers))
        for block in self.layers:
            block.mlp = _MLP(d, n)

    def forward(self, input_ids):
        x = self.embed(input_ids)
        hs = []
        for block in self.layers:
            hs.append(nn.functional.silu(block.mlp.gate_proj(x)) * block.mlp.up_proj(x))
            x = x + block.mlp(x)
        return hs


def test_accumulate_equals_direct_gram_per_window():
    torch.manual_seed(0)
    dec = _Decoder()
    ids = torch.randint(0, 11, (7,)).tolist()
    acc = rawgram.accumulate(dec, ids, [0, 2], 10, "cpu", size=3)
    assert (acc["n_windows"], acc["n_tokens"], acc["last_window_tokens"]) == (3, 7, 1)
    for layer in (0, 2):
        want = torch.zeros(10, 10, dtype=torch.float64)
        for b, e in rawgram.windows(7, 3):
            with torch.no_grad():
                h = dec(torch.tensor(ids[b:e])[None])[layer][0].double()
            want += h.T @ h
        assert torch.allclose(acc["grams"][layer], want)
    assert not any(blk.mlp.down_proj._forward_pre_hooks for blk in dec.layers)


# --- maps variant (arm C) ---

def test_maps_variant_round_trip():
    v = Variant.parse("maps:.cache/q5/armC_maps.safetensors")
    assert v.kind == "maps" and v.spec == "maps:.cache/q5/armC_maps.safetensors"
    assert v.name == "maps-armC_maps"


def test_apply_maps_matches_reduced_layer():
    torch.manual_seed(0)
    dec = _Decoder(d=6, n=10)
    model = nn.Module()
    model.model = dec
    mlp = dec.layers[1].mlp
    index = torch.tensor([0, 3, 4, 8])
    m = torch.randn(6, 4, dtype=torch.float64)
    x = torch.randn(5, 6)
    with torch.no_grad():
        h = (nn.functional.silu(mlp.gate_proj(x)) * mlp.up_proj(x))[:, index]
        want = (h.double() @ m.T).float()
    facts = apply_maps(model, [1], {"layer_01.index": index, "layer_01.down": m})
    with torch.no_grad():
        got = dec.layers[1].mlp(x)
    assert torch.allclose(got, want, atol=1e-5)
    assert facts[1]["k"] == 4
    with pytest.raises(ValueError):
        apply_maps(model, [0], {"layer_00.index": index, "layer_00.down": torch.zeros(6, 3)})


def test_runner_scripts_print_usage_on_bad_args():
    import subprocess
    import sys

    for script in ("armI_run.py", "q5_run.py"):
        proc = subprocess.run([sys.executable, str(Path(PROJECT_ROOT, "scripts", script)), "nope"],
                              capture_output=True, text=True, cwd=PROJECT_ROOT)
        assert proc.returncode != 0 and "Usage" in proc.stderr


# --- codex FAIL 7413d54, finding 3: the Q5 verdict needs exactly the four registered layers' ratios, all finite ---

_RATIOS_OK = {12: 1.0, 13: 1.1, 14: 1.2, 15: 0.9}


@pytest.mark.parametrize("ratios", [
    {},  # empty
    {12: 1.0, 13: 1.0, 14: 1.0},  # 3 layers
    {**_RATIOS_OK, 16: 1.0},  # an extra layer
    {**_RATIOS_OK, 14: float("nan")},  # NaN
    {**_RATIOS_OK, 15: float("inf")},  # not finite
    [1.0, 1.0, 1.0, 1.0],  # a bare list names no layer
])
def test_q5_verdict_refuses_malformed_ratios(ratios):
    with pytest.raises(ValueError):
        q5.verdict(20.0, 50, ratios)


def test_q5_verdict_passes_with_the_four_registered_layers():
    assert q5.verdict(20.762, 45, _RATIOS_OK) == "PASS"


# --- codex FAIL 7413d54, finding 2: imatrix() is bound to a successful tool guard record ---

def _armi_run(monkeypatch, tmp_path):
    import importlib
    import sys

    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "scripts"))
    sys.modules.pop("armI_run", None)
    mod = importlib.import_module("armI_run")
    calls = []
    monkeypatch.setattr(mod, "OUT", tmp_path / "out")
    monkeypatch.setattr(mod, "WORK", tmp_path / "work")
    monkeypatch.setattr(mod, "_check_disk", lambda: None)
    monkeypatch.setattr(mod, "check", lambda path, sha: {"path": str(path), "bytes": mod.TIED_BF16_BYTES, "sha256": sha})
    monkeypatch.setattr(mod, "timed", lambda cmd, **kw: calls.append(cmd) or {"exit": 1, "_out": ""})
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **kw: calls.append(a) or None)
    return mod, calls


def _guard_record(mod, status="ok"):
    hashes = {"llama-server": mod.LLAMA_SERVER_SHA256, "llama-imatrix": "a" * 64, "llama-quantize": "b" * 64}
    mod.write("tool.json", {"status": status, "after": hashes, "changed_existing": [], "added": ["llama-imatrix"]})
    return hashes


@pytest.mark.parametrize("case", ["missing", "failed", "tampered", "no_status"])
def test_imatrix_refuses_without_a_good_tool_guard_record(monkeypatch, tmp_path, case):
    mod, calls = _armi_run(monkeypatch, tmp_path)
    hashes = {}
    if case == "failed":
        hashes = _guard_record(mod, status="failed")
    elif case in ("tampered", "no_status"):
        hashes = _guard_record(mod)
        if case == "no_status":
            rec = mod.read("tool.json")
            del rec["status"]
            mod.write("tool.json", rec)
    current = {**hashes, "llama-imatrix": "c" * 64} if case == "tampered" else hashes
    monkeypatch.setattr(mod, "bin_hashes", lambda: current)
    with pytest.raises(SystemExit):
        mod.imatrix()
    assert calls == []


def test_imatrix_refuses_while_b1_is_pending_owner(monkeypatch, tmp_path):
    mod, calls = _armi_run(monkeypatch, tmp_path)
    hashes = _guard_record(mod)
    monkeypatch.setattr(mod, "bin_hashes", lambda: hashes)
    monkeypatch.setattr(mod, "PROCESS_OUTPUT", None, raising=False)
    with pytest.raises(SystemExit):
        mod.imatrix()
    assert calls == []


@pytest.mark.parametrize(("process_output", "flag"), [(False, False), (True, True)])
def test_imatrix_runs_the_command_after_a_good_guard(monkeypatch, tmp_path, process_output, flag):
    mod, calls = _armi_run(monkeypatch, tmp_path)
    hashes = _guard_record(mod)
    monkeypatch.setattr(mod, "bin_hashes", lambda: hashes)
    monkeypatch.setattr(mod, "PROCESS_OUTPUT", process_output)
    with pytest.raises(SystemExit):  # the stubbed command exits 1
        mod.imatrix()
    assert len(calls) == 1 and ("--process-output" in calls[0]) == flag


def test_b1_is_the_owner_pick_a_tool_default(monkeypatch, tmp_path):
    # Owner pick B1 (a), "標準のまま": no --process-output, the b13151 default.
    mod, calls = _armi_run(monkeypatch, tmp_path)
    assert mod.PROCESS_OUTPUT is False
    hashes = _guard_record(mod)
    monkeypatch.setattr(mod, "bin_hashes", lambda: hashes)
    with pytest.raises(SystemExit):  # the stubbed command exits 1
        mod.imatrix()
    assert len(calls) == 1 and "--process-output" not in calls[0]
