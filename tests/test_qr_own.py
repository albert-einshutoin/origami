"""origami.qr_own and scripts/qr_optionc_stats.py: the option C conversation extension (looks at 300 / 400 / 500)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from origami import qr_own

REPO = Path(__file__).resolve().parents[1]
OUT = "results/qr/qwen3-0.6b"
STORED = REPO / OUT / "tied-q6_k/own/own_stats.json"


def _pairs(prefix: str, n: int, orig_ok, cand_ok) -> tuple[dict, dict]:
    ids = [f"{prefix}-{i:03d}" for i in range(n)]
    return {i: orig_ok(j) for j, i in enumerate(ids)}, {i: cand_ok(j) for j, i in enumerate(ids)}


def _base():
    # the stored tied-q6_k conversation table: both 47, orig_only 31, cand_only 33, neither 89
    cells = [(True, True)] * 47 + [(True, False)] * 31 + [(False, True)] * 33 + [(False, False)] * 89
    return _pairs("conv2", 200, lambda j: cells[j][0], lambda j: cells[j][1])


@pytest.mark.parametrize("k", [1, 2, 3])
def test_join_reaches_each_registered_look(k):
    batches = [_pairs(f"c{b}", 100, lambda j: j % 2 == 0, lambda j: j % 3 == 0) for b in range(1, k + 1)]
    orig, cand = qr_own.join(_base(), batches)
    s = qr_own.endpoint(orig, cand, "conversation", 30)
    assert s["n"] == 200 + 100 * k
    assert s["both"] + s["orig_only"] + s["cand_only"] + s["neither"] == s["n"]
    assert s["orig_k"] == 78 + 50 * k and s["cand_k"] == 80 + 34 * k


@pytest.mark.parametrize("n,cand_k,verdict", [(300, 120, "PASS"), (400, 160, "PASS"), (500, 200, "PASS"),
                                              (500, 140, "FAIL"), (300, 80, "FAIL")])
def test_endpoint_synthetic_tables(n, cand_k, verdict):
    orig, cand = _pairs("x", n, lambda j: j < 120 * n // 300, lambda j: j < cand_k)
    s = qr_own.endpoint(orig, cand, "conversation", 30)
    assert (s["n"], s["cand_k"], s["verdict"]) == (n, cand_k, verdict)


def test_duplicate_id_across_batches_is_rejected():
    b1 = _pairs("c1", 100, bool, bool)
    with pytest.raises(qr_own.JoinError, match="already used"):
        qr_own.join(_base(), [b1, b1])


def test_batch_reusing_an_original_id_is_rejected():
    o, c = _pairs("conv2", 100, bool, bool)
    with pytest.raises(qr_own.JoinError, match="already used"):
        qr_own.join(_base(), [(o, c)])


def test_batch_must_be_100_matched_items_and_nothing_past_500():
    with pytest.raises(qr_own.JoinError, match="expected 100"):
        qr_own.join(_base(), [_pairs("c1", 99, bool, bool)])
    o, c = _pairs("c1", 100, bool, bool)
    with pytest.raises(qr_own.JoinError, match="ids differ"):
        qr_own.join(_base(), [(o, {**c, "extra": True})])
    with pytest.raises(qr_own.JoinError, match="at most 3"):
        qr_own.join(_base(), [_pairs(f"c{b}", 100, bool, bool) for b in range(1, 5)])
    with pytest.raises(qr_own.JoinError, match="allowed"):
        qr_own.endpoint(*_pairs("x", 600, bool, bool), "conversation", 30)


@pytest.mark.parametrize("cat", ["extraction", "tool_calling"])
@pytest.mark.parametrize("n", [199, 300, 400, 500])
def test_other_categories_still_require_200(cat, n):
    with pytest.raises(qr_own.JoinError, match="allowed"):
        qr_own.endpoint(*_pairs("x", n, bool, bool), cat, 60)


def test_n200_reproduces_the_stored_tied_q6_k_conversation_endpoint():
    stored = json.loads(STORED.read_text())["conversation"]
    assert qr_own.endpoint(*_base(), "conversation", 30) == stored


@pytest.mark.skipif(not (REPO / OUT / "tied-q6_k/own/own_records.jsonl").exists(), reason="local own records absent")
def test_n200_from_the_real_records_reproduces_every_stored_endpoint():
    def recs(p, cat, key):
        return {r["id"]: bool(r["score"][key]) for r in map(json.loads, open(REPO / p)) if r["category"] == cat}
    cfg = {"conversation": ("results/e01_tiers/qwen3-0.6b/e19_bf16_none_records.jsonl", "pass", 30),
           "extraction": (f"{OUT}/bf16_own_records.jsonl", "exact", 60),
           "tool_calling": (f"{OUT}/bf16_own_records.jsonl", "exact", 35)}
    stored = json.loads(STORED.read_text())
    for cat, (bp, key, floor) in cfg.items():
        got = qr_own.endpoint(recs(bp, cat, key), recs(f"{OUT}/tied-q6_k/own/own_records.jsonl", cat, key), cat, floor)
        assert got == stored[cat]


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _rows(d: dict) -> list[dict]:
    return [{"id": i, "category": "conversation", "score": {"pass": ok}} for i, ok in d.items()]


def _look_fixture(root: Path, k: int, dup: bool = False) -> None:
    o, c = _base()
    _write(root / "results/e01_tiers/qwen3-0.6b/e19_bf16_none_records.jsonl", _rows(o))
    _write(root / OUT / "probe/own/own_records.jsonl", _rows(c))
    frozen = {"conversation": qr_own.endpoint(o, c, "conversation", 30), "extraction": {"verdict": "PASS"},
              "tool_calling": {"verdict": "PASS"}}
    (root / OUT / "probe/own/own_stats.json").write_text(json.dumps(frozen))
    for b in range(1, k + 1):
        bo, bc = _pairs("c1" if dup else f"c{b}", 100, lambda j: True, lambda j: True)
        _write(root / OUT / f"optionc/batch{b}/bf16_records.jsonl", _rows(bo))
        _write(root / OUT / f"optionc/batch{b}/probe_records.jsonl", _rows(bc))


def _run(root: Path, k: int) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    return subprocess.run([sys.executable, str(REPO / "scripts/qr_optionc_stats.py"), "probe", str(k)],
                          cwd=root, env=env, capture_output=True, text=True)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_look_script_writes_the_look_and_carries_frozen_endpoints(tmp_path, k):
    _look_fixture(tmp_path, k)
    r = _run(tmp_path, k)
    assert r.returncode == 0, r.stderr
    n = 200 + 100 * k
    look = json.loads((tmp_path / OUT / f"probe/own/optionc_look{n}.json").read_text())
    assert look["look_n"] == look["conversation"]["n"] == n
    assert look["conversation"]["orig_k"] == 78 + 100 * k and look["conversation"]["cand_k"] == 80 + 100 * k
    assert look["extraction"] == {"verdict": "PASS"} and look["tool_calling"] == {"verdict": "PASS"}


def test_look_script_rejects_duplicate_ids_and_a_fourth_batch(tmp_path):
    _look_fixture(tmp_path, 2, dup=True)
    r = _run(tmp_path, 2)
    assert r.returncode != 0 and "already used" in r.stderr
    assert _run(tmp_path, 4).returncode != 0
