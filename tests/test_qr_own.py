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


def _rows(d: dict, k: int | None = None, model: str | None = None) -> list[dict]:
    extra = {} if k is None else {"batch_sha256": qr_own.BATCH_SHA256[k], "model_sha256": qr_own.MODEL_SHA256[model]}
    return [{"id": i, "category": "conversation", "score": {"pass": ok}, **extra} for i, ok in d.items()]


def _flip(j: int) -> tuple[bool, bool]:
    # 50 reference-only and 50 candidate-only passes: drop 0, wide interval, INCONCLUSIVE at 300 / 400 / 500
    return j < 50, j >= 50


def _all_pass(j: int) -> tuple[bool, bool]:
    return True, True


def _batch(k: int, cell=_flip) -> tuple[dict, dict]:
    ids = qr_own.BATCH_IDS[k]
    return {i: cell(j)[0] for j, i in enumerate(ids)}, {i: cell(j)[1] for j, i in enumerate(ids)}


def _base_fixture(root: Path, cand: str = "tied-q6_k") -> None:
    o, c = _base()
    _write(root / "results/e01_tiers/qwen3-0.6b/e19_bf16_none_records.jsonl", _rows(o))
    _write(root / OUT / f"{cand}/own/own_records.jsonl", _rows(c))
    frozen = {"conversation": qr_own.endpoint(o, c, "conversation", 30), "extraction": {"verdict": "PASS"},
              "tool_calling": {"verdict": "PASS"}}
    (root / OUT / f"{cand}/own/own_stats.json").write_text(json.dumps(frozen))


def _write_batch(root: Path, k: int, bo: dict, bc: dict, cand: str = "tied-q6_k",
                 orig_model: str = "bf16", cand_model: str = "tied-q6_k") -> None:
    _write(root / OUT / f"optionc/batch{k}/bf16_records.jsonl", _rows(bo, k, orig_model))
    _write(root / OUT / f"optionc/batch{k}/{cand}_records.jsonl", _rows(bc, k, cand_model))


def _run(root: Path, k: int, cand: str = "tied-q6_k") -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    return subprocess.run([sys.executable, str(REPO / "scripts/qr_optionc_stats.py"), cand, str(k)],
                          cwd=root, env=env, capture_output=True, text=True)


def _looks(root: Path, cand: str = "tied-q6_k") -> list[str]:
    d = root / OUT / f"{cand}/own"
    return sorted(p.name for p in d.glob("optionc_look*.json")) if d.exists() else []


def test_look_script_runs_the_registered_sequence_and_carries_frozen_endpoints(tmp_path):
    _base_fixture(tmp_path)
    for k in (1, 2, 3):
        _write_batch(tmp_path, k, *_batch(k))
        r = _run(tmp_path, k)
        assert r.returncode == 0, r.stderr
        n = 200 + 100 * k
        look = json.loads((tmp_path / OUT / f"tied-q6_k/own/optionc_look{n}.json").read_text())
        assert look["look_n"] == look["conversation"]["n"] == n and look["batches"] == k
        assert look["conversation"]["orig_k"] == 78 + 50 * k and look["conversation"]["cand_k"] == 80 + 50 * k
        assert look["conversation"]["verdict"] == "INCONCLUSIVE"
        assert look["code_sha256"] == qr_own.look_code_sha256()
        assert look["extraction"] == {"verdict": "PASS"} and look["tool_calling"] == {"verdict": "PASS"}


def test_codex_counterexample_unregistered_candidate_and_ids_is_refused(tmp_path):
    # codex's reproduction on 5547f9a: an unregistered candidate with 100 ids outside BATCH_IDS wrote optionc_look300
    _base_fixture(tmp_path, cand="probe")
    bo, bc = _pairs("c1", 100, lambda j: True, lambda j: True)
    _write(tmp_path / OUT / "optionc/batch1/bf16_records.jsonl", _rows(bo))
    _write(tmp_path / OUT / "optionc/batch1/probe_records.jsonl", _rows(bc))
    r = _run(tmp_path, 1, cand="probe")
    assert r.returncode != 0
    assert _looks(tmp_path, "probe") == []


@pytest.mark.parametrize("cand", ["probe", "tied-q8_0", "bf16"])
def test_wrong_candidate_is_refused(tmp_path, cand):
    _base_fixture(tmp_path, cand=cand)
    _write_batch(tmp_path, 1, *_batch(1), cand=cand)
    r = _run(tmp_path, 1, cand=cand)
    assert r.returncode != 0 and "tied-q6_k" in r.stderr
    assert _looks(tmp_path, cand) == []


def test_wrong_id_is_refused(tmp_path):
    _base_fixture(tmp_path)
    bo, bc = _batch(1)
    bo = {("convc-999" if i == "convc-050" else i): v for i, v in bo.items()}
    bc = {("convc-999" if i == "convc-050" else i): v for i, v in bc.items()}
    _write_batch(tmp_path, 1, bo, bc)
    r = _run(tmp_path, 1)
    assert r.returncode != 0 and "BATCH_IDS" in r.stderr
    assert _looks(tmp_path) == []


def test_ids_out_of_registered_order_are_refused(tmp_path):
    _base_fixture(tmp_path)
    bo, bc = _batch(1)
    _write_batch(tmp_path, 1, dict(reversed(bo.items())), dict(reversed(bc.items())))
    assert _run(tmp_path, 1).returncode != 0
    assert _looks(tmp_path) == []


@pytest.mark.parametrize("field,bad", [("batch_sha256", "0" * 64), ("model_sha256", "0" * 64)])
def test_wrong_batch_or_model_hash_in_records_is_refused(tmp_path, field, bad):
    _base_fixture(tmp_path)
    bo, bc = _batch(1)
    _write_batch(tmp_path, 1, bo, bc)
    path = tmp_path / OUT / "optionc/batch1/tied-q6_k_records.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rows[7][field] = bad
    _write(path, rows)
    r = _run(tmp_path, 1)
    assert r.returncode != 0 and field in r.stderr
    assert _looks(tmp_path) == []


def test_swapped_model_records_are_refused(tmp_path):
    _base_fixture(tmp_path)
    _write_batch(tmp_path, 1, *_batch(1), orig_model="tied-q6_k", cand_model="bf16")
    assert _run(tmp_path, 1).returncode != 0
    assert _looks(tmp_path) == []


def test_k2_without_a_k1_inconclusive_look_is_refused(tmp_path):
    _base_fixture(tmp_path)
    for k in (1, 2):
        _write_batch(tmp_path, k, *_batch(k))
    r = _run(tmp_path, 2)
    assert r.returncode != 0 and "look" in r.stderr
    assert _looks(tmp_path) == []


def test_k2_after_a_k1_pass_is_refused(tmp_path):
    _base_fixture(tmp_path)
    _write_batch(tmp_path, 1, *_batch(1, _all_pass))
    assert _run(tmp_path, 1).returncode == 0
    look1 = json.loads((tmp_path / OUT / "tied-q6_k/own/optionc_look300.json").read_text())
    assert look1["conversation"]["verdict"] == "PASS"
    _write_batch(tmp_path, 2, *_batch(2))
    r = _run(tmp_path, 2)
    assert r.returncode != 0 and "INCONCLUSIVE" in r.stderr
    assert _looks(tmp_path) == ["optionc_look300.json"]


@pytest.mark.parametrize("edit", ["verdict", "code", "cells"])
def test_k2_after_an_edited_k1_look_is_refused(tmp_path, edit):
    _base_fixture(tmp_path)
    _write_batch(tmp_path, 1, *_batch(1, _all_pass))
    assert _run(tmp_path, 1).returncode == 0
    p = tmp_path / OUT / "tied-q6_k/own/optionc_look300.json"
    look1 = json.loads(p.read_text())
    if edit == "verdict":
        look1["conversation"]["verdict"] = "INCONCLUSIVE"  # hand-edited PASS -> INCONCLUSIVE
    elif edit == "code":
        _write_batch(tmp_path, 1, *_batch(1))  # records now give INCONCLUSIVE, but the look was not rewritten ...
        look1["conversation"] = qr_own.endpoint(*qr_own.join(_base(), [_batch(1)]), "conversation", 30)
        look1["code_sha256"] = "0" * 64  # ... and claims another writer
    else:
        look1["conversation"]["verdict"] = "INCONCLUSIVE"
        look1["conversation"]["cand_k"] -= 1
    p.write_text(json.dumps(look1))
    _write_batch(tmp_path, 2, *_batch(2))
    assert _run(tmp_path, 2).returncode != 0
    assert _looks(tmp_path) == ["optionc_look300.json"]


def test_a_fourth_batch_is_refused(tmp_path):
    _base_fixture(tmp_path)
    assert _run(tmp_path, 4).returncode != 0
    assert _looks(tmp_path) == []


# --- amendment 2 (codex FAIL on 1f0126a): strict record types, and every earlier look recomputed by the CLI ---

MISSING = object()


def _cand_fail(j: int) -> tuple[bool, bool]:
    return True, False


def _cand_recovers(j: int) -> tuple[bool, bool]:
    return False, True


def _set_pass(path: Path, value, rows_sel=lambda i, r: True) -> None:
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    for i, r in enumerate(rows):
        if rows_sel(i, r):
            if value is MISSING:
                del r["score"]["pass"]
            else:
                r["score"]["pass"] = value
    _write(path, rows)


def _forge_look(root: Path, k: int, batches: list[tuple[dict, dict]]) -> None:
    """A self-consistent look file for K as the CLI would write it, without the CLI having run (a forgery)."""
    own = root / OUT / "tied-q6_k/own"
    frozen = json.loads((own / "own_stats.json").read_text())
    cur = qr_own.endpoint(*qr_own.join(_base(), batches), "conversation", 30)
    out = {"look_n": cur["n"], "batches": k, "conversation": cur, "base_200": frozen["conversation"],
           **{c: frozen[c] for c in frozen if c != "conversation"}, "code_sha256": qr_own.look_code_sha256()}
    (own / f"optionc_look{cur['n']}.json").write_text(json.dumps(out, indent=2))


@pytest.mark.parametrize("value", ["false", "true", "", 0, 1, None, MISSING, [], {}])
def test_codex_counterexample_pass_must_be_a_json_boolean(tmp_path, value):
    # codex on 1f0126a: registered ids and hashes, candidate pass = "false" (truthy) -> a PASS at n = 300
    _base_fixture(tmp_path)
    _write_batch(tmp_path, 1, *_batch(1))
    _set_pass(tmp_path / OUT / "optionc/batch1/tied-q6_k_records.jsonl", value)
    r = _run(tmp_path, 1)
    assert r.returncode != 0 and "refused" in r.stderr
    assert _looks(tmp_path) == []


@pytest.mark.parametrize("where", ["base_ref", "base_cand", "batch_ref"])
@pytest.mark.parametrize("value", ["false", 1, None])
def test_non_boolean_pass_anywhere_the_endpoint_reads_is_refused(tmp_path, where, value):
    _base_fixture(tmp_path)
    _write_batch(tmp_path, 1, *_batch(1))
    path = {"base_ref": tmp_path / "results/e01_tiers/qwen3-0.6b/e19_bf16_none_records.jsonl",
            "base_cand": tmp_path / OUT / "tied-q6_k/own/own_records.jsonl",
            "batch_ref": tmp_path / OUT / "optionc/batch1/bf16_records.jsonl"}[where]
    _set_pass(path, value, lambda i, r: i == 3)
    r = _run(tmp_path, 1)
    assert r.returncode != 0 and "refused" in r.stderr
    assert _looks(tmp_path) == []


@pytest.mark.parametrize("bad", ["score_null", "score_list", "id_int", "row_list"])
def test_malformed_records_are_refused_cleanly(tmp_path, bad):
    _base_fixture(tmp_path)
    _write_batch(tmp_path, 1, *_batch(1))
    path = tmp_path / OUT / "tied-q6_k/own/own_records.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    if bad == "score_null":
        rows[5]["score"] = None
    elif bad == "score_list":
        rows[5]["score"] = [True]
    elif bad == "id_int":
        rows[5]["id"] = 5
    else:
        rows[5] = [rows[5]["id"], True]
    _write(path, rows)
    r = _run(tmp_path, 1)
    assert r.returncode != 0 and "refused" in r.stderr
    assert _looks(tmp_path) == []


def test_codex_counterexample_k3_skipping_a_k1_fail_is_refused(tmp_path):
    # codex on 1f0126a: K = 1 recomputes to FAIL and has no file; a forged, self-consistent K = 2 INCONCLUSIVE
    # file let K = 3 write the look at n = 500
    _base_fixture(tmp_path)
    b1, b2, b3 = _batch(1, _cand_fail), _batch(2, _cand_recovers), _batch(3)
    assert qr_own.endpoint(*qr_own.join(_base(), [b1]), "conversation", 30)["verdict"] == "FAIL"
    assert qr_own.endpoint(*qr_own.join(_base(), [b1, b2]), "conversation", 30)["verdict"] == "INCONCLUSIVE"
    for k, b in ((1, b1), (2, b2), (3, b3)):
        _write_batch(tmp_path, k, *b)
    _forge_look(tmp_path, 2, [b1, b2])
    r = _run(tmp_path, 3)
    assert r.returncode != 0 and "INCONCLUSIVE" in r.stderr
    assert _looks(tmp_path) == ["optionc_look400.json"]


def test_k3_with_the_k1_look_missing_is_refused(tmp_path):
    # K = 1 recomputes INCONCLUSIVE and K = 2 was written by the CLI, but the K = 1 file is gone
    _base_fixture(tmp_path)
    for k in (1, 2, 3):
        _write_batch(tmp_path, k, *_batch(k))
    assert _run(tmp_path, 1).returncode == 0 and _run(tmp_path, 2).returncode == 0
    (tmp_path / OUT / "tied-q6_k/own/optionc_look300.json").unlink()
    r = _run(tmp_path, 3)
    assert r.returncode != 0 and "300" in r.stderr
    assert _looks(tmp_path) == ["optionc_look400.json"]


@pytest.mark.parametrize("k", [2, 3])
def test_k1_recomputing_to_pass_with_a_forged_inconclusive_k1_file_is_refused(tmp_path, k):
    # K = 1 records give PASS; the K = 1 file (and K = 2 file) are forged, self-consistent INCONCLUSIVE looks
    _base_fixture(tmp_path)
    b1 = _batch(1, _all_pass)
    assert qr_own.endpoint(*qr_own.join(_base(), [b1]), "conversation", 30)["verdict"] == "PASS"
    for j, b in ((1, b1), (2, _batch(2)), (3, _batch(3))):
        _write_batch(tmp_path, j, *b)
    _forge_look(tmp_path, 1, [_batch(1)])
    _forge_look(tmp_path, 2, [_batch(1), _batch(2)])
    r = _run(tmp_path, k)
    assert r.returncode != 0 and "INCONCLUSIVE" in r.stderr
    assert _looks(tmp_path) == ["optionc_look300.json", "optionc_look400.json"]


def test_k3_with_an_edited_k1_file_is_refused(tmp_path):
    # the full sequence ran, then the K = 1 file was edited; K = 3 must re-check every earlier look, not only K = 2
    _base_fixture(tmp_path)
    for k in (1, 2, 3):
        _write_batch(tmp_path, k, *_batch(k))
    assert _run(tmp_path, 1).returncode == 0 and _run(tmp_path, 2).returncode == 0
    p = tmp_path / OUT / "tied-q6_k/own/optionc_look300.json"
    look1 = json.loads(p.read_text())
    look1["base_200"] = {"verdict": "PASS"}
    p.write_text(json.dumps(look1))
    assert _run(tmp_path, 3).returncode != 0
    assert _looks(tmp_path) == ["optionc_look300.json", "optionc_look400.json"]
