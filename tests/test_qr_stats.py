"""scripts/qr_stats.py end to end on small synthetic fixtures: the own-eval skip is allowed only after a stage A FAIL."""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "qr_stats.py"
OUT = "results/qr/qwen3-0.6b"
CAND = "probe"
N = 200
TASKS = ["arc_easy", "arc_challenge", "hellaswag", "piqa", "winogrande"]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _stage_a(root: Path, cand_wrong: int) -> None:
    """BF16 gets every item right; the candidate gets the first ``cand_wrong`` items of each task wrong."""
    for t in TASKS:
        _write_jsonl(root / OUT / "bf16/stageA/samples" / f"{t}.jsonl", [{"doc_id": i, "acc": 1.0} for i in range(N)])
        _write_jsonl(root / OUT / CAND / "stageA/samples" / f"{t}.jsonl",
                     [{"doc_id": i, "acc": 0.0 if i < cand_wrong else 1.0} for i in range(N)])
    _write_jsonl(root / "results/jb/qwen3-0.6b/jb_records.jsonl", [{"doc_id": i, "correct": True} for i in range(N)])
    _write_jsonl(root / OUT / CAND / "stageA/jmmlu_screen_records.jsonl",
                 [{"doc_id": i, "correct": i >= cand_wrong} for i in range(N)])


def _own(cat: str, key: str, ok: bool) -> list[dict]:
    return [{"id": f"{cat}-{i}", "category": cat, "score": {key: ok}} for i in range(N)]


def _own_records(root: Path) -> None:
    """BF16 passes everything; the candidate matches it except that it fails every tool_calling item."""
    _write_jsonl(root / "results/e01_tiers/qwen3-0.6b/e19_bf16_none_records.jsonl", _own("conversation", "pass", True))
    _write_jsonl(root / OUT / "bf16_own_records.jsonl", _own("extraction", "exact", True) + _own("tool_calling", "exact", True))
    _write_jsonl(root / OUT / CAND / "own/own_records.jsonl",
                 _own("conversation", "pass", True) + _own("extraction", "exact", True) + _own("tool_calling", "exact", False))


def _run(root: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    return subprocess.run([sys.executable, str(SCRIPT), CAND], cwd=root, env=env, capture_output=True, text=True)


def _stage_a_fail(root: Path) -> dict:
    return json.loads((root / OUT / CAND / "stageA/stageA_stats.json").read_text())["stage_A_fail"]


def test_stage_a_fail_without_own_records_exits_zero_and_notes_the_skip(tmp_path):
    _stage_a(tmp_path, cand_wrong=100)
    r = _run(tmp_path)
    assert r.returncode == 0, r.stderr
    assert _stage_a_fail(tmp_path) == {"ddof1": True, "ddof0": True}
    assert f"{CAND}: own eval skipped because stage A FAILed (ddof1 and ddof0)" in r.stdout
    assert not (tmp_path / OUT / CAND / "own").exists()


def test_stage_a_not_fail_without_own_records_exits_nonzero_and_writes_no_verdict(tmp_path):
    _stage_a(tmp_path, cand_wrong=0)
    r = _run(tmp_path)
    assert r.returncode != 0
    assert _stage_a_fail(tmp_path) == {"ddof1": False, "ddof0": False}
    assert "own-eval records missing" in r.stderr and "stage A did not FAIL" in r.stderr
    assert "skipped" not in r.stdout
    assert not (tmp_path / OUT / CAND / "own/own_stats.json").exists()


def test_own_records_present_writes_own_stats_as_before(tmp_path):
    _stage_a(tmp_path, cand_wrong=0)
    _own_records(tmp_path)
    r = _run(tmp_path)
    assert r.returncode == 0, r.stderr
    assert "skipped" not in r.stdout and "missing" not in r.stderr
    stats = json.loads((tmp_path / OUT / CAND / "own/own_stats.json").read_text())
    assert {c: s["verdict"] for c, s in stats.items()} == {
        "conversation": "PASS", "extraction": "PASS", "tool_calling": "FAIL"}
    assert stats["tool_calling"] == {**stats["tool_calling"], "orig_k": 200, "cand_k": 0, "orig_only": 200,
                                     "drop": "1", "floor_pct": 35, "floor_met": False}
