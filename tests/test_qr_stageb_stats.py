"""scripts/qr_stageb_stats.py end to end on small synthetic fixtures (no private data)."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "qr_stageb_stats.py"
OUT = "results/qr/qwen3-0.6b"
CAND = "probe"
TASKS = ["arc_easy", "arc_challenge", "hellaswag", "piqa", "winogrande", "jmmlu"]
N_WINDOWS, WINDOW_TOKENS = 40, 2047


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _fixture(root: Path, n: int = 400, wrong: dict | None = None, nll_shift=lambda w: 0.0,
             own: dict | None = None) -> None:
    """BF16 gets every item right; the candidate gets the first ``wrong[task]`` items of a task wrong."""
    wrong = wrong or {}
    for t in TASKS:
        _write_jsonl(root / OUT / "bf16/stageB/samples" / f"{t}.jsonl", [{"doc_id": i, "acc": 1.0} for i in range(n)])
        _write_jsonl(root / OUT / CAND / "stageB/samples" / f"{t}.jsonl",
                     [{"doc_id": i, "acc": 0.0 if i < wrong.get(t, 0) else 1.0} for i in range(n)])
    for model, shift in (("bf16", lambda w: 0.0), (CAND, nll_shift)):
        windows = [{"begin": w * 2048, "end": (w + 1) * 2048, "n": WINDOW_TOKENS,
                    "nll": WINDOW_TOKENS * (3.0 + shift(w))} for w in range(N_WINDOWS)]
        _write_json(root / OUT / model / "stageB/ppl.json", {"windows": windows})
    if own is not False:
        verdicts = own or {"conversation": "PASS", "extraction": "PASS", "tool_calling": "PASS"}
        _write_json(root / OUT / CAND / "own/own_stats.json", {c: {"verdict": v} for c, v in verdicts.items()})


def _run(root: Path) -> tuple[subprocess.CompletedProcess, dict | None]:
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    r = subprocess.run([sys.executable, str(SCRIPT), CAND], cwd=root, env=env, capture_output=True, text=True)
    p = root / OUT / CAND / "stageB/stageB_stats.json"
    return r, (json.loads(p.read_text()) if p.exists() else None)


def test_identical_candidate_passes_every_endpoint(tmp_path):
    _fixture(tmp_path)
    r, s = _run(tmp_path)
    assert r.returncode == 0, r.stderr
    assert all(t["per_task_rule_applies"] and t["per_task_verdict"] == "PASS" for t in s["tasks"].values())
    assert s["mean"]["ddof1"]["verdict"] == "PASS" and s["ppl"]["verdict"] == "PASS"
    assert s["verdict"] == "PASS"


def test_wide_task_drop_is_a_flag_not_a_per_task_fail(tmp_path):
    _fixture(tmp_path, n=20, wrong={"piqa": 10})
    r, s = _run(tmp_path)
    assert r.returncode == 0, r.stderr
    piqa = s["tasks"]["piqa"]
    assert not piqa["per_task_rule_applies"] and piqa["per_task_verdict"] is None and piqa["flag"]
    assert s["mean"]["ddof1"]["verdict"] == "FAIL" and s["verdict"] == "FAIL"


def test_exactly_two_points_on_a_qualifying_task_is_not_a_fail(tmp_path):
    # 80 more wrong out of 4,000 is a drop of exactly 2.0 pts: not above the margin, so not a FAIL.
    _fixture(tmp_path, n=4000, wrong={"arc_easy": 80})
    r, s = _run(tmp_path)
    t = s["tasks"]["arc_easy"]
    assert t["drop"] == "1/50" and t["per_task_rule_applies"] and t["per_task_verdict"] == "INCONCLUSIVE"
    assert s["verdict"] == "INCONCLUSIVE"


def test_ppl_interval_crossing_ln_1_05_is_inconclusive(tmp_path):
    margin = math.log(1.05)
    _fixture(tmp_path, nll_shift=lambda w: margin + (0.05 if w % 2 else -0.05))
    r, s = _run(tmp_path)
    assert s["ppl"]["lo"] < margin < s["ppl"]["hi"] and s["ppl"]["verdict"] == "INCONCLUSIVE"
    assert s["verdict"] == "INCONCLUSIVE"


def test_ppl_lower_bound_above_ln_1_05_fails(tmp_path):
    _fixture(tmp_path, nll_shift=lambda w: 0.1)
    r, s = _run(tmp_path)
    assert s["ppl"]["verdict"] == "FAIL" and s["verdict"] == "FAIL"


def test_any_own_category_fail_fails_and_inconclusive_blocks_pass(tmp_path):
    _fixture(tmp_path, own={"conversation": "PASS", "extraction": "INCONCLUSIVE", "tool_calling": "PASS"})
    assert _run(tmp_path)[1]["verdict"] == "INCONCLUSIVE"
    _fixture(tmp_path, own={"conversation": "FAIL", "extraction": "INCONCLUSIVE", "tool_calling": "PASS"})
    assert _run(tmp_path)[1]["verdict"] == "FAIL"


def test_missing_own_stats_exits_nonzero_without_a_verdict(tmp_path):
    _fixture(tmp_path, own=False)
    r, s = _run(tmp_path)
    assert r.returncode != 0 and "own_stats.json missing" in r.stderr and s is None


def _assert_no_verdict(root: Path, needle: str) -> None:
    r, s = _run(root)
    assert r.returncode != 0 and needle in r.stderr and s is None, (r.returncode, r.stderr)


def test_missing_extraction_category_exits_nonzero_without_a_verdict(tmp_path):
    # Dropping a FAIL category must not turn the verdict into INCONCLUSIVE.
    _fixture(tmp_path, own={"conversation": "PASS", "tool_calling": "PASS"})
    _assert_no_verdict(tmp_path, "'extraction'")


def test_empty_own_object_on_a_self_compare_exits_nonzero_without_a_verdict(tmp_path):
    # BF16 against itself with an empty own object used to give {"own": {}, "verdict": "PASS"}.
    _fixture(tmp_path)
    _write_json(tmp_path / OUT / CAND / "own/own_stats.json", {})
    _assert_no_verdict(tmp_path, "all of ['conversation', 'extraction', 'tool_calling'] are required")


def test_malformed_own_verdict_exits_nonzero_without_a_verdict(tmp_path):
    _fixture(tmp_path, own={"conversation": "PASS", "extraction": "pass", "tool_calling": "PASS"})
    _assert_no_verdict(tmp_path, "'extraction'")


def test_missing_ppl_part_exits_nonzero_without_a_verdict(tmp_path):
    _fixture(tmp_path)
    (tmp_path / OUT / CAND / "stageB/ppl.json").unlink()
    _assert_no_verdict(tmp_path, "ppl.json: missing or malformed")


def test_ppl_part_with_too_few_windows_exits_nonzero_without_a_verdict(tmp_path):
    _fixture(tmp_path)
    p = tmp_path / OUT / CAND / "stageB/ppl.json"
    _write_json(p, {"windows": json.loads(p.read_text())["windows"][:39]})
    _assert_no_verdict(tmp_path, "PPL part malformed")


def test_missing_per_task_part_exits_nonzero_without_a_verdict(tmp_path):
    _fixture(tmp_path)
    (tmp_path / OUT / CAND / "stageB/samples/jmmlu.jsonl").unlink()
    _assert_no_verdict(tmp_path, "jmmlu.jsonl: missing or malformed")
