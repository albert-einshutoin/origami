"""scripts/qr_stageb_stats.py end to end on small synthetic fixtures (no private data)."""
import importlib.util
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
FULL_N = {"arc_easy": 2376, "arc_challenge": 1172, "hellaswag": 10042, "piqa": 1838, "winogrande": 1267, "jmmlu": 7536}
TASKS = list(FULL_N)
N_WINDOWS, WINDOW_TOKENS = 40, 2047


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _fixture(root: Path, wrong: dict | None = None, nll_shift=lambda w: 0.0, own: dict | None = None) -> None:
    """Registered full tasks and windows. BF16 gets every item right; the candidate gets the first ``wrong[task]`` wrong."""
    wrong = wrong or {}
    for t, n in FULL_N.items():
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
    # Half of PIQA wrong: half-width 2.29 pts, so the per-task rule does not apply and the drop is only a flag.
    _fixture(tmp_path, wrong={"piqa": 919})
    r, s = _run(tmp_path)
    assert r.returncode == 0, r.stderr
    piqa = s["tasks"]["piqa"]
    assert not piqa["per_task_rule_applies"] and piqa["per_task_verdict"] is None and piqa["flag"]
    assert s["mean"]["ddof1"]["verdict"] == "FAIL" and s["verdict"] == "FAIL"


def test_exactly_two_points_on_a_qualifying_task_is_not_a_fail():
    # No registered task size is a multiple of 50, so the exact 2.0-pt boundary is checked on task_stats directly:
    # 80 more wrong out of 4,000 is a drop of exactly 2.0 pts, not above the margin, so not a FAIL.
    spec = importlib.util.spec_from_file_location("qr_stageb_stats", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    t = mod.task_stats(mod.paired.table([True] * 4000, [i >= 80 for i in range(4000)]))
    assert t["drop"] == "1/50" and t["per_task_rule_applies"] and t["per_task_verdict"] == "INCONCLUSIVE"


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


def _truncate(path: Path, keep: int) -> None:
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:keep]))


def test_both_sides_truncated_to_the_same_subset_exits_nonzero_without_a_verdict(tmp_path):
    # Probe (a): BF16 against itself with JMMLU cut to the same 2 items on both sides used to give PASS.
    _fixture(tmp_path)
    for model in ("bf16", CAND):
        _truncate(tmp_path / OUT / model / "stageB/samples/jmmlu.jsonl", 2)
    _assert_no_verdict(tmp_path, "jmmlu.jsonl: not the registered full task (2 items, need doc_id 0..7535)")


def test_full_count_with_wrong_ids_exits_nonzero_without_a_verdict(tmp_path):
    _fixture(tmp_path)
    for model in ("bf16", CAND):
        _write_jsonl(tmp_path / OUT / model / "stageB/samples/piqa.jsonl",
                     [{"doc_id": i + 1, "acc": 1.0} for i in range(FULL_N["piqa"])])
    _assert_no_verdict(tmp_path, "piqa.jsonl: not the registered full task")


def test_forty_copies_of_one_window_exit_nonzero_without_a_verdict(tmp_path):
    # Probe (b): both sides' 40 windows replaced by 40 copies of the first window used to give PASS.
    _fixture(tmp_path)
    for model in ("bf16", CAND):
        p = tmp_path / OUT / model / "stageB/ppl.json"
        _write_json(p, {"windows": [json.loads(p.read_text())["windows"][0]] * N_WINDOWS})
    _assert_no_verdict(tmp_path, "PPL windows are not the registered set")


def test_windows_off_the_registered_grid_exit_nonzero_without_a_verdict(tmp_path):
    # 40 distinct windows on a different stride are still not the registered set.
    _fixture(tmp_path)
    for model in ("bf16", CAND):
        p = tmp_path / OUT / model / "stageB/ppl.json"
        _write_json(p, {"windows": [{**w, "begin": w["begin"] + 1, "end": w["end"] + 1}
                                    for w in json.loads(p.read_text())["windows"]]})
    _assert_no_verdict(tmp_path, "PPL windows are not the registered set")


def test_malformed_per_item_acc_exits_nonzero_without_a_verdict(tmp_path):
    # A null acc on both sides used to be scored as wrong on both and give PASS; so did 0.5, "1" or NaN.
    for bad in (None, 0.5, "1", float("nan")):
        _fixture(tmp_path)
        for model in ("bf16", CAND):
            p = tmp_path / OUT / model / "stageB/samples/jmmlu.jsonl"
            rows = [json.loads(line) for line in p.read_text().splitlines()]
            _write_jsonl(p, [{**rows[0], "acc": bad}] + rows[1:])
        _assert_no_verdict(tmp_path, "jmmlu.jsonl: acc must be 0 or 1 (or false/true) on every item; 1 malformed")


def test_boolean_acc_is_accepted(tmp_path):
    _fixture(tmp_path)
    for model in ("bf16", CAND):
        p = tmp_path / OUT / model / "stageB/samples/piqa.jsonl"
        _write_jsonl(p, [{**json.loads(line), "acc": True} for line in p.read_text().splitlines()])
    r, s = _run(tmp_path)
    assert r.returncode == 0, r.stderr
    assert s["verdict"] == "PASS"
