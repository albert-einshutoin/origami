"""QR option C: the frozen private conversation batches and scripts/qr_optionc_run.py (no model, no network).

The batch files are private (evals/eval_v2/optionc, gitignored); the item checks skip when they are absent.
"""
import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from origami import qr_own
from origami.evals import runner
from origami.tiers import serve

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
run = importlib.import_module("qr_optionc_run")

needs_batches = pytest.mark.skipif(
    not all(run.batch_path(k).is_file() for k in qr_own.BATCH_SHA256),
    reason="option C batches are private and not in the public repo",
)


def test_registered_batches_are_three_disjoint_ranges_of_100():
    assert sorted(qr_own.BATCH_SHA256) == [1, 2, 3]
    ids = [i for k in (1, 2, 3) for i in qr_own.BATCH_IDS[k]]
    assert len(ids) == len(set(ids)) == 3 * qr_own.BATCH_N
    assert ids[0] == "convc-001" and ids[-1] == "convc-300"
    assert qr_own.BASE_N + len(qr_own.BATCH_SHA256) * qr_own.BATCH_N == qr_own.LOOKS[-1]


def test_only_bf16_and_tied_q6_k_may_be_scored():
    assert run.ALLOWED_MODELS == ("bf16", "tied-q6_k")
    r = subprocess.run([sys.executable, "scripts/qr_optionc_run.py", "tied-q8_0", "1"], cwd=REPO,
                       capture_output=True, text=True)
    assert r.returncode != 0 and "usage" in r.stderr


def test_unregistered_batch_is_refused():
    with pytest.raises(SystemExit, match="only batches"):
        run.load_batch(4)


def test_records_and_logs_are_gitignored():
    paths = [f"results/qr/qwen3-0.6b/optionc/batch{k}/{m}{suffix}" for k in (1, 2, 3)
             for m in run.ALLOWED_MODELS for suffix in ("_records.jsonl", ".log")]
    paths = [p.replace("/bf16.log", "/server_bf16.log").replace("/tied-q6_k.log", "/server_tied-q6_k.log")
             for p in paths]
    r = subprocess.run(["git", "check-ignore", *paths], cwd=REPO, capture_output=True, text=True)
    assert sorted(r.stdout.split()) == sorted(paths)


def test_batch_files_are_gitignored():
    paths = [str(run.batch_path(k).relative_to(REPO)) for k in (1, 2, 3)]
    r = subprocess.run(["git", "check-ignore", *paths], cwd=REPO, capture_output=True, text=True)
    assert sorted(r.stdout.split()) == sorted(paths)


@needs_batches
@pytest.mark.parametrize("k", [1, 2, 3])
def test_frozen_batch_matches_registration(k):
    items, sha = run.load_batch(k)
    assert sha == qr_own.BATCH_SHA256[k]
    assert len(items) == qr_own.BATCH_N
    for it in items:
        assert it["user"].strip()
        assert all(group and all(kw.strip() for kw in group) for group in it["must_include_any"])


@needs_batches
def test_request_matches_the_original_conversation_path():
    """Same body as serve.run_category builds for an eval_v2 conversation item (plain arm, greedy, 512 tokens)."""
    items, _ = run.load_batch(1)
    body = serve.request_body(run.CATEGORY, items[0], run.EVAL_SET, run.ARM)
    assert body["messages"] == [{"role": "user", "content": items[0]["user"]}]
    assert body["max_tokens"] == runner.MAX_NEW_TOKENS["conversation"] == 512
    assert {k: body[k] for k in serve.GREEDY} == serve.GREEDY
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "tools" not in body


def test_score_batch_mirrors_run_category():
    class Fake:
        def chat(self, body):
            return {"choices": [{"message": {"content": "これはテスト用の出力です。"}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 5, "prompt_tokens": 3}, "timings": {}}

    items = [{"id": "convc-x", "user": "q", "must_include_any": [["テスト"]]}]
    summary, records = run.score_batch(Fake(), items)
    assert records[0]["id"] == "convc-x" and records[0]["category"] == "conversation"
    assert records[0]["score"] == runner.score("conversation", items[0], "これはテスト用の出力です。", True)
    assert summary["n"] == 1 and summary["errors"] == 0
    assert json.dumps(records, ensure_ascii=False)
