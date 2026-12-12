"""scripts/summarize_server_logs.py on a small synthetic llama-server log (no private data)."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "summarize_server_logs.py"

HEADER = """0.00.041.779 I srv  llama_server: initializing ...
0.00.043.571 I srv    load_model: loading model 'artifacts/m.gguf'
0.02.686.470 I cmn          init: llama threadpool init, n_threads = 4
0.02.731.108 I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 4096, kv_unified = 'false'
"""


def _request(task: int, prompt_ms: float, gen_ms: float, gen_tok: int, truncated: int = 0) -> str:
    p = f"0.10.000.000 I slot print_timing: id  0 | task {task} |"
    return (f"{p} n_gen =    10, tg =  70.00 t/s, tg_3s =  70.00 t/s\n"
            f"{p} prompt eval time =      {prompt_ms:.2f} ms /    20 tokens (    1.00 ms per token,  1000.00 tokens per second)\n"
            f"{p}        eval time =    {gen_ms:.2f} ms /   {gen_tok} tokens (   13.00 ms per token,    75.00 tokens per second)\n"
            f"{p}       total time =    {prompt_ms + gen_ms:.2f} ms /   {20 + gen_tok} tokens\n"
            f"0.10.000.000 I slot      release: id  0 | task {task} | stop processing: n_tokens = 9, truncated = {truncated}\n")


def _write_log(tmp_path: Path, body: str) -> Path:
    log = tmp_path / "server_own.log"
    log.write_text(HEADER + body + "1.02.500.000 I srv    operator(): operator(): cleaning up before exit...\n")
    return log


def test_summary_is_aggregate_only_and_names_its_source(tmp_path):
    gens = [100.0, 200.0, 300.0, 400.0, 500.0]
    log = _write_log(tmp_path, "".join(_request(t, 20.0, g, int(g / 10), int(t == 3)) for t, g in enumerate(gens)))
    subprocess.run([sys.executable, str(SCRIPT), str(log)], check=True, capture_output=True)
    out = tmp_path / "server_own.summary.json"
    text = out.read_text()
    s = json.loads(text)
    assert s["source"] == {"file": "server_own.log", "sha256": hashlib.sha256(log.read_bytes()).hexdigest()}
    assert s["requests"] == 5 and s["truncated_requests"] == 1
    assert s["server"] == {"model_file": "artifacts/m.gguf", "n_threads": 4, "n_slots": 1, "n_ctx_slot": 4096}
    assert s["wall_time_s"] == 62.5
    assert s["timings"]["generation"]["ms"] == {"mean": 300.0, "median": 300.0, "p95": 480.0, "min": 100.0, "max": 500.0}
    assert s["timings"]["total"]["ms"]["min"] == 120.0
    assert s["timings"]["prompt_processing"]["tokens"]["max"] == 20
    assert "task" not in text and "print_timing" not in text


def test_request_missing_a_timing_line_is_an_error(tmp_path):
    body = _request(0, 20.0, 100.0, 10).replace("total time", "other time")
    log = _write_log(tmp_path, body)
    sys.path.insert(0, str(SCRIPT.parent))
    try:
        import summarize_server_logs
    finally:
        sys.path.remove(str(SCRIPT.parent))
    with pytest.raises(ValueError, match="lack a prompt eval"):
        summarize_server_logs.summarize(log)
