"""Q4 arm I: importance-matrix Q4_K_M in the tied layout, scored and judged exactly as registered in
``docs/experiment-log.md`` (Q4 arm I line, and "Arm I pre-registration addendum"). One heavy job per invocation;
every stage writes one JSON under ``results/armI/``.

Usage:
  python scripts/armI_run.py tool       # build llama-imatrix from the pinned checkout; other binaries must not change
  python scripts/armI_run.py imatrix    # llama-imatrix on the tied BF16 over the LS-1 v3 fit part (defaults, -c 512)
  python scripts/armI_run.py quantize   # llama-quantize --imatrix ... Q4_K_M
  python scripts/armI_run.py ppl        # llama-perplexity, E01's 40 chunks
  python scripts/armI_run.py own        # 78-item own eval, torch row harness (origami.ffn.row --stage serve)
  python scripts/armI_run.py stats      # own count, tool calls on the 24 call-expected items, verdict
  python scripts/armI_run.py evalv2     # only after an INCONCLUSIVE verdict: eval v2, descriptive, decides nothing
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import tomllib
from pathlib import Path

from origami import armi, envinfo
from origami.cli import _check_disk, _run
from origami.ffn import llamacpp
from origami.paths import ARTIFACTS_DIR, EXPERIMENTS_DIR, PROJECT_ROOT, rel

OUT = PROJECT_ROOT / "results" / "armI"
WORK = PROJECT_ROOT / ".cache" / "armI"
GGUF_DIR = ARTIFACTS_DIR / "armI"

# Registered inputs.
TIED_BF16 = ARTIFACTS_DIR / "q2" / "qwen3-0.6b-tied-bf16.gguf"  # owner pick A: tied layout
TIED_BF16_SHA256 = "42b83edd4adace85ed0f6a5f20d4e6f6cbce3a952daa1d3df36ed19af5b7a962"
TIED_BF16_BYTES = 1_198_182_272
FIT = PROJECT_ROOT / ".cache" / "ls1" / "mix_v3" / "ls1_fit.txt"  # LS-1 v3 fit part (log 1115, 1154)
FIT_SHA256 = "d1aeb392246f2d5d478f0a64a44f7570339cfd3086f99f903c9ba3091863316f"
PPL_TEXT = PROJECT_ROOT / ".cache" / "e01_wikitext2_test.txt"
PPL_TEXT_SHA256 = "696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83"
IMATRIX = WORK / "ls1_fit.imatrix.gguf"
ARM_I = GGUF_DIR / "qwen3-0.6b-tied-imatrix-q4_k_m.gguf"
IMATRIX_CTX, NGL, THREADS = 512, 99, 4  # owner pick B: tool defaults with -c 512; -ngl 99; threads as E01 (4)
PPL_CTX, PPL_CHUNKS = 2048, 40
TOOL_TARGET = "llama-imatrix"
LLAMA_SERVER_SHA256 = "21666bf25837de71d86d8603940d702fa7b141211af974747d8a55a3b2b9deb9"  # read 2026-12-12; checked before the build
# Owner pick B1, output tensors: PENDING OWNER. (a) False = the b13151 default, no --process-output (output-side
# tensors, which in the tied file means token_embd.weight, get no imatrix statistics); (b) True = --process-output.
# None refuses to run the imatrix stage.
PROCESS_OUTPUT: bool | None = None


def write(name: str, data: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def timed(cmd: list[str], **kw) -> dict:
    start = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, **kw)
    root = str(PROJECT_ROOT) + "/"
    return {"cmd": " ".join(str(c) for c in cmd).replace(root, ""), "exit": proc.returncode,
            "wall_s": time.perf_counter() - start, "stdout_tail": proc.stdout[-4000:].replace(root, ""),
            "stderr_tail": proc.stderr[-4000:].replace(root, ""), "_out": proc.stdout + proc.stderr}


def public(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if not k.startswith("_")}


def check(path: Path, sha: str) -> dict:
    got = envinfo.sha256_file(path)
    if got != sha:
        raise SystemExit(f"{rel(path)}: sha256 {got} != registered {sha}")
    return {"path": rel(path), "bytes": path.stat().st_size, "sha256": got}


def bin_hashes() -> dict[str, str]:
    return {p.name: envinfo.sha256_file(p) for p in sorted(llamacpp.BIN.iterdir()) if p.is_file() and not p.is_symlink()}


def tool() -> None:
    _check_disk()
    head = subprocess.run(["git", "-C", str(llamacpp.LLAMA), "rev-parse", "HEAD"], capture_output=True, text=True)
    if head.stdout.strip() != llamacpp.SHA:
        raise SystemExit(f"llama.cpp checkout at {head.stdout.strip()}, expected {llamacpp.SHA}")
    before = bin_hashes()
    if before.get("llama-server") != LLAMA_SERVER_SHA256:
        raise SystemExit("llama-server hash differs from the recorded one before the build")
    build = timed(["cmake", "--build", str(llamacpp.LLAMA / "build"), "-j", "8", "--target", TOOL_TARGET])
    after = bin_hashes()
    changed = sorted(n for n in before if after.get(n) != before[n])
    added = sorted(set(after) - set(before))
    ok = build["exit"] == 0 and not changed and TOOL_TARGET in after
    rec = {"status": "ok" if ok else "failed", "llama_cpp": {"tag": llamacpp.TAG, "commit": llamacpp.SHA},
           "build": public(build), "changed_existing": changed, "added": added, "before": before, "after": after}
    write("tool.json", rec)
    if not ok:
        raise SystemExit(f"tool build failed or changed existing binaries: exit {build['exit']}, changed {changed}")


def require_tool() -> None:
    """Every later llama.cpp stage runs only on the binaries the tool guard passed: ``tool.json`` must exist with
    status ok, and every file it hashed after the build must hash the same now (no file missing or added)."""
    path = OUT / "tool.json"
    if not path.exists():
        raise SystemExit("no tool guard record (results/armI/tool.json): run the tool stage first")
    rec = read("tool.json")
    if rec.get("status") != "ok" or not rec.get("after") or TOOL_TARGET not in rec["after"]:
        raise SystemExit(f"tool guard did not pass (status {rec.get('status')!r})")
    if rec["after"].get("llama-server") != LLAMA_SERVER_SHA256:
        raise SystemExit("tool guard record does not hold the registered llama-server hash")
    now = bin_hashes()
    if now != rec["after"]:
        diff = sorted(n for n in set(now) | set(rec["after"]) if now.get(n) != rec["after"].get(n))
        raise SystemExit(f"binaries differ from the guarded build: {diff}")


def imatrix() -> None:
    _check_disk()
    if PROCESS_OUTPUT is None:
        raise SystemExit("owner pick B1 (--process-output or not) is PENDING OWNER: imatrix does not run")
    require_tool()
    base, fit = check(TIED_BF16, TIED_BF16_SHA256), check(FIT, FIT_SHA256)
    if base["bytes"] != TIED_BF16_BYTES:
        raise SystemExit("tied BF16 size differs from the registered one")
    WORK.mkdir(parents=True, exist_ok=True)
    run = timed([str(llamacpp.BIN / TOOL_TARGET), "-m", str(TIED_BF16), "-f", str(FIT), "-o", str(IMATRIX),
                 "-c", str(IMATRIX_CTX), "-ngl", str(NGL), "-t", str(THREADS)]
                + (["--process-output"] if PROCESS_OUTPUT else []))
    rec = {"base": base, "text": fit, "process_output": PROCESS_OUTPUT, "command": public(run)}
    if run["exit"] == 0:
        rec["imatrix"] = {"path": rel(IMATRIX), "bytes": IMATRIX.stat().st_size, "sha256": envinfo.sha256_file(IMATRIX)}
    write("imatrix.json", rec)
    if run["exit"] != 0:
        raise SystemExit("llama-imatrix failed")


def quantize() -> None:
    _check_disk()
    require_tool()
    im = read("imatrix.json")["imatrix"]
    check(IMATRIX, im["sha256"])
    base = check(TIED_BF16, TIED_BF16_SHA256)
    GGUF_DIR.mkdir(parents=True, exist_ok=True)
    run = timed([str(llamacpp.BIN / "llama-quantize"), "--imatrix", str(IMATRIX), str(TIED_BF16), str(ARM_I),
                 llamacpp.QUANT_TYPE])
    rec = {"base": base, "imatrix": im, "command": public(run)}
    if run["exit"] == 0:
        rec["arm_i"] = {"path": rel(ARM_I), "bytes": ARM_I.stat().st_size, "sha256": envinfo.sha256_file(ARM_I)}
    write("quantize.json", rec)
    if run["exit"] != 0:
        raise SystemExit("llama-quantize failed")


def arm_file() -> dict:
    q = read("quantize.json")["arm_i"]
    return check(ARM_I, q["sha256"])


def ppl() -> None:
    _check_disk()
    require_tool()
    model, text = arm_file(), check(PPL_TEXT, PPL_TEXT_SHA256)
    run = timed([str(llamacpp.BIN / "llama-perplexity"), "-m", str(ARM_I), "-f", str(PPL_TEXT), "-c", str(PPL_CTX),
                 "--chunks", str(PPL_CHUNKS), "-ngl", str(NGL)])
    rec = {"model": model, "text": text, "command": public(run)}
    if run["exit"] == 0:
        value, err = armi.parse_ppl(run["_out"])
        rec.update({"ppl": value, "ppl_stderr": err})
    write("ppl.json", rec)
    if run["exit"] != 0:
        raise SystemExit("llama-perplexity failed")


def full_profile() -> dict:
    return tomllib.loads((EXPERIMENTS_DIR / "ffn_sweep.toml").read_text(encoding="utf-8"))["full"]


def own() -> None:
    _check_disk()
    model, full = arm_file(), full_profile()
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "own.serve.tmp"
    seconds = _run(["-m", "origami.ffn.row", "--stage", "serve", "--variant", f"gguf:{rel(ARM_I)}",
                    "--layers", ",".join(map(str, full["layers"])), "--gram-dir", str(ARTIFACTS_DIR / "ffn" / "gram"),
                    "--ridge", repr(full["ridge"]), "--profile-json", json.dumps(full["serve"]),
                    "--out", str(tmp), "--extra", str(OUT / "own.eval_outputs.jsonl")])
    tmp.rename(OUT / "own.serve.json")
    write("own.json", {"model": model, "profile": full["serve"], "wall_s": seconds,
                       "serve_json": rel(OUT / "own.serve.json"), "records": rel(OUT / "own.eval_outputs.jsonl")})


def stats() -> None:
    model, p = arm_file(), read("ppl.json")
    records = [json.loads(line) for line in (OUT / "own.eval_outputs.jsonl").read_text(encoding="utf-8").splitlines()]
    own_n = armi.own_count(records)
    v = armi.verdict(own_n, p["ppl"])
    rec = {"model": model, "own": own_n, "own_n": armi.N_ITEMS, "ppl": p["ppl"], "ppl_stderr": p["ppl_stderr"],
           "rule": {"pass": f"own >= {armi.OWN_PASS} and ppl <= {armi.PPL_PASS}", "fail": f"own <= {armi.OWN_FAIL}"},
           "tool_calls": armi.tool_calls(records, armi.expected_calls()), "verdict": v,
           "next": "evalv2 (descriptive)" if v == "INCONCLUSIVE" else None}
    write("armI.json", rec)
    print(json.dumps({k: rec[k] for k in ("own", "ppl", "tool_calls", "verdict")}))


def evalv2() -> None:
    from origami.evals import prompts
    from origami.tiers import plan
    from origami.tiers import run as tiers_run

    _check_disk()
    require_tool()
    if read("armI.json")["verdict"] != "INCONCLUSIVE":
        raise SystemExit("eval v2 runs only after an INCONCLUSIVE verdict")
    model, s = arm_file(), plan.load_config()["settings"]
    start = time.perf_counter()
    summary = tiers_run.own_eval(ARM_I, s, prompts.CATEGORIES, {}, OUT / "armI_v2_own_records.jsonl",
                                 WORK / "server_v2.log")
    write("evalv2.json", {"model": model, "summary": summary, "settings": s, "descriptive_only": True,
                          "wall_s": time.perf_counter() - start,
                          "llama_cpp": {"tag": llamacpp.TAG, "commit": llamacpp.SHA}})


STAGES = {"tool": tool, "imatrix": imatrix, "quantize": quantize, "ppl": ppl, "own": own, "stats": stats,
          "evalv2": evalv2}


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in STAGES:
        raise SystemExit(__doc__)
    STAGES[sys.argv[1]]()


if __name__ == "__main__":
    main()
