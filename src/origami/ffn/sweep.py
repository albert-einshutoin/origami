"""`origami-ffn`: the Phase 1 FFN reduction sweep, one fresh process per row and stage.

Rows come from ``experiments/ffn_sweep.toml``: every group's methods at every keep ratio, plus
fixed rows (``orig``, ``ffn:none:none:0``, ``gguf:...``). Each row runs ``origami.ffn.row``
per stage (serve, score, and score_full for the full-bench groups) and writes ``rows/<name>.<stage>.json``. Existing row files are
skipped, so an interrupted sweep resumes; ``--fresh`` starts over. The report
(``origami.ffn.report``) is rebuilt at the end from whatever rows exist.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import time
import tomllib
from pathlib import Path

from origami import envinfo
from origami.cli import _check_disk, _ensure_model, _run
from origami.ffn import calib, report
from origami.ffn.variants import Variant
from origami.paths import ARTIFACTS_DIR, EXPERIMENTS_DIR, RESULTS_DIR, rel

CONFIG = EXPERIMENTS_DIR / "ffn_sweep.toml"
GRAM_DIR = ARTIFACTS_DIR / "ffn" / "gram"
PACKAGES = ["lm-eval", "datasets", "accelerate", "gguf", "scipy"]


def out_dir(quick: bool) -> Path:
    return RESULTS_DIR / "quick" / "ffn" if quick else RESULTS_DIR / "ffn"


def expand(profile: dict, groups: list[str] | None) -> list[tuple[str, str]]:
    """[(group, variant spec)] in config order; ``ffn:<sel>:<rec>`` entries get every keep ratio."""
    rows = []
    for group, entries in profile["groups"].items():
        if groups and group not in groups:
            continue
        for entry in entries:
            parts = entry.split(":")
            specs = [f"{entry}:{k:g}" for k in profile["keeps"]] if parts[0] == "ffn" and len(parts) == 3 else [entry]
            for spec in specs:
                rows.append((group, Variant.parse(spec).spec))
    unknown = set(groups or []) - set(profile["groups"])
    if unknown:
        raise SystemExit(f"unknown groups {sorted(unknown)}; config has {list(profile['groups'])}")
    return rows


def ensure_grams(profile: dict) -> dict:
    """Collect the Gram matrices unless a file with matching settings and hash exists."""
    c = profile["calib"]
    manifest_path = GRAM_DIR / "manifest.json"
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        same = (set(profile["layers"]) <= set(m["layers"]) and
                (m["compute_device"], m["compute_dtype"], m["seed"]) == (c["device"], c["dtype"], c["seed"]))
        if same:
            calib.load_grams(GRAM_DIR, profile["layers"])  # verifies the sha256
            return m
    print("[gram] collecting", flush=True)
    _run(["-m", "origami.ffn.calib", "--layers", ",".join(map(str, profile["layers"])),
          "--device", c["device"], "--dtype", c["dtype"], "--seed", str(c["seed"]), "--out", str(GRAM_DIR)])
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def run_stage(stage: str, spec: str, stage_profile: dict, profile: dict, dest: Path) -> float | None:
    name = Variant.parse(spec).name
    out = dest / "rows" / f"{name}.{stage}.json"
    if out.exists():
        return None
    _check_disk()
    extra = (dest / "eval_outputs" / f"{name}.jsonl") if stage == "serve" else (dest / stage.replace("score", "samples") / name)
    extra.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{stage}] {spec}", flush=True)
    seconds = _run(["-m", "origami.ffn.row", "--stage", stage, "--variant", spec,
                    "--layers", ",".join(map(str, profile["layers"])), "--gram-dir", str(GRAM_DIR),
                    "--ridge", repr(profile["ridge"]), "--profile-json", json.dumps(stage_profile),
                    "--out", str(tmp), "--extra", str(extra)])
    tmp.rename(out)  # only complete rows count as done
    return seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="smoke profile; writes results/quick/ffn/")
    parser.add_argument("--groups", help="comma list of groups to run (default: all)")
    parser.add_argument("--fresh", action="store_true", help="delete this profile's results first")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    name = "quick" if args.quick else "full"
    profile = tomllib.loads(CONFIG.read_text(encoding="utf-8"))[name]
    dest = out_dir(args.quick)
    if args.fresh and dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        _check_disk()
        _ensure_model()
        git_at_start = envinfo.git_state()
        groups = args.groups.split(",") if args.groups else None
        gram = ensure_grams(profile)
        rows = expand(profile, groups)
        if any(spec.startswith("gguf:") for _, spec in rows):
            from origami.ffn import llamacpp

            llamacpp.build_tools()
            llamacpp.make_ggufs()
        diag = dest / "diagnose.json"
        if not diag.exists():
            print("[diagnose] calibration output errors", flush=True)
            _run(["-m", "origami.ffn.diagnose", "--layers", ",".join(map(str, profile["layers"])),
                  "--keeps", ",".join(f"{k:g}" for k in profile["keeps"]), "--ridges", repr(profile["ridge"]),
                  "--gram-dir", str(GRAM_DIR), "--out", str(diag)])
        timings_path = dest / "timings.json"
        timings = json.loads(timings_path.read_text(encoding="utf-8")) if timings_path.exists() else {}
        for group, spec in rows:
            stages = [("serve", profile["serve"]), ("score", profile["score"])]
            if group in profile["full_score_groups"]:
                stages.append(("score_full", profile["full_score"]))
            for stage, stage_profile in stages:
                seconds = run_stage(stage, spec, stage_profile, profile, dest)
                if seconds is not None:
                    timings[f"{stage} {spec}"] = seconds
                    timings_path.write_text(json.dumps(timings, indent=1), encoding="utf-8")
        env = envinfo.collect()
        env["git_at_start"] = git_at_start
        env["git"] = envinfo.git_state(exclude="results")
        env["packages"].update({p: importlib.metadata.version(p) for p in PACKAGES})
        (dest / "sweep.json").write_text(json.dumps({
            "profile": name, "config_file": rel(CONFIG), "config_sha256": envinfo.sha256_file(CONFIG),
            "settings": profile, "gram_manifest": gram, "env": env, "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }, indent=2), encoding="utf-8")
    report.write(dest, profile)


if __name__ == "__main__":
    main()
