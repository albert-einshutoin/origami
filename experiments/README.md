# Experiments

One TOML file per experiment. Each experiment states its baseline and changes
one variable relative to it (concept §10).

* `baseline.toml`: Phase 0 baseline (`uv run origami-baseline`, `--quick` for the smoke profile).

New experiments (Phase 1 onward) should add a file here, reuse the same eval set
and perf settings, and add an entry to `docs/experiment-log.md`, including failures.
