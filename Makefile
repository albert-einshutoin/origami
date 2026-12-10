# Keep every cache on the project volume (not the internal disk).
export UV_CACHE_DIR := $(CURDIR)/.cache/uv
export PIP_CACHE_DIR := $(CURDIR)/.cache/pip
export HF_HOME := $(CURDIR)/.cache/hf
export HF_DATASETS_CACHE := $(CURDIR)/.cache/hf/datasets

.PHONY: results baseline h2 public-bench public-bench-quick rescore quick test capture clean-artifacts clean-cache

results:         ## everything: H2b run, public benchmarks, then the full baseline that links both (~2.5 h)
	$(MAKE) h2
	$(MAKE) public-bench
	$(MAKE) baseline

baseline:        ## full Phase 0 baseline -> results/baseline.{md,json} + CSVs
	uv run origami-baseline

h2:              ## controlled CPU fp32 vs bf16 (H2b, ~25 min, waits for a quiet machine) -> results/h2_cpu_dtype/
	OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 uv run origami-h2

public-bench:    ## WikiText-2 PPL + zero-shot ARC/HellaSwag/PIQA/WinoGrande + JMMLU, cpu fp32 (~1 h 45 min) -> results/public_bench/
	uv run origami-public-bench

public-bench-quick: ## same, first 100 items per task and 8 WikiText windows -> results/quick/public_bench/
	uv run origami-public-bench --quick

rescore:         ## re-score saved eval outputs with the current scorer (no model run) -> results/rescore.{md,json}
	uv run origami-rescore --write

quick:           ## smoke test (~2 min) -> results/quick/
	uv run origami-baseline --quick

test:
	uv run pytest -q

capture:         ## activation capture only; override e.g. LAYERS=0:4
	uv run python -m origami.capture --layers $(or $(LAYERS),12:16) --out artifacts/activations/manual

clean-artifacts: ## delete captured activations
	rm -rf artifacts

clean-cache:     ## delete the project-local Hugging Face cache (model weights)
	rm -rf .cache
