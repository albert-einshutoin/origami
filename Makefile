.PHONY: results baseline h2 rescore quick test capture clean-artifacts clean-cache

results:         ## everything: controlled H2b run, then the full baseline that links it (~45 min)
	$(MAKE) h2
	$(MAKE) baseline

baseline:        ## full Phase 0 baseline -> results/baseline.{md,json} + CSVs
	uv run origami-baseline

h2:              ## controlled CPU fp32 vs bf16 (H2b, ~25 min, waits for a quiet machine) -> results/h2_cpu_dtype/
	OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 uv run origami-h2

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
