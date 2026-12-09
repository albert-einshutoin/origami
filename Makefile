.PHONY: baseline quick test capture clean-artifacts clean-cache

baseline:        ## full Phase 0 baseline -> results/baseline.{md,json} + CSVs
	uv run origami-baseline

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
