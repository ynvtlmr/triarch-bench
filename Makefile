.PHONY: predict manifest test lint type ci analyze plots repro

predict:
	uv run python -m predictor --write-exclusions

manifest:
	uv run python -m predictor.manifest

test:
	uv run pytest

lint:
	uv run ruff check . && uv run ruff format --check .

type:
	uv run ty check

ci: lint type test predict manifest

# M6/M7 analysis: data/raw/*.csv -> data/derived/ (analyze), plus figures in plots/ (plots)
analyze:
	uv run python -m analysis --no-plots

plots:
	uv run python -m analysis

# M8 repro gate: regenerate every derived artifact from the committed CSVs; any byte change or
# new untracked output fails.
repro: predict manifest plots
	@out=$$(git status --porcelain -- data/manifest.csv data/derived plots); \
	if [ -n "$$out" ]; then echo "repro FAIL: outputs differ from the commit:"; echo "$$out"; exit 1; fi; \
	echo "repro OK: data/derived and plots are byte-identical to the commit"
