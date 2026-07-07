.PHONY: predict manifest test lint type ci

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
