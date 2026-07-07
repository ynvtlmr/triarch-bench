.PHONY: predict test lint ci

predict:
	uv run python -m predictor --write-exclusions

test:
	uv run pytest

lint:
	uv run ruff check . && uv run ruff format --check .

ci: lint test predict
