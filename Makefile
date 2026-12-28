.PHONY: sync regenerate gate gate-check test test-unit test-live lint build

sync:
	uv sync --locked --extra dev

regenerate:
	uv run python experiments/generate_reports.py --seed 1729

gate:
	uv run python experiments/check_gate.py

gate-check:
	uv run python experiments/check_gate.py --check

test:
	uv run pytest

test-unit:
	uv run pytest -m "not live"

test-live:
	uv run pytest -m live

lint:
	uv run ruff check .

build:
	uv build
