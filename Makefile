PY ?= .venv/bin/python

.PHONY: venv install lint format typecheck test check bench bench-sift sift serve docker clean

venv:
	python3.12 -m venv .venv

install: venv
	$(PY) -m pip install -e ".[dev]"

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

typecheck:
	$(PY) -m mypy

test:
	$(PY) -m pytest -q

check: lint typecheck test

clean:
	rm -rf .mypy_cache .ruff_cache .pytest_cache .hypothesis build dist
