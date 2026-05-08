.PHONY: help install install-dev fmt lint typecheck test test-fast cov bench-smoke ingest-sample dashboard api docker-up docker-down clean

PY ?= python
VENV ?= .venv
BIN := $(VENV)/bin

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install:  ## Create venv and install runtime deps
	$(PY) -m venv $(VENV)
	$(BIN)/pip install -U pip wheel
	$(BIN)/pip install -e .

install-dev:  ## Install dev deps + pre-commit hooks
	$(BIN)/pip install -e ".[dev,dashboard]"
	$(BIN)/pre-commit install

fmt:  ## Auto-format with ruff
	$(BIN)/ruff format src tests scripts dashboard
	$(BIN)/ruff check --fix src tests scripts dashboard

lint:  ## Lint with ruff
	$(BIN)/ruff check src tests scripts dashboard

typecheck:  ## Run mypy
	$(BIN)/mypy src

test:  ## Run all tests with coverage
	$(BIN)/pytest

test-fast:  ## Run only fast unit tests (skip integration + slow)
	$(BIN)/pytest -m "not integration and not slow"

cov:  ## Generate HTML coverage report
	$(BIN)/pytest --cov-report=html
	@echo "Open htmlcov/index.html"

ingest-sample:  ## Pull a 5-company SEC sample
	$(BIN)/finrag ingest --sample

bench-smoke:  ## Run the 50-question smoke benchmark
	$(BIN)/finrag bench --suite smoke

dashboard:  ## Launch Streamlit UI
	$(BIN)/streamlit run dashboard/app.py

api:  ## Launch FastAPI dev server
	$(BIN)/uvicorn finrag.api.main:app --reload --port 8000

docker-up:  ## Boot Qdrant + Postgres
	docker compose up -d

docker-down:  ## Stop docker stack
	docker compose down

clean:  ## Remove caches and build artifacts
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	find . -type d -name __pycache__ -exec rm -rf {} +
