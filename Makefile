.DEFAULT_GOAL := help
SHELL := /bin/bash

PYTHON ?= python3
VENV   ?= .venv
BIN    := $(VENV)/bin

.PHONY: help
help: ## Show this help
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage: make \033[36m<target>\033[0m\n\n"} \
		/^[a-zA-Z_-]+:.*?##/ { printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

# --------------------------------------------------------------------------- #
# Setup
# --------------------------------------------------------------------------- #
$(BIN)/python:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip

.PHONY: install
install: $(BIN)/python ## Install the package with dev tooling (editable)
	$(BIN)/pip install -e ".[dev,anthropic]"
	@test -f .env || (cp .env.example .env && echo "Created .env from .env.example - add your API keys.")

.PHONY: hooks
hooks: ## Install pre-commit hooks
	$(BIN)/pre-commit install

# --------------------------------------------------------------------------- #
# Quality
# --------------------------------------------------------------------------- #
.PHONY: lint
lint: ## Lint and check formatting
	$(BIN)/ruff check src tests
	$(BIN)/ruff format --check src tests

.PHONY: format
format: ## Auto-format and fix lint issues
	$(BIN)/ruff check --fix src tests
	$(BIN)/ruff format src tests

.PHONY: typecheck
typecheck: ## Static type checking (mypy --strict)
	$(BIN)/mypy

.PHONY: test
test: ## Run the test suite (offline, no API keys needed)
	$(BIN)/pytest

.PHONY: coverage
coverage: ## Run tests with a coverage report
	$(BIN)/pytest --cov --cov-report=term-missing --cov-report=html

.PHONY: check
check: lint typecheck test ## Everything CI runs

# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
.PHONY: run
run: ## Start the API with auto-reload (http://localhost:8000/docs)
	$(BIN)/finance-agent serve --reload

.PHONY: doctor
doctor: ## Show configuration and which integrations are available
	$(BIN)/finance-agent doctor

.PHONY: ingest-sample
ingest-sample: ## Index the bundled sample document
	$(BIN)/finance-agent ingest data/sample_documents --doc-type analyst_note

.PHONY: sample-report
sample-report: ## Regenerate examples/sample_report.md (offline, synthetic data)
	$(BIN)/python scripts/generate_sample_report.py

# --------------------------------------------------------------------------- #
# Docker
# --------------------------------------------------------------------------- #
.PHONY: docker-build
docker-build: ## Build the container image
	docker build -t finance-research-agent:latest .

.PHONY: docker-up
docker-up: ## Start with docker compose
	docker compose up --build -d

.PHONY: docker-down
docker-down: ## Stop docker compose
	docker compose down

# --------------------------------------------------------------------------- #
# Housekeeping
# --------------------------------------------------------------------------- #
.PHONY: clean
clean: ## Remove caches and build artefacts
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage build dist *.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
