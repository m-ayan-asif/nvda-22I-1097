# NVDA market-intelligence: single-command entry points.
# Works on the host (uses `uv run`) and inside the app container (venv already on PATH, no uv there).
.NOTPARALLEL:
.DEFAULT_GOAL := help
SHELL := /bin/sh

# Inside the container uv is absent and /app/.venv/bin is on PATH -> plain python.
RUN := $(shell command -v uv >/dev/null 2>&1 && echo "uv run" || echo "")
PYTHON := $(RUN) python
COMPOSE ?= docker compose

.PHONY: help test train up dev down logs ps config data docker-test docker-train export-evidence

help: ## List targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-13s %s\n", $$1, $$2}'

test: ## Run the test suite (host or inside the app container)
	$(PYTHON) -m pytest -q

train: ## Train a candidate on visible data, gate it and promote if it passes
	$(PYTHON) -m nvda.agent train

up: ## Build and start the full stack (mode chosen by DATA_MODE in .env); fetches the dataset first if missing
	@test -f data/nvda.csv || { echo ">> data/nvda.csv missing: running 'make data' (dvc pull from Azure)"; rm -rf data/nvda.csv; $(MAKE) data; }
	$(COMPOSE) up --build -d

dev: ## Start the stack in replay mode against the local mock API (profile dev)
	DATA_MODE=replay MARKET_API_URL=http://mock-api:9000 \
	MARKET_API_TOKEN=$${DEV_MARKET_API_TOKEN:-dev-token} SESSION_ID=$${DEV_SESSION_ID:-mock-session} \
	$(COMPOSE) -p nvda-dev --profile dev up --build -d

down: ## Stop the stack (named volumes are kept)
	$(COMPOSE) down

dev-down: ## Stop the dev (mock replay) stack; its volumes are separate from the real ones
	$(COMPOSE) -p nvda-dev --profile dev down

logs: ## Follow app logs
	$(COMPOSE) logs -f app

ps: ## Show service status
	$(COMPOSE) ps

config: ## Validate the compose file
	$(COMPOSE) config -q

data: ## Fetch the DVC-tracked dataset
	$(RUN) dvc pull -r azure-public || $(RUN) dvc pull -r localstore

docker-test: ## Run `make test` inside the running app container
	$(COMPOSE) exec app make test

docker-train: ## Run `make train` inside the running app container
	$(COMPOSE) exec app make train

export-evidence: ## Copy runtime evidence + model metadata from the app container into evidence/runtime_export/<UTC>/
	./scripts/export_evidence.sh
