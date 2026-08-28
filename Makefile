.DEFAULT_GOAL := help

COMPOSE ?= docker compose
PYTHON ?= $(shell command -v python3 2>/dev/null || command -v python 2>/dev/null || echo python3)
PYTEST ?= $(PYTHON) -m pytest
# Host port 55436 by default (compose maps → container 5432). Avoids clash with
# playground Postgres on 55435.
PG_PORT ?= 55436
DSN ?= postgres://recql:recql@127.0.0.1:$(PG_PORT)/recql
RECQL_CORE_PATH ?= ../recql-python-core
RECQL_PLAYGROUND_PATH ?= ../recql-playground

export PG_PORT
export RECQL_CORE_PATH
export RECQL_PLAYGROUND_PATH

.PHONY: help up down reset logs test test-unit test-conformance test-conformance-docker build-conformance

help: ## Show targets
	@awk 'BEGIN {FS = ":.*## "}; /^[a-zA-Z0-9_-]+:.*## / {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@printf '\nDocker (recommended): make test-conformance-docker\n'
	@printf 'Default host port is $(PG_PORT) (set PG_PORT=… to override).\n'
	@printf 'Host DSN default: $(DSN)\n'

up: ## Start Postgres (pgvector) and wait for healthy
	$(COMPOSE) up -d postgres
	@echo "waiting for healthy… (DSN=$(DSN))"
	@for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do \
	  st=$$($(COMPOSE) ps postgres --format '{{.Health}}' 2>/dev/null || true); \
	  if [ "$$st" = "healthy" ]; then echo "postgres healthy"; exit 0; fi; \
	  if $(COMPOSE) ps -a postgres --format '{{.Status}}' 2>/dev/null | grep -qi exited; then \
	    echo "postgres exited — see: make logs"; exit 1; \
	  fi; \
	  sleep 2; \
	done; \
	echo "timed out waiting for healthy"; exit 1

down: ## Stop containers (keep volumes)
	$(COMPOSE) down

reset: ## Wipe Postgres volume and stop
	$(COMPOSE) down -v

logs: ## Tail Postgres logs
	$(COMPOSE) logs -f postgres

build-conformance: ## Build the conformance runner image
	$(COMPOSE) --profile conformance build conformance

test-unit: ## Backend-specific unit tests (no DB)
	@command -v $(PYTHON) >/dev/null || { echo "No $(PYTHON) on PATH"; exit 127; }
	$(PYTEST) tests/unit -q

test-conformance: ## Shared suite on the host (needs make up + local installs)
	@command -v $(PYTHON) >/dev/null || { echo "No $(PYTHON) on PATH — use: make test-conformance-docker"; exit 127; }
	RECQL_PG_DSN=$(DSN) $(PYTEST) tests/ -q

test-conformance-docker: ## Start Postgres + run suite inside Docker (recommended)
	@$(MAKE) up
	$(COMPOSE) --profile conformance run --rm --build conformance

test: test-conformance-docker ## Default: full docker conformance
