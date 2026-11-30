# sk-ai-rag: the skeleton contract (masterplan §4.1) for an AI service. `make help` lists the targets.
.DEFAULT_GOAL := help
.PHONY: help setup fmt lint typecheck test test-int config-check audit docs run migrate up down docker-build smoke ask-live record ci

IMAGE ?= sk-ai-rag:local
VERSION ?= $(shell git rev-parse --short HEAD 2>/dev/null || echo dev)
PORT ?= 12100

help: ## List targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

UV ?= uv
APP_ENV ?= local
export APP_ENV

setup: ## Install dependencies (creates uv.lock: commit it) and the git hooks
	$(UV) sync
	-$(UV) run pre-commit install --hook-type pre-commit --hook-type commit-msg

fmt: ## Format and auto-fix
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

lint: ## ruff, import-linter (layers), deptry (dependencies)
	$(UV) run ruff check .
	$(UV) run ruff format --check .
	$(UV) run lint-imports
	$(UV) run deptry src

typecheck: ## mypy --strict and basedpyright
	$(UV) run mypy
	$(UV) run basedpyright

test: ## Unit + architecture tests with branch coverage (fails under 85 %)
	$(UV) run pytest -m "not integration" --cov --cov-report=term --cov-report=xml

config-check: ## Validate config/{local,ci,stg,prod} (parity, secrets, invariants) and load each one
	$(UV) run python scripts/config_check.py
	@for env in local ci stg prod; do APP_ENV=$$env $(UV) run python -c "from sk_ai_rag.config.settings import get_settings; s = get_settings(); print('settings ok:', s.app_env)" || exit 1; done

audit: ## Known vulnerabilities in dependencies (needs network)
	$(UV) run pip-audit --progress-spinner off --skip-editable

docs: ## Build the docs (mkdocs-material + mkdocstrings)
	$(UV) run mkdocs build --strict


test-int: ## The one integration test (pgvector Postgres in Testcontainers; needs Docker), time-boxed
	timeout 600 $(UV) run pytest -m integration

run: ## Run the API on the host (APP_ENV=local: recorded model, see config/local.env); needs `make up` for Postgres
	$(UV) run uvicorn sk_ai_rag.main:create_app --factory --reload --host 127.0.0.1 --port $(PORT)

migrate: ## Apply database migrations for APP_ENV (default local)
	$(UV) run alembic upgrade head

up: ## Start the compose stack (API + pgvector Postgres + migrations) on 127.0.0.1
	VERSION=$(VERSION) docker compose up -d --build --wait

down: ## Stop the compose stack and remove its volumes
	docker compose down -v --remove-orphans

docker-build: ## Build the image ($(IMAGE))
	docker build --build-arg VERSION=$(VERSION) -t $(IMAGE) .

smoke: ## Start the built image (recorded model, ephemeral ports): readiness, upload, a cited answer
	./scripts/smoke.sh $(IMAGE)

ask-live: ## (spends tokens) Ask the real model once: LLM_MODE=live, needs ANTHROPIC_API_KEY (or Bedrock credentials)
	LLM_MODE=live $(UV) run python -c "import sys; from sk_ai_rag.llm.client import make_client; from sk_ai_rag.config.settings import get_settings; s = get_settings(); print(make_client(s.llm).models.retrieve(s.llm.model).id)"

record: ## (spends tokens) Re-record a cassette: LLM_MODE=record LLM_CASSETTE=<name> + the request you want recorded
	@echo "Set LLM_MODE=record LLM_CASSETTE=<name>, run the request (make run + curl), commit tests/cassettes/<name>.json"

ci: setup lint typecheck test test-int config-check docker-build smoke ## Everything the PR pipeline runs (no model calls)
