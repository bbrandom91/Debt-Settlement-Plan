
.DEFAULT_GOAL := help

# Environment paths
DEV_ENV := .venv
CI_ENV := .venv-ci
PROD_ENV := .venv-prod

# Application features
APP_EXTRAS := --extra dashboard

.PHONY: help lock dev test lint check schedules dashboard ci-test prod-sync prod-check clean

help:
	@echo "Available commands:"
	@echo "  make lock        Resolve dependencies"
	@echo "  make dev         Create local development environment"
	@echo "  make test        Run local tests"
	@echo "  make lint        Run Ruff"
	@echo "  make check       Run tests and lint"
	@echo "  make schedules   Optimize all clients and persist schedules to data/schedules"
	@echo "  make dashboard   Launch the Streamlit dashboard"
	@echo "  make ci-test     Run tests in a minimal CI environment"
	@echo "  make prod-sync   Create deployment environment"
	@echo "  make prod-check  Validate deployment dependencies"
	@echo "  make clean       Remove uv environments"

# Explicitly update lockfile
lock:
	uv lock

# Local environment: includes dev tools
dev:
	UV_PROJECT_ENVIRONMENT=$(DEV_ENV) uv sync --locked \
		$(APP_EXTRAS)

# Run tests with local development environment
test: dev
	UV_PROJECT_ENVIRONMENT=$(DEV_ENV) uv run --no-sync \
		pytest tests/

# Run lint checks
lint: dev
	UV_PROJECT_ENVIRONMENT=$(DEV_ENV) uv run --no-sync \
		ruff check src/

# Combined local checks
check: test lint

# Optimize all clients and persist schedules to data/schedules
schedules: dev
	UV_PROJECT_ENVIRONMENT=$(DEV_ENV) uv run --no-sync \
		python src/schedule_optimizer/build_settlements.py

# Streamlit dashboard (run `make schedules` first)
dashboard: dev
	UV_PROJECT_ENVIRONMENT=$(DEV_ENV) uv run --no-sync \
		streamlit run dashboard/app.py

# CI: test dependencies only
ci-test:
	UV_PROJECT_ENVIRONMENT=$(CI_ENV) uv sync --locked \
		--no-default-groups --group test $(APP_EXTRAS)
	UV_PROJECT_ENVIRONMENT=$(CI_ENV) uv run --no-sync \
		pytest tests/

# Deployment: runtime dependencies only
prod-sync:
	UV_PROJECT_ENVIRONMENT=$(PROD_ENV) uv sync --locked \
		--no-default-groups --no-editable $(APP_EXTRAS)

# Validate deployment dependencies
prod-check: prod-sync
	UV_PROJECT_ENVIRONMENT=$(PROD_ENV) uv run --no-sync \
		python -c "import numpy, pandas, scipy, faker, ortools, pyarrow, tqdm"

# Clean generated virtual environments
clean:
	rm -rf $(DEV_ENV) $(CI_ENV) $(PROD_ENV)
