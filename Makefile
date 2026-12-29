# NYC taxi trip-duration MLOps project. Run `make help` for targets.
# Uses uv (https://docs.astral.sh/uv/). Install it with `sudo pacman -S uv`
# (or see the uv docs); until then the copy in .mlops is used.
UV ?= $(shell command -v uv 2>/dev/null || echo .mlops/bin/uv)
RUN := $(UV) run
export MLFLOW_DISABLE_AGENT_HINT=1

TRAIN_MONTH ?= 2026-01
VAL_MONTH   ?= 2026-02
MONTHS      ?= 2026-03 2026-04 2026-05

.PHONY: help install lint format test train monitor monitor-retrain up down serve build \
        integration-test mlflow-ui all

help:
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-18s %s\n", $$1, $$2}'

install: ## Create .venv from uv.lock (all dependency groups)
	$(UV) sync --locked

lint: ## Check code style and common bugs (ruff)
	$(RUN) ruff check .
	$(RUN) ruff format --check .

format: ## Auto-fix lint issues and format the code
	$(RUN) ruff check --fix .
	$(RUN) ruff format .

test: ## Unit tests
	$(RUN) pytest

train: ## Train, register, promote and export the model (MLflow + Prefect)
	$(RUN) python -m pipelines.train_flow --train-month $(TRAIN_MONTH) --val-month $(VAL_MONTH)

up: ## Start Postgres, Adminer, Grafana and the prediction service
	docker compose up -d --build --wait

down: ## Stop the stack (data volumes are kept)
	docker compose down

monitor: ## Batch-monitor MONTHS and write metrics to Postgres/Grafana
	$(RUN) python -m pipelines.monitor_flow --month $(MONTHS)

monitor-retrain: ## Same as monitor, retraining automatically if a month degrades
	$(RUN) python -m pipelines.monitor_flow --month $(MONTHS) --retrain-on-drift

serve: ## Run the prediction service locally with auto-reload
	$(RUN) uvicorn predict:app --port 9696 --reload

build: ## Build the prediction-service image
	docker compose build prediction-service

integration-test: ## Start the service in Docker and test it end to end
	tests/integration_test.sh

mlflow-ui: ## MLflow UI on http://localhost:5000
	$(RUN) mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

all: lint test train up monitor integration-test ## Everything, in order
