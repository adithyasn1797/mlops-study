# NYC taxi trip-duration MLOps project. Run `make help` for targets.
PY ?= .mlops/bin/python
export MLFLOW_DISABLE_AGENT_HINT=1

TRAIN_MONTH ?= 2026-01
VAL_MONTH   ?= 2026-02
MONTHS      ?= 2026-03 2026-04 2026-05

.PHONY: help install test train monitor monitor-retrain up down serve build integration-test mlflow-ui all

help:
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-18s %s\n", $$1, $$2}'

install: ## Install the dev environment into .mlops
	test -x $(PY) || python3 -m venv .mlops
	$(PY) -m pip install -r requirements.txt

test: ## Unit tests
	$(PY) -m pytest -q -p no:warnings

train: ## Train, register, promote and export the model (MLflow + Prefect)
	$(PY) -m pipelines.train_flow --train-month $(TRAIN_MONTH) --val-month $(VAL_MONTH)

up: ## Start Postgres, Adminer, Grafana and the prediction service
	docker compose up -d --build --wait

down: ## Stop the stack (data volumes are kept)
	docker compose down

monitor: ## Batch-monitor MONTHS and write metrics to Postgres/Grafana
	$(PY) -m pipelines.monitor_flow --month $(MONTHS)

monitor-retrain: ## Same as monitor, retraining automatically if a month degrades
	$(PY) -m pipelines.monitor_flow --month $(MONTHS) --retrain-on-drift

serve: ## Run the prediction service locally without Docker
	$(PY) predict.py

build: ## Build the prediction-service image
	docker compose build prediction-service

integration-test: ## Start the service in Docker and test it end to end
	tests/integration_test.sh

mlflow-ui: ## MLflow UI on http://localhost:5000
	$(PY) -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

all: test train up monitor integration-test ## Everything, in order
