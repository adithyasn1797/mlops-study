# mlops-study: NYC taxi trip duration

Predicts green-taxi trip duration (minutes) from pickup zone, dropoff zone and
distance, with the full loop: experiment tracking, model registry, orchestrated
training, a containerised prediction service, and drift/performance monitoring
in Grafana, with optional automatic retraining.

```
            ┌──────────── pipelines/train_flow.py (Prefect) ───────────┐
data/*.parquet ─▶ clean ─▶ train candidates ─▶ MLflow tracking + registry
                                         └─▶ promote @production if better
                                         └─▶ export models/model.pkl + reference.parquet
                                                         │
          ┌──────────────────────────────────────────────┴───────────┐
          ▼                                                          ▼
predict.py (FastAPI, Docker :9696)              pipelines/monitor_flow.py (Prefect)
  ├─▶ GET /metrics ◀── Prometheus :9090 (alerts)        │
  └─▶ logs every prediction ─▶ Postgres ◀─ daily Evidently drift + MAE/RMSE
                    │             │                 └─▶ retrain if degraded
                    └─────────────┴─▶ Grafana :3000
```

## Quick start

Requires [uv](https://docs.astral.sh/uv/) (`sudo pacman -S uv` on Arch) and Docker.

```bash
make install            # .venv from uv.lock (Python 3.14)
make lint test          # ruff + unit tests
make train              # train + register + promote + export model
make up                 # Postgres, Adminer, Prometheus, Grafana, prediction service
make monitor            # monitor 2026-03..05, fills the Grafana dashboard
make integration-test   # end-to-end check of the Docker service
```

- Grafana: http://localhost:3000 (admin / admin) → *NYC Taxi Duration - Model Monitoring* (pick the model version at the top)
  and *NYC Taxi Duration - Prediction Service* (traffic, latency, errors, live predictions)
- Prometheus: http://localhost:9090 (alerts at http://localhost:9090/alerts)
- Prediction UI: http://localhost:9696, API: `POST /predict`, `GET /health`,
  interactive API docs: http://localhost:9696/docs (invalid input gets a 422 naming the field)
- MLflow UI: `make mlflow-ui` → http://localhost:5000
- Adminer (DB browser): http://localhost:8080 (server `db`, user `postgres`, password `example`)
- Monthly Evidently HTML reports: `reports/monitoring/drift_YYYY-MM.html`

```bash
curl -X POST localhost:9696/predict -H 'Content-Type: application/json' \
  -d '{"PULocationID": 130, "DOLocationID": 205, "trip_distance": 3.2}'
```

## Layout

| Path | What it is |
|---|---|
| `taxi_duration/` | Shared code: config, data cleaning, feature pipeline (used by training, monitoring and serving) |
| `pipelines/train_flow.py` | Prefect flow: train LinearRegression + XGBoost, log to MLflow, register, promote, export |
| `pipelines/monitor_flow.py` | Prefect flow: daily Evidently drift + error metrics → Postgres, HTML report, retrain trigger |
| `predict.py` | FastAPI prediction service; logs predictions to Postgres (in the background) when `PREDICTIONS_DB_URL` is set |
| `pyproject.toml`, `uv.lock` | Dependencies: serving deps in `[project]`, plus `pipeline`, `dev` and `notebooks` groups; one lockfile for all |
| `Dockerfile` | Serving image: installs only the serving deps from `uv.lock`, runs as a non-root user |
| `.github/workflows/ci.yml` | GitHub Actions: ruff + unit tests on every push and pull request |
| `docker-compose.yml`, `configs/`, `dashboards/` | Postgres, Adminer, Prometheus (scrape config + alert rules), Grafana (provisioned datasources + dashboards), prediction service |
| `tests/` | Unit tests (`make test`) and Docker integration test |
| `*.ipynb` | Original exploration notebooks |

## Notes

- **The model is one scikit-learn Pipeline** (feature dicts → DictVectorizer → regressor),
  so the vectorizer can't get out of sync with the model.
- **Cleaning** drops trips outside 1–60 minutes, `trip_distance` ≤ 0 or > 100 miles
  (the raw files contain distances up to ~180,000 miles, which previously pushed
  test RMSE above 1000), and stray pickups outside the file's month.
- **Promotion gate:** a new model gets the `production` alias only if its validation
  RMSE beats the current production model on the same validation month. Exception: if
  production was trained with different scikit-learn/XGBoost versions (recorded as run
  tags), a retrained model within 1% of its RMSE replaces it, because a pickled model is
  only supported by the library versions it was saved with.
- **Two kinds of online monitoring:** Prometheus holds *metrics* (request rate,
  latency, errors, histograms of inputs and predictions) for dashboards and alerts;
  Postgres holds *every prediction* as rows, the raw data that drift analysis needs.
- **Alerts** (`configs/prometheus_rules.yml`): service down, >5% server errors,
  p95 latency >250 ms, prediction logging failing, median prediction outside 5–25 min.
  They show in Prometheus; add an Alertmanager to send them to Slack or e-mail.
- **One uvicorn process per container**, because Prometheus metrics are per process.
  Scale with more containers (Kubernetes replicas, or Compose replicas behind a load
  balancer), not with `--workers`.
- **Upgrading dependencies:** `uv lock --upgrade`, then `make train` (re-exports the model
  under the new versions), `make test`, `make up`.
- **Monitoring thresholds** (in `monitor_flow.py`): a day is flagged when prediction
  drift (normed Wasserstein) > 0.1 or ≥ 50% of columns drift; a month is *degraded*
  when ≥ 50% of days are flagged or MAE is 20% worse than on the reference data.
  `make monitor-retrain` then retrains on the previous month and validates on the degraded one.
- **Zone columns are grouped** into the 20 busiest zones plus `other` before drift checks.
  With ~240 zones and ~1,300 trips a day, comparing every zone flagged drift on every
  day from sampling noise alone (a random sample of the reference scored ~0.15).
- **"Share of rows with missing values"** (`share_rows_with_missing`) is the fraction of
  trips with any missing monitored value, in practice `passenger_count` (~13.5% normally).
- **pandas is pinned to 2.3.x** because Evidently 0.7 does not work with pandas 3.
- **Notebooks:** start Jupyter with `uv run jupyter lab` to use `.venv`. The old `.mlops` env still works but is no longer updated.
- Settings can be overridden with environment variables (see `taxi_duration/config.py`).
