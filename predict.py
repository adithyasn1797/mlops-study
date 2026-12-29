"""Prediction web service (FastAPI).

Serves the model exported by the training flow (models/model.pkl, a full
sklearn Pipeline including feature engineering).

Observability:
- GET /metrics: Prometheus metrics (request rate, latency, errors, plus the
  model's inputs and predictions), scraped by Prometheus and shown in Grafana.
- If PREDICTIONS_DB_URL is set, every prediction is also written to Postgres,
  after the response is sent. That table is the raw data for drift analysis.

Run locally:  uv run uvicorn predict:app --port 9696 --reload
Docs:         http://localhost:9696/docs
"""

import html
import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Annotated

import joblib
import pandas as pd
from fastapi import APIRouter, BackgroundTasks, FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field, ValidationError

from taxi_duration import config

log = logging.getLogger("duration-prediction")

CREATE_PREDICTIONS = """
CREATE TABLE IF NOT EXISTS predictions (
    id            bigserial PRIMARY KEY,
    created_at    timestamptz NOT NULL DEFAULT now(),
    model_version text,
    pu_location   integer,
    do_location   integer,
    trip_distance double precision,
    prediction    double precision
)
"""


class Ride(BaseModel):
    PULocationID: int = Field(description="Pickup taxi zone ID", examples=[130])
    DOLocationID: int = Field(description="Dropoff taxi zone ID", examples=[205])
    trip_distance: float = Field(
        gt=0,
        le=config.MAX_TRIP_DISTANCE,
        allow_inf_nan=False,
        description="Trip distance in miles",
        examples=[3.2],
    )


class Prediction(BaseModel):
    duration: float = Field(description="Predicted trip duration in minutes")
    model_version: str


class Health(BaseModel):
    status: str
    model_version: str


class ModelMetrics:
    """Model-level metrics, next to the HTTP metrics from the instrumentator.

    Histograms of inputs and outputs give a live view of drift between the
    daily batch reports: e.g. the median predicted duration over the last hour.
    """

    def __init__(self, registry: CollectorRegistry):
        self.predictions = Histogram(
            "taxi_predicted_duration_minutes",
            "Predicted trip duration",
            buckets=(2, 5, 7.5, 10, 12.5, 15, 20, 25, 30, 40, 50, 60, 90),
            registry=registry,
        )
        self.trip_distance = Histogram(
            "taxi_trip_distance_miles",
            "trip_distance of incoming requests",
            buckets=(0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 50, 100),
            registry=registry,
        )
        self.model_info = Gauge(
            "taxi_model_info", "Model being served (value is always 1)", ["model_version"], registry=registry
        )
        self.log_failures = Counter(
            "taxi_prediction_log_failures_total",
            "Predictions that could not be written to Postgres",
            registry=registry,
        )


def open_prediction_log(url: str | None):
    """A connection pool for prediction logging, or None when logging is off."""
    if not url:
        return None
    from psycopg_pool import ConnectionPool

    # open(wait=False): the service starts even if Postgres is down.
    pool = ConnectionPool(url, min_size=1, max_size=4, open=False, kwargs={"autocommit": True})
    pool.open(wait=False)
    return pool


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(config.MODEL_PATH)
    meta = json.loads(config.MODEL_META_PATH.read_text()) if config.MODEL_META_PATH.exists() else {}
    app.state.model_version = meta.get("version", "unknown")
    app.state.metrics.model_info.labels(model_version=app.state.model_version).set(1)
    app.state.pool = open_prediction_log(os.getenv("PREDICTIONS_DB_URL"))
    app.state.table_ready = False
    yield
    if app.state.pool is not None:
        app.state.pool.close()


def predict_duration(request: Request, ride: Ride) -> float:
    duration = float(request.app.state.model.predict(pd.DataFrame([ride.model_dump()]))[0])
    metrics = request.app.state.metrics
    metrics.predictions.observe(duration)
    metrics.trip_distance.observe(ride.trip_distance)
    return duration


def log_prediction(state, ride: Ride, prediction: float) -> None:
    """Runs as a background task: monitoring must never slow down or break serving."""
    if state.pool is None:
        return
    try:
        with state.pool.connection(timeout=2) as conn:
            if not state.table_ready:
                conn.execute(CREATE_PREDICTIONS)
                state.table_ready = True
            conn.execute(
                "INSERT INTO predictions (model_version, pu_location, do_location, trip_distance, prediction)"
                " VALUES (%s, %s, %s, %s, %s)",
                (state.model_version, ride.PULocationID, ride.DOLocationID, ride.trip_distance, prediction),
            )
    except Exception:
        state.metrics.log_failures.inc()
        log.exception("Could not log prediction")


router = APIRouter()


# Plain `def` endpoints: FastAPI runs them in a thread pool, which suits
# CPU-bound model calls and the blocking Postgres driver.
@router.get("/health")
def health(request: Request) -> Health:
    return Health(status="ok", model_version=request.app.state.model_version)


@router.post("/predict")
def predict(ride: Ride, request: Request, background: BackgroundTasks) -> Prediction:
    duration = predict_duration(request, ride)
    background.add_task(log_prediction, request.app.state, ride, duration)
    return Prediction(duration=duration, model_version=request.app.state.model_version)


PAGE = """<!doctype html>
<html>
  <head><title>Taxi Duration Prediction</title></head>
  <body>
    <h1>NYC Taxi Duration Prediction</h1>
    <p>Model version: {version} &middot; <a href="/docs">API docs</a></p>
    <form method="post">
      <label>Pickup Location ID: <input type="number" name="PULocationID" required></label><br><br>
      <label>Dropoff Location ID: <input type="number" name="DOLocationID" required></label><br><br>
      <label>Trip Distance (miles):
        <input type="number" step="0.01" name="trip_distance" min="0.01" required></label><br><br>
      <button type="submit">Predict Duration</button>
    </form>
    {result}
  </body>
</html>"""


def page(request: Request, result: str = "") -> HTMLResponse:
    return HTMLResponse(PAGE.format(version=html.escape(request.app.state.model_version), result=result))


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
def home(request: Request):
    return page(request)


@router.post("/", response_class=HTMLResponse, include_in_schema=False)
def home_predict(
    request: Request,
    background: BackgroundTasks,
    PULocationID: Annotated[str, Form()],
    DOLocationID: Annotated[str, Form()],
    trip_distance: Annotated[str, Form()],
):
    try:
        ride = Ride(PULocationID=PULocationID, DOLocationID=DOLocationID, trip_distance=trip_distance)
    except ValidationError as e:
        errors = "; ".join(f"{err['loc'][0]}: {err['msg']}" for err in e.errors())
        return page(request, f"<p style='color:#b00'>{html.escape(errors)}</p>")
    duration = predict_duration(request, ride)
    background.add_task(log_prediction, request.app.state, ride, duration)
    return page(request, f"<h2>Predicted duration: {duration:.2f} minutes</h2>")


def create_app(registry: CollectorRegistry | None = None) -> FastAPI:
    """Build the service. Each app gets its own metrics registry (tests create several)."""
    registry = registry or CollectorRegistry()
    app = FastAPI(title="NYC Taxi Duration Prediction", version="1.0", lifespan=lifespan)
    app.state.metrics = ModelMetrics(registry)
    app.include_router(router)

    # Standard HTTP metrics: http_requests_total{handler,method,status} and
    # http_request_duration_seconds{handler,method} (histogram).
    Instrumentator(
        excluded_handlers=["/metrics", "/health"],  # scrapes and probes would swamp real traffic
        registry=registry,
    ).instrument(
        app,
        latency_lowr_buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
    ).expose(app, include_in_schema=False)
    return app


app = create_app()
