"""Project settings. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "models"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", ROOT / "reports"))

# Model exported for the prediction service (a full sklearn Pipeline).
MODEL_PATH = Path(os.getenv("MODEL_PATH", MODELS_DIR / "model.pkl"))
MODEL_META_PATH = MODEL_PATH.with_name("model_meta.json")
# Reference data (validation set + predictions) paired with the exported model.
REFERENCE_PATH = MODEL_PATH.with_name("reference.parquet")

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT", "nyc-taxi")
MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "nyc-taxi-regressor")
PRODUCTION_ALIAS = "production"

# Postgres that Grafana reads from (see docker-compose.yml).
MONITORING_DB_URL = os.getenv(
    "MONITORING_DB_URL", "postgresql://postgres:example@localhost:5432/monitoring"
)

# Cleaning rules shared by training and monitoring.
MIN_DURATION, MAX_DURATION = 1, 60  # minutes
MAX_TRIP_DISTANCE = 100  # miles; the raw data has values up to ~180,000

# Model inputs, and the wider set of raw columns watched for drift.
MODEL_INPUTS = ["PULocationID", "DOLocationID", "trip_distance"]
MONITOR_NUMERICAL = ["trip_distance", "passenger_count", "fare_amount", "total_amount"]
MONITOR_CATEGORICAL = ["PULocationID", "DOLocationID"]
TARGET = "duration"
