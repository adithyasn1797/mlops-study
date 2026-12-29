import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from taxi_duration.features import build_pipeline


def make_trips(n=400, seed=0, shift=0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pickup = pd.Timestamp("2026-03-01") + pd.to_timedelta(rng.integers(0, 3 * 86400, n), unit="s")
    distance = rng.uniform(0.5, 10, n) + shift
    duration = 3 + 3 * distance + rng.normal(0, 1, n)
    return pd.DataFrame(
        {
            "lpep_pickup_datetime": pickup,
            "lpep_dropoff_datetime": pickup + pd.to_timedelta(duration, unit="m"),
            "PULocationID": rng.integers(1, 6, n),
            "DOLocationID": rng.integers(1, 6, n),
            "trip_distance": distance,
            "passenger_count": rng.integers(1, 4, n).astype(float),
            "fare_amount": 3 + 2.5 * distance,
            "total_amount": 5 + 2.5 * distance,
            "duration": duration,
        }
    )


@pytest.fixture
def trips():
    return make_trips()


@pytest.fixture
def model_dir(tmp_path, trips, monkeypatch):
    """A tiny trained pipeline exported the same way the training flow does it."""
    model = build_pipeline(LinearRegression()).fit(trips, trips["duration"])
    joblib.dump(model, tmp_path / "model.pkl")
    (tmp_path / "model_meta.json").write_text(json.dumps({"version": "test"}))
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "model.pkl"))
    return tmp_path
