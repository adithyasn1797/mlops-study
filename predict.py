"""Prediction web service.

Serves the model exported by the training flow (models/model.pkl, a full
sklearn Pipeline including feature engineering). If PREDICTIONS_DB_URL is set,
every prediction is also logged to Postgres for online monitoring in Grafana.

Run locally:  python predict.py          (or: gunicorn --bind=0.0.0.0:9696 predict:app)
"""
import html
import json
import logging
import math
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, request

from taxi_duration import config

log = logging.getLogger("duration-prediction")

model = joblib.load(config.MODEL_PATH)
MODEL_META = json.loads(config.MODEL_META_PATH.read_text()) if config.MODEL_META_PATH.exists() else {}
MODEL_VERSION = MODEL_META.get("version", "unknown")
PREDICTIONS_DB_URL = os.getenv("PREDICTIONS_DB_URL")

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


class InvalidRide(ValueError):
    pass


def parse_ride(data) -> dict:
    if not isinstance(data, dict):
        raise InvalidRide("Expected a JSON object")
    try:
        ride = {
            "PULocationID": int(data["PULocationID"]),
            "DOLocationID": int(data["DOLocationID"]),
            "trip_distance": float(data["trip_distance"]),
        }
    except KeyError as e:
        raise InvalidRide(f"Missing field: {e.args[0]}") from None
    except (TypeError, ValueError):
        raise InvalidRide("PULocationID/DOLocationID must be integers, trip_distance a number") from None
    if not math.isfinite(ride["trip_distance"]) or not 0 < ride["trip_distance"] <= config.MAX_TRIP_DISTANCE:
        raise InvalidRide(f"trip_distance must be in (0, {config.MAX_TRIP_DISTANCE}]")
    return ride


def predict(ride: dict) -> float:
    return float(model.predict(pd.DataFrame([ride]))[0])


_table_ready = False


def log_prediction(ride: dict, prediction: float) -> None:
    """Best effort: monitoring must never break serving."""
    global _table_ready
    if not PREDICTIONS_DB_URL:
        return
    try:
        import psycopg
        with psycopg.connect(PREDICTIONS_DB_URL, autocommit=True, connect_timeout=2) as conn:
            if not _table_ready:
                conn.execute(CREATE_PREDICTIONS)
                _table_ready = True
            conn.execute(
                "INSERT INTO predictions (model_version, pu_location, do_location, trip_distance, prediction)"
                " VALUES (%s, %s, %s, %s, %s)",
                (MODEL_VERSION, ride["PULocationID"], ride["DOLocationID"], ride["trip_distance"], prediction),
            )
    except Exception:
        log.exception("Could not log prediction")


app = Flask("duration-prediction")


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_version": MODEL_VERSION})


@app.post("/predict")
def predict_endpoint():
    try:
        ride = parse_ride(request.get_json(silent=True))
    except InvalidRide as e:
        return jsonify({"error": str(e)}), 400
    duration = predict(ride)
    log_prediction(ride, duration)
    return jsonify({"duration": duration, "model_version": MODEL_VERSION})


@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    if request.method == "POST":
        try:
            ride = parse_ride(request.form.to_dict())
            duration = predict(ride)
            log_prediction(ride, duration)
            result = f"<h2>Predicted duration: {duration:.2f} minutes</h2>"
        except InvalidRide as e:
            result = f"<p style='color:#b00'>{html.escape(str(e))}</p>"

    return f"""
    <html>
        <head><title>Taxi Duration Prediction</title></head>
        <body>
            <h1>NYC Taxi Duration Prediction</h1>
            <p>Model version: {html.escape(MODEL_VERSION)}</p>
            <form method="POST">
                <label>Pickup Location ID:</label>
                <input type="number" name="PULocationID" required><br><br>
                <label>Dropoff Location ID:</label>
                <input type="number" name="DOLocationID" required><br><br>
                <label>Trip Distance (miles):</label>
                <input type="number" step="0.01" name="trip_distance" min="0.01" required><br><br>
                <button type="submit">Predict Duration</button>
            </form>
            {result}
        </body>
    </html>
    """


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=9696)
