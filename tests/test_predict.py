import importlib

import pytest
from fastapi.testclient import TestClient


def make_client(monkeypatch, db_url=None):
    if db_url:
        monkeypatch.setenv("PREDICTIONS_DB_URL", db_url)
    else:
        monkeypatch.delenv("PREDICTIONS_DB_URL", raising=False)
    import taxi_duration.config

    importlib.reload(taxi_duration.config)  # pick up MODEL_PATH from the model_dir fixture
    import predict

    return TestClient(predict.create_app())  # fresh app and metrics registry per test


@pytest.fixture
def client(model_dir, monkeypatch):
    with make_client(monkeypatch) as c:  # the context manager runs the lifespan (loads the model)
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_version": "test"}


def test_predict(client):
    resp = client.post("/predict", json={"PULocationID": 1, "DOLocationID": 2, "trip_distance": 4.0})
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_version"] == "test"
    assert 10 < body["duration"] < 20  # synthetic data: duration ~ 3 + 3 * distance


@pytest.mark.parametrize(
    "payload",
    [
        {"PULocationID": 1, "DOLocationID": 2},
        {"PULocationID": "x", "DOLocationID": 2, "trip_distance": 1},
        {"PULocationID": 1, "DOLocationID": 2, "trip_distance": -1},
        {"PULocationID": 1, "DOLocationID": 2, "trip_distance": 90000},
    ],
)
def test_predict_rejects_bad_input(client, payload):
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422
    assert resp.json()["detail"]  # FastAPI says which field is wrong


def test_form(client):
    resp = client.post("/", data={"PULocationID": "1", "DOLocationID": "2", "trip_distance": "4"})
    assert "Predicted duration" in resp.text


def test_form_shows_validation_error(client):
    resp = client.post("/", data={"PULocationID": "1", "DOLocationID": "2", "trip_distance": "0"})
    assert resp.status_code == 200
    assert "trip_distance" in resp.text


def test_openapi_docs(client):
    assert "/predict" in client.get("/openapi.json").json()["paths"]


def test_logging_failure_does_not_break_serving(model_dir, monkeypatch):
    # An unreachable database must not affect responses, and the failure is counted.
    with make_client(monkeypatch, db_url="postgresql://nobody:x@127.0.0.1:1/none") as c:
        resp = c.post("/predict", json={"PULocationID": 1, "DOLocationID": 2, "trip_distance": 4.0})
        metrics = c.get("/metrics").text
    assert resp.status_code == 200
    assert metric_value(metrics, "taxi_prediction_log_failures_total") == 1


def metric_value(text: str, name: str) -> float:
    """Value of one sample line in Prometheus text format, e.g. 'name{a="b"} 3.0'."""
    for line in text.splitlines():
        if line.startswith(name + " ") or line.startswith(name + "{"):
            return float(line.rsplit(" ", 1)[1])
    raise AssertionError(f"{name} not found in /metrics")


def test_metrics(client):
    ride = {"PULocationID": 1, "DOLocationID": 2, "trip_distance": 4.0}
    for _ in range(3):
        client.post("/predict", json=ride)
    client.post("/predict", json={"PULocationID": 1})  # a 422
    client.get("/health")  # excluded from HTTP metrics

    text = client.get("/metrics").text
    ok = 'http_requests_total{handler="/predict",method="POST",status="2xx"}'
    bad = 'http_requests_total{handler="/predict",method="POST",status="4xx"}'
    assert metric_value(text, ok) == 3
    assert metric_value(text, bad) == 1
    assert 'handler="/health"' not in text
    assert metric_value(text, 'http_request_duration_seconds_count{handler="/predict",method="POST"}') == 4
    assert metric_value(text, "taxi_predicted_duration_minutes_count") == 3
    assert metric_value(text, "taxi_trip_distance_miles_sum") == 12.0
    assert metric_value(text, 'taxi_model_info{model_version="test"}') == 1


def test_metrics_not_in_api_docs(client):
    assert "/metrics" not in client.get("/openapi.json").json()["paths"]
