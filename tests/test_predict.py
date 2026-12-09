import importlib

import pytest


@pytest.fixture
def client(model_dir, monkeypatch):
    monkeypatch.delenv("PREDICTIONS_DB_URL", raising=False)
    import taxi_duration.config
    importlib.reload(taxi_duration.config)
    import predict
    importlib.reload(predict)
    return predict.app.test_client()


def test_health(client):
    assert client.get("/health").get_json() == {"status": "ok", "model_version": "test"}


def test_predict(client):
    resp = client.post("/predict", json={"PULocationID": 1, "DOLocationID": 2, "trip_distance": 4.0})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["model_version"] == "test"
    assert 10 < body["duration"] < 20  # synthetic data: duration ~ 3 + 3 * distance


@pytest.mark.parametrize("payload", [
    {"PULocationID": 1, "DOLocationID": 2},
    {"PULocationID": "x", "DOLocationID": 2, "trip_distance": 1},
    {"PULocationID": 1, "DOLocationID": 2, "trip_distance": -1},
    {"PULocationID": 1, "DOLocationID": 2, "trip_distance": 90000},
])
def test_predict_rejects_bad_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 400


def test_form(client):
    resp = client.post("/", data={"PULocationID": "1", "DOLocationID": "2", "trip_distance": "4"})
    assert b"Predicted duration" in resp.data
