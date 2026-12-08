"""API tests with FastAPI's TestClient."""

import json

import numpy as np
import pytest

import app.main as main
from app.preprocessing import normalize_raw

DATA = np.load(main.MODEL_DIR.parent / "data" / "test_1000.npz")


def image(i=0):
    return normalize_raw(DATA["images"][i]).tolist()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["model_sha256"] == main.CARD["sha256"]


def test_predict_returns_ten_probabilities(client):
    r = client.post("/predict", json={"image": image(0)})
    assert r.status_code == 200
    body = r.json()
    assert len(body["probabilities"]) == 10
    assert sum(body["probabilities"]) == pytest.approx(1.0, abs=1e-5)
    assert body["predicted_class"] == int(np.argmax(body["probabilities"]))
    assert body["predicted_class"] == int(DATA["labels"][0])
    assert body["label"] == main.LABELS[body["predicted_class"]]


def test_model_is_loaded_once_not_per_request(client):
    before = main.LOAD_COUNT
    for i in range(5):
        assert client.post("/predict", json={"image": image(i)}).status_code == 200
    assert main.LOAD_COUNT == before


@pytest.mark.parametrize("payload", [
    {"image": np.zeros((27, 28)).tolist()},
    {"image": np.full((28, 28), 50.0).tolist()},
    {"image": "not an image"},
    {"img": image(0)},
    {},
])
def test_invalid_requests_get_400_with_details(client, payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 400
    assert r.json()["details"]


def test_malformed_json_gets_400(client):
    r = client.post("/predict", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 400


def test_every_prediction_is_logged(client):
    for i in range(3):
        client.post("/predict", json={"image": image(i)})
    client.post("/predict", json={"image": np.zeros((2, 2)).tolist()})   # rejected, not logged
    lines = (client.log_dir / "requests.jsonl").read_text().splitlines()
    assert len(lines) == 3
    record = json.loads(lines[0])
    for key in ["time", "input_hash", "prediction", "confidence", "latency_ms"]:
        assert key in record
    assert len(record["input_hash"]) == 64


def test_drift_endpoint_needs_enough_requests(client):
    client.post("/predict", json={"image": image(0)})
    body = client.get("/drift").json()
    assert body["alert"] is False and "not enough" in body["status"]
