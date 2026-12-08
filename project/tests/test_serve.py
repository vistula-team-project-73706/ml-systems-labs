"""Tests of the deployed prototype (project/serve/app.py).

They need the exported ONNX model (project/src/export_onnx.py) and the TrashNet
photos (project/src/pipeline.py), so they are skipped where those are missing (CI).
Run with the Lab 10 environment: lab10/.venv/bin/python -m pytest project/tests/test_serve.py
"""

import csv
import io
import sys
from pathlib import Path

import pytest

SERVE = Path(__file__).resolve().parents[1] / "serve"
REPO = SERVE.parents[1]
MANIFEST = SERVE.parent / "results" / "split_manifest.csv"
ROWS = [r for r in csv.DictReader(open(MANIFEST)) if r["split"] == "test"] if MANIFEST.exists() else []
READY = (SERVE.parent / "models" / "baseline.onnx").exists() and ROWS and (REPO / ROWS[0]["path"]).exists()
pytestmark = pytest.mark.skipif(not READY, reason="needs baseline.onnx and the TrashNet photos")

if READY:
    fastapi = pytest.importorskip("fastapi")
    PIL = pytest.importorskip("PIL")
    sys.path.insert(0, str(SERVE))


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("PROJECT_LOG_DIR", str(tmp_path))
    from fastapi.testclient import TestClient
    import app

    with TestClient(app.app) as c:
        c.log = tmp_path / "requests.jsonl"
        yield c


def test_preprocess_shape_and_normalisation():
    from PIL import Image
    import app

    x = app.preprocess(Image.new("RGB", (512, 384), (255, 255, 255)))
    assert x.shape == (1, 3, 224, 224)
    assert x[0, 0, 0, 0] == pytest.approx((1 - 0.485) / 0.229, rel=1e-5)


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and len(body["classes"]) == 6


def test_predict_a_real_photo_and_log_it(client):
    row = next(r for r in ROWS if r["label"] == "paper")
    with open(REPO / row["path"], "rb") as f:
        r = client.post("/predict", files={"file": ("p.jpg", f, "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    import app

    assert list(body["probabilities"]) == app.CLASSES
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-6
    assert client.log.read_text().count("\n") == 1


@pytest.mark.parametrize("name, content", [("x.txt", b"hello"), ("empty.jpg", b"")])
def test_bad_files_get_400(client, name, content):
    assert client.post("/predict", files={"file": (name, content, "application/octet-stream")}).status_code == 400


def test_tiny_image_gets_400(client):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (10, 10)).save(buf, format="PNG")
    r = client.post("/predict", files={"file": ("t.png", buf.getvalue(), "image/png")})
    assert r.status_code == 400 and "too small" in r.json()["detail"]
