"""
Deployed prototype of the individual project: offline waste classification.

Run (from the repository root, after project/src/export_onnx.py):
    lab10/.venv/bin/uvicorn app:app --app-dir project/serve --port 8100

    curl -F "file=@photo.jpg" http://127.0.0.1:8100/predict

Endpoints:
    GET  /health    model loaded, version, uptime
    POST /predict   multipart upload of one photo (JPEG or PNG, at most 10 MB)
                    -> waste type, confidence, all 6 probabilities

The preprocessing is the evaluation transform used in training (project/src/data.py):
resize the shorter side to 256 (bilinear), centre crop 224 x 224, scale to [0, 1],
normalise with the ImageNet mean and std. It is reimplemented with Pillow and NumPy
so the service needs neither PyTorch nor torchvision; demo.py checks that it gives
the same test accuracy as the PyTorch pipeline.
"""

import io
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

PROJECT = Path(__file__).resolve().parents[1]
MODEL = PROJECT / "models" / "baseline.onnx"
METRICS = json.loads((PROJECT / "results" / "metrics.json").read_text())
CLASSES = METRICS["confusion_matrix"]["labels"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
RESIZE, CROP = 256, 224
MAX_BYTES = 10 * 1024 * 1024
MIN_SIDE = 32
LOG_LOCK = threading.Lock()


def preprocess(image):
    """PIL image -> float32 array (1, 3, 224, 224), the same as torchvision Resize(256) + CenterCrop(224)."""

    image = image.convert("RGB")
    w, h = image.size
    if w <= h:
        new_w, new_h = RESIZE, int(RESIZE * h / w)
    else:
        new_w, new_h = int(RESIZE * w / h), RESIZE
    image = image.resize((new_w, new_h), Image.BILINEAR)
    top = int(round((new_h - CROP) / 2.0))
    left = int(round((new_w - CROP) / 2.0))
    image = image.crop((left, top, left + CROP, top + CROP))
    x = np.asarray(image, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def load_session():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])


@asynccontextmanager
async def lifespan(app):
    app.state.session = load_session()          # once, at startup
    app.state.started = time.time()
    app.state.log = Path(os.environ.get("PROJECT_LOG_DIR", PROJECT / "serve" / "logs")) / "requests.jsonl"
    yield


app = FastAPI(title="Waste classifier prototype", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model": "mobilenet_v3_small fine-tuned on TrashNet", "classes": CLASSES,
            "test_macro_f1": METRICS["test_macro_f1"], "uptime_s": round(time.time() - app.state.started, 1)}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    start = time.perf_counter()
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(400, "image too large (max 10 MB)")
    if not data:
        raise HTTPException(400, "empty file")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "file is not a readable JPEG or PNG image") from None
    if min(image.size) < MIN_SIDE:
        raise HTTPException(400, f"image too small: {image.size[0]}x{image.size[1]} (min {MIN_SIDE} px per side)")

    t0 = time.perf_counter()
    logits = app.state.session.run(["logits"], {"image": preprocess(image)})[0][0]
    inference_ms = (time.perf_counter() - t0) * 1000
    probs = softmax(logits.astype(np.float64))
    cls = int(probs.argmax())
    record = {"time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
              "prediction": CLASSES[cls], "confidence": round(float(probs[cls]), 6),
              "latency_ms": round((time.perf_counter() - start) * 1000, 3), "inference_ms": round(inference_ms, 3),
              "image_size": list(image.size)}
    with LOG_LOCK:
        app.state.log.parent.mkdir(parents=True, exist_ok=True)
        with open(app.state.log, "a") as f:
            f.write(json.dumps(record) + "\n")
    return {"waste_type": CLASSES[cls], "confidence": float(probs[cls]),
            "probabilities": {c: float(p) for c, p in zip(CLASSES, probs)},
            "inference_ms": inference_ms, "latency_ms": record["latency_ms"]}
