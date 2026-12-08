"""
Lab 10 Task 2: FastAPI inference service

Run:
    lab10/.venv/bin/uvicorn app.main:app --app-dir lab10 --port 8000

Endpoints:
    GET  /health    is the model loaded; model version and hash; uptime
    POST /predict   {"image": 28 x 28 normalized floats} -> 10 probabilities
    GET  /drift     KS / PSI drift check on the last 200 logged requests

Design:
    - the ONNX model is loaded once, at startup (lifespan), never per request
    - invalid input (wrong shape, out of range, NaN, wrong type, bad JSON)
      gets a 400 with a message that says what is wrong
    - every prediction is logged to logs/requests.jsonl (Task 6)
"""

import time
from contextlib import asynccontextmanager

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import monitoring
from .preprocessing import CARD, LABELS, MODEL_DIR, InputError, features, input_hash, softmax, to_image

LOAD_COUNT = 0  # how many times the model was loaded in this process (tests check it is 1)


class PredictRequest(BaseModel):
    image: list[list[float]] = Field(
        ..., description="28 x 28 grayscale image, normalized as (x/255 - 0.2860) / 0.3530")


class PredictResponse(BaseModel):
    probabilities: list[float]
    predicted_class: int
    label: str
    confidence: float
    model_version: str
    inference_ms: float


def load_model():
    global LOAD_COUNT
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(MODEL_DIR / CARD["file"]), options, providers=["CPUExecutionProvider"])
    LOAD_COUNT += 1
    return session


@asynccontextmanager
async def lifespan(app):
    app.state.session = load_model()
    app.state.started = time.time()
    app.state.reference = monitoring.load_reference()
    app.state.request_log = monitoring.JsonlLog(monitoring.log_dir() / "requests.jsonl")
    app.state.alert_log = monitoring.JsonlLog(monitoring.log_dir() / "alerts.jsonl")
    yield


app = FastAPI(title="Fashion-MNIST classifier", version=CARD["version"], lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def bad_request(request: Request, exc: RequestValidationError):
    problems = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:5]]
    return JSONResponse(status_code=400, content={"error": "invalid request", "details": problems})


@app.exception_handler(InputError)
async def bad_input(request: Request, exc: InputError):
    return JSONResponse(status_code=400, content={"error": "invalid image", "details": [str(exc)]})


@app.get("/health")
def health():
    loaded = getattr(app.state, "session", None) is not None
    return {"status": "ok" if loaded else "loading", "model_loaded": loaded,
            "model": CARD["name"], "model_version": CARD["version"], "model_sha256": CARD["sha256"],
            "uptime_s": round(time.time() - app.state.started, 1) if loaded else 0.0}


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest):
    start = time.perf_counter()
    image = to_image(body.image)                      # raises InputError -> 400
    t0 = time.perf_counter()
    logits = app.state.session.run(["logits"], {"image": image.reshape(1, 1, 28, 28)})[0][0]
    inference_ms = (time.perf_counter() - t0) * 1000
    probs = softmax(logits.astype(np.float64))
    cls = int(probs.argmax())
    app.state.request_log.write({
        "time": monitoring.now_iso(),
        "input_hash": input_hash(image),
        "prediction": cls,
        "label": LABELS[cls],
        "confidence": round(float(probs[cls]), 6),
        "latency_ms": round((time.perf_counter() - start) * 1000, 4),
        "inference_ms": round(inference_ms, 4),
        **{k: round(v, 6) for k, v in features(image).items()},
        "model_version": CARD["version"],
    })
    return PredictResponse(probabilities=[float(p) for p in probs], predicted_class=cls, label=LABELS[cls],
                           confidence=float(probs[cls]), model_version=CARD["version"],
                           inference_ms=inference_ms)


@app.get("/drift")
def drift():
    return monitoring.run_drift_check(app.state.request_log, app.state.alert_log, app.state.reference)
