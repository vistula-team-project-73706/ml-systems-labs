"""
Deployed-prototype demonstration (Lab 10 project milestone).

1. Parity: run the service's own preprocessing (Pillow + NumPy) and the ONNX model
   on all 379 test photos and compare accuracy / macro F1 with the PyTorch
   evaluation in results/metrics.json. Equal numbers mean no training-serving skew.
2. Live: start the real server (uvicorn), upload one test photo per class and two
   invalid files, and record every response.

    lab10/.venv/bin/python project/serve/demo.py

Output: project/results/prototype_demo.json
"""

import csv
import io
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

SERVE = Path(__file__).resolve().parent
PROJECT = SERVE.parent
REPO = PROJECT.parent
sys.path.insert(0, str(SERVE))
from app import CLASSES, METRICS, load_session, preprocess  # noqa: E402

PORT = 8100


def macro_f1(labels, preds, k):
    f1s = []
    for c in range(k):
        tp = sum(1 for y, p in zip(labels, preds) if y == c and p == c)
        fp = sum(1 for y, p in zip(labels, preds) if y != c and p == c)
        fn = sum(1 for y, p in zip(labels, preds) if y == c and p != c)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1s))


def parity(test_rows):
    session = load_session()
    labels, preds = [], []
    for r in test_rows:
        with Image.open(REPO / r["path"]) as img:
            logits = session.run(["logits"], {"image": preprocess(img)})[0][0]
        labels.append(CLASSES.index(r["label"]))
        preds.append(int(logits.argmax()))
    acc = float(np.mean(np.array(labels) == np.array(preds)))
    f1 = macro_f1(labels, preds, len(CLASSES))
    return {"test_images": len(labels), "serving_accuracy": acc, "serving_macro_f1": f1,
            "pytorch_accuracy": METRICS["test_accuracy"], "pytorch_macro_f1": METRICS["test_macro_f1"],
            "accuracy_difference": acc - METRICS["test_accuracy"], "macro_f1_difference": f1 - METRICS["test_macro_f1"]}


def wait(port, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.2)
    raise RuntimeError("server did not start")


def live(test_rows):
    logdir = tempfile.mkdtemp(prefix="project_serve_")
    server = subprocess.Popen([str(Path(sys.executable).parent / "uvicorn"), "app:app", "--app-dir", str(SERVE),
                               "--port", str(PORT), "--log-level", "warning"],
                              env={**os.environ, "PROJECT_LOG_DIR": logdir}, stderr=subprocess.PIPE)
    calls = []
    try:
        wait(PORT)
        base = f"http://127.0.0.1:{PORT}"
        calls.append({"request": "GET /health", "status": (h := httpx.get(base + "/health")).status_code,
                      "response": h.json()})
        for cls in CLASSES:
            row = next(r for r in test_rows if r["label"] == cls)
            with open(REPO / row["path"], "rb") as f:
                r = httpx.post(base + "/predict", files={"file": (Path(row["path"]).name, f, "image/jpeg")})
            body = r.json()
            calls.append({"request": f"POST /predict {Path(row['path']).name}", "true_label": cls,
                          "status": r.status_code, "waste_type": body["waste_type"],
                          "confidence": round(body["confidence"], 4), "correct": body["waste_type"] == cls,
                          "latency_ms": body["latency_ms"]})
        r = httpx.post(base + "/predict", files={"file": ("notes.txt", b"not an image", "text/plain")})
        calls.append({"request": "POST /predict notes.txt (invalid)", "status": r.status_code, "response": r.json()})
        tiny = io.BytesIO()
        Image.new("RGB", (8, 8)).save(tiny, format="PNG")
        r = httpx.post(base + "/predict", files={"file": ("tiny.png", tiny.getvalue(), "image/png")})
        calls.append({"request": "POST /predict tiny.png 8x8 (invalid)", "status": r.status_code, "response": r.json()})
    finally:
        server.send_signal(signal.SIGINT)
        server.wait(timeout=20)
    return calls


def main():
    rows = [r for r in csv.DictReader(open(PROJECT / "results" / "split_manifest.csv")) if r["split"] == "test"]
    result = {"parity": parity(rows), "live_calls": live(rows)}
    (PROJECT / "results" / "prototype_demo.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["parity"], indent=2))
    for c in result["live_calls"]:
        print(c["request"], c["status"], c.get("waste_type", ""), c.get("confidence", ""), c.get("response", "")
              if c["status"] != 200 else "")


if __name__ == "__main__":
    main()
