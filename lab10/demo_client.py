"""
Demo client for the Lab 10 service: sends real test images to a running server.

Start the server first (from the repository root):
    lab10/.venv/bin/uvicorn app.main:app --app-dir lab10 --port 8000

Then, in a second terminal:
    lab10/.venv/bin/python lab10/demo_client.py            # health + 5 test images
    lab10/.venv/bin/python lab10/demo_client.py --bad      # invalid requests -> 400
    lab10/.venv/bin/python lab10/demo_client.py --drift    # 200 brighter images, then GET /drift
"""

import argparse
import sys
from pathlib import Path

import httpx
import numpy as np

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))
from app.preprocessing import LABELS, normalize_raw  # noqa: E402

DATA = np.load(LAB / "data" / "test_1000.npz")


def show(title, r):
    print(f"\n{title}\n  HTTP {r.status_code}: {r.json()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--bad", action="store_true", help="send invalid requests")
    parser.add_argument("--drift", action="store_true", help="send 200 shifted images and check drift")
    args = parser.parse_args()

    with httpx.Client(base_url=args.url, timeout=10) as client:
        if args.bad:
            show("Wrong shape (27 x 28):", client.post("/predict", json={"image": np.zeros((27, 28)).tolist()}))
            show("Raw pixels 0-255 instead of normalized:",
                 client.post("/predict", json={"image": DATA["images"][0].astype(float).tolist()}))
            show("Not an image:", client.post("/predict", json={"image": "hello"}))
            show("Missing field:", client.post("/predict", json={"picture": []}))
            return

        if args.drift:
            for i in range(200):
                raw = np.clip(DATA["images"][i].astype(np.int16) + 40, 0, 255).astype(np.uint8)
                client.post("/predict", json={"image": normalize_raw(raw).tolist()})
            show("GET /drift after 200 brighter images:", client.get("/drift"))
            return

        show("GET /health:", client.get("/health"))
        print("\nPOST /predict with 5 real test images:")
        for i in range(5):
            body = client.post("/predict", json={"image": normalize_raw(DATA["images"][i]).tolist()}).json()
            true = LABELS[int(DATA["labels"][i])]
            mark = "correct" if body["label"] == true else "WRONG"
            print(f"  image {i}: predicted {body['label']:12s} (confidence {body['confidence']:.3f})  "
                  f"true {true:12s} {mark}")


if __name__ == "__main__":
    try:
        main()
    except httpx.ConnectError:
        sys.exit("Cannot reach the server. Start it first in another terminal (and keep it running):\n"
                 "    lab10/.venv/bin/uvicorn app.main:app --app-dir lab10 --port 8000")
