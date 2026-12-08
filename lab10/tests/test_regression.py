"""Regression test: the served model must keep its accuracy.

Threshold = Lab 8 accuracy of this artifact (0.9265 on the full test set)
minus 0.02 = 0.9065, on a fixed set of 1,000 test images (data/test_1000.npz).
It runs the same ONNX model and preprocessing as the service.
"""

from pathlib import Path

import numpy as np

from app.main import load_model
from app.preprocessing import CARD, normalize_raw

THRESHOLD = CARD["regression_threshold"]


def test_threshold_is_lab8_accuracy_minus_002():
    assert THRESHOLD == round(CARD["reference_accuracy_full_test_set"] - 0.02, 4) == 0.9065


def test_accuracy_on_fixed_1000_images():
    data = np.load(Path(__file__).resolve().parents[1] / "data" / "test_1000.npz")
    images, labels = data["images"], data["labels"]
    assert len(images) == 1000
    session = load_model()
    x = normalize_raw(images).reshape(-1, 1, 28, 28)
    predictions = session.run(["logits"], {"image": x})[0].argmax(axis=1)
    accuracy = float((predictions == labels).mean())
    print(f"accuracy on fixed 1000 images: {accuracy:.4f} (threshold {THRESHOLD})")
    assert accuracy >= THRESHOLD, f"accuracy {accuracy:.4f} < threshold {THRESHOLD}"
