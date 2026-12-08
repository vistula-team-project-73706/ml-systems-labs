"""
Input schema, validation and preprocessing (Task 1 and Task 2).

Input schema: one 28 x 28 grayscale image, float32, already normalized the
way the model was trained: pixels scaled to [0, 1], then (x - mean) / std.
So every valid value lies in [(0 - mean) / std, (1 - mean) / std]
= [-0.810, 2.023]. The constants come from model_card.json, the single
place the serving side reads them from.

Output schema: 10 class probabilities (softmax), summing to 1.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parents[1] / "model"
CARD = json.loads((MODEL_DIR / "model_card.json").read_text())

MEAN = CARD["input_schema"]["mean"]
STD = CARD["input_schema"]["std"]
LOW, HIGH = CARD["input_schema"]["allowed_range"]
TOLERANCE = 1e-3          # float rounding on the client side
SHAPE = (28, 28)
LABELS = CARD["output_schema"]["labels"]


class InputError(ValueError):
    """A request whose image does not match the input schema (answered with 400)."""


def to_image(values):
    """Turn the JSON `image` field into a validated float32 (28, 28) array."""

    try:
        array = np.asarray(values, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise InputError(f"image must be a 28x28 array of numbers: {error}") from None
    validate(array)
    return array


def validate(array):
    if array.shape != SHAPE:
        raise InputError(f"image must have shape [28, 28], got {list(array.shape)}")
    if not np.all(np.isfinite(array)):
        raise InputError("image contains NaN or infinite values")
    lo, hi = float(array.min()), float(array.max())
    if lo < LOW - TOLERANCE or hi > HIGH + TOLERANCE:
        raise InputError(
            f"pixel values must be normalized: expected range [{LOW:.4f}, {HIGH:.4f}] "
            f"((x/255 - {MEAN}) / {STD}), got [{lo:.4f}, {hi:.4f}]")


def normalize_raw(raw):
    """Client-side helper: uint8 pixels [0, 255] -> the model's normalized float32 input."""

    raw = np.asarray(raw)
    if raw.shape[-2:] != SHAPE:
        raise InputError(f"raw image must end in shape (28, 28), got {raw.shape}")
    return ((raw.astype(np.float32) / 255.0 - MEAN) / STD).astype(np.float32)


def softmax(logits):
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def input_hash(array):
    """SHA256 of the float32 bytes: identifies a request input without storing it."""

    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float32).tobytes()).hexdigest()


def features(array):
    """Summary features logged for drift monitoring (same as the training reference)."""

    return {"input_mean": float(array.mean()), "input_std": float(array.std())}
