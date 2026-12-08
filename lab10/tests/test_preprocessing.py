"""Unit tests for input validation and preprocessing."""

import numpy as np
import pytest

from app.preprocessing import (HIGH, LOW, MEAN, STD, InputError, features, input_hash, normalize_raw, softmax,
                               to_image)


def test_normalize_raw_maps_pixel_range_to_schema_range():
    raw = np.array([[0] * 28, [255] * 28] * 14, dtype=np.uint8)
    x = normalize_raw(raw)
    assert x.dtype == np.float32 and x.shape == (28, 28)
    assert x.min() == pytest.approx(LOW, abs=1e-6)
    assert x.max() == pytest.approx(HIGH, abs=1e-6)
    assert LOW == pytest.approx(-MEAN / STD) and HIGH == pytest.approx((1 - MEAN) / STD)


def test_valid_image_passes():
    image = to_image(normalize_raw(np.full((28, 28), 128, np.uint8)).tolist())
    assert image.shape == (28, 28) and image.dtype == np.float32


@pytest.mark.parametrize("bad, message", [
    (np.zeros((27, 28)).tolist(), "shape"),
    (np.zeros((28, 28, 1)).tolist(), "shape"),
    (np.zeros(784).tolist(), "shape"),
    (np.full((28, 28), 3.0).tolist(), "normalized"),
    (np.full((28, 28), -1.0).tolist(), "normalized"),
    (np.full((28, 28), 200.0).tolist(), "normalized"),     # raw pixels sent by mistake
    ([[0.0] * 28] * 27 + [[0.0] * 10], "28x28"),            # ragged rows
    ([["a"] * 28] * 28, "28x28"),
])
def test_invalid_images_raise_clear_errors(bad, message):
    with pytest.raises(InputError, match=message):
        to_image(bad)


def test_nan_and_inf_are_rejected():
    image = np.zeros((28, 28), np.float32)
    image[3, 4] = np.nan
    with pytest.raises(InputError, match="NaN"):
        to_image(image)
    image[3, 4] = np.inf
    with pytest.raises(InputError, match="NaN"):
        to_image(image)


def test_softmax_is_a_probability_distribution():
    p = softmax(np.array([2.0, 1.0, -3.0, 1000.0]))
    assert p.sum() == pytest.approx(1.0) and np.all(p >= 0) and p.argmax() == 3


def test_input_hash_is_stable_and_sensitive():
    a = normalize_raw(np.zeros((28, 28), np.uint8))
    b = a.copy()
    b[0, 0] += 0.01
    assert input_hash(a) == input_hash(a.copy())
    assert input_hash(a) != input_hash(b)
    assert len(input_hash(a)) == 64


def test_features_match_numpy():
    x = normalize_raw(np.arange(784, dtype=np.uint8).reshape(28, 28) % 256)
    f = features(x)
    assert f["input_mean"] == pytest.approx(float(x.mean())) and f["input_std"] == pytest.approx(float(x.std()))
