"""Lab 08 tests. They use random models and data, so they do not need the Lab 7 checkpoints."""

import platform
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from common import (StudentCNN, calibration_loader, choose_backend, dynamic_quantize, images, lab07,
                    loaders, static_quantize)
from export_onnx import compare, export, make_session
from manual_quant import error_stats, quantize_symmetric


def student(seed=0):
    torch.manual_seed(seed)
    return StudentCNN().eval()


# ---------- Task 1: manual quantization ----------

@pytest.mark.parametrize("bits,qmax", [(8, 127), (4, 7), (2, 1)])
def test_symmetric_range_and_max_value(bits, qmax):
    w = torch.randn(16, 8, 3, 3)
    q, scale, _ = quantize_symmetric(w, bits, per_channel=False)
    assert scale.item() == pytest.approx(w.abs().max().item() / qmax)
    assert q.min() >= -qmax and q.max() <= qmax
    assert q.abs().max().item() == qmax


def test_reconstruction_error_is_at_most_half_a_step():
    w = torch.randn(32, 64)
    _, scale, w_hat = quantize_symmetric(w, 8, per_channel=False)
    assert (w - w_hat).abs().max() <= scale / 2 + 1e-7


def test_zero_point_is_zero():
    w = torch.randn(10, 10)
    q, scale, _ = quantize_symmetric(w, 8, per_channel=False)
    assert torch.equal(quantize_symmetric(torch.zeros(10, 10) + 0.0, 8, False)[0], torch.zeros(10, 10, dtype=torch.int8))
    assert torch.equal(q[w.abs() < scale / 2], torch.zeros_like(q[w.abs() < scale / 2]))


def test_two_bit_is_ternary():
    q, _, _ = quantize_symmetric(torch.randn(100, 100), 2, per_channel=False)
    assert set(torch.unique(q).tolist()) <= {-1, 0, 1}


def test_error_grows_as_bits_shrink():
    w = torch.randn(64, 128)
    mse = [error_stats(w, quantize_symmetric(w, b, False)[2])["mse"] for b in [8, 4, 2]]
    assert mse[0] < mse[1] < mse[2]


def test_per_channel_has_one_scale_per_output_channel():
    w = torch.randn(12, 4, 3, 3)
    _, scale, _ = quantize_symmetric(w, 8, per_channel=True)
    assert scale.shape == (12, 1, 1, 1)
    expected = w.abs().reshape(12, -1).max(dim=1).values / 127
    assert torch.allclose(scale.flatten(), expected)


def test_per_channel_beats_per_tensor_when_channel_ranges_differ():
    torch.manual_seed(0)
    w = torch.randn(8, 100) * torch.logspace(-2, 0, 8).reshape(8, 1)
    per_tensor = error_stats(w, quantize_symmetric(w, 4, False)[2])["mse"]
    per_channel = error_stats(w, quantize_symmetric(w, 4, True)[2])["mse"]
    assert per_channel < per_tensor


def test_all_zero_channel_does_not_divide_by_zero():
    w = torch.randn(4, 10)
    w[2] = 0
    _, _, w_hat = quantize_symmetric(w, 8, per_channel=True)
    assert torch.isfinite(w_hat).all()
    assert torch.equal(w_hat[2], torch.zeros(10))


# ---------- Tasks 2 and 3: PyTorch quantization ----------

def test_backend_matches_cpu():
    backend = choose_backend()
    expected = "qnnpack" if platform.machine().lower() in ("arm64", "aarch64") else "fbgemm"
    assert backend == expected
    assert torch.backends.quantized.engine == expected


def test_dynamic_quantization_replaces_only_linear_layers():
    choose_backend()
    q = dynamic_quantize(student())
    kinds = [type(m) for m in q.modules()]
    assert torch.ao.nn.quantized.dynamic.Linear in kinds
    assert nn.Conv2d in kinds
    x = torch.randn(4, 1, 28, 28)
    assert torch.allclose(q(x), student()(x), atol=0.1)


def test_dynamic_quantization_does_not_change_original():
    model = student()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    dynamic_quantize(model)
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k])


def test_static_quantization_is_close_and_smaller():
    backend = choose_backend()
    model = student()
    calibration = [torch.randn(50, 1, 28, 28) for _ in range(4)]
    q = static_quantize(model, calibration, backend)
    x = torch.randn(8, 1, 28, 28)
    assert (q(x) - model(x)).abs().max() < 0.5
    assert lab07.dense_size_bytes(q) < 0.4 * lab07.dense_size_bytes(model)


def test_calibration_loader_is_500_fixed_random_images():
    train_set, _ = loaders(fake=True)
    first = calibration_loader(train_set, size=50)
    second = calibration_loader(train_set, size=50)
    a = torch.cat(list(images(first)))
    b = torch.cat(list(images(second)))
    assert len(a) == 50
    assert torch.equal(a, b)
    assert calibration_loader(train_set, size=50, seed=1).dataset.indices != first.dataset.indices


# ---------- Task 4: ONNX ----------

def test_onnx_export_matches_within_tolerance(tmp_path):
    model = student()
    path = tmp_path / "student.onnx"
    export(model, path)
    session = make_session(path)
    _, test_loader = loaders(fake=True)
    result = compare(model, session, test_loader)
    assert result["max_abs_logit_diff"] < 1e-4
    assert result["within_1e-4"]
    assert result["same_prediction_fraction"] == 1.0


def test_onnx_has_dynamic_batch(tmp_path):
    path = tmp_path / "student.onnx"
    export(student(), path)
    session = make_session(path)
    out = session.run(["logits"], {"image": np.zeros((3, 1, 28, 28), dtype=np.float32)})[0]
    assert out.shape == (3, 10)


def test_onnx_int8_is_smaller(tmp_path):
    from variants import onnx_int8

    fp32 = tmp_path / "student.onnx"
    int8 = tmp_path / "student_int8.onnx"
    export(student(), fp32)
    onnx_int8(fp32, int8, [torch.randn(50, 1, 28, 28) for _ in range(2)])
    assert int8.stat().st_size < 0.4 * fp32.stat().st_size
    out = make_session(int8).run(["logits"], {"image": np.zeros((2, 1, 28, 28), dtype=np.float32)})[0]
    assert out.shape == (2, 10)
