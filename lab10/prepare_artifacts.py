"""
Lab 10 Task 1: select the final model artifact and freeze the data the service needs

Run once, with the Lab 6 environment (it needs torchvision to read
Fashion-MNIST):

    lab06/.venv/bin/python lab10/prepare_artifacts.py

It writes small files that are committed, so the service, its tests and
CI need neither PyTorch nor a dataset download:

    lab10/model/model.onnx        the Lab 8 pruned model, int8, re-quantized with
                                  reduce_range=True so it is portable (see below)
    lab10/model/model_card.json   schema, provenance, SHA256, reference accuracy
    lab10/data/test_1000.npz      the first 1,000 Fashion-MNIST test images (uint8) and labels
    lab10/data/reference.npz      drift reference: features of 5,000 random training images

Why re-quantize instead of copying Lab 8's int8 file: CI showed that the Lab 8
int8 model scores 0.9340 on the 1,000 images on an ARM Mac but only 0.8930 on
GitHub's x86 runner. On x86 CPUs with AVX2, ONNX Runtime's uint8 x int8 kernel
(VPMADDUBSW) can saturate; the documented fix is reduce_range=True (7-bit
weights). Everything else is the same as Lab 8: same float32 ONNX model, QDQ
format, per-channel int8 weights, uint8 activations, the same 500 calibration
images (training split, seed 42).

Fashion-MNIST is MIT-licensed (Zalando Research); the 1,000-image subset
is included for the regression test with that attribution.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from torchvision import datasets

LAB_DIR = Path(__file__).resolve().parent
ROOT = LAB_DIR.parent
SOURCE_FP32 = ROOT / "lab08" / "onnx" / "pruned_structured_50.onnx"
DATA_ROOT = ROOT / "data"
MEAN, STD = 0.2860, 0.3530
LABELS = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
          "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
SEED = 42
REFERENCE_SIZE = 5000


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantize_portable(target):
    import sys

    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    sys.path.insert(0, str(ROOT / "lab08" / "src"))
    from common import calibration_loader, images, loaders  # Lab 8: same 500 calibration images

    train_set, _ = loaders()
    batches = [x.numpy() for x in images(calibration_loader(train_set))]

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"image": b} for b in batches])

        def get_next(self):
            return next(self.it, None)

    pre = target.with_name("pre.onnx")
    quant_pre_process(str(SOURCE_FP32), str(pre))
    quantize_static(str(pre), str(target), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    reduce_range=True, weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)
    pre.unlink()


def full_test_accuracy(path):
    import onnxruntime as ort

    test = datasets.FashionMNIST(DATA_ROOT, train=False, download=True)
    x = ((test.data.numpy().astype(np.float32) / 255.0 - MEAN) / STD).reshape(-1, 1, 28, 28)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    preds = np.concatenate([session.run(["logits"], {"image": x[i:i + 1000]})[0].argmax(1)
                            for i in range(0, len(x), 1000)])
    return float((preds == test.targets.numpy()).mean())


def main():
    (LAB_DIR / "model").mkdir(exist_ok=True)
    (LAB_DIR / "data").mkdir(exist_ok=True)

    target = LAB_DIR / "model" / "model.onnx"
    quantize_portable(target)

    test = datasets.FashionMNIST(DATA_ROOT, train=False, download=True)
    images = test.data[:1000].numpy().astype(np.uint8)
    labels = test.targets[:1000].numpy().astype(np.int64)
    np.savez_compressed(LAB_DIR / "data" / "test_1000.npz", images=images, labels=labels)

    train = datasets.FashionMNIST(DATA_ROOT, train=True, download=True)
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(train.data), size=REFERENCE_SIZE, replace=False)
    normalized = (train.data[idx].numpy().astype(np.float32) / 255.0 - MEAN) / STD
    np.savez_compressed(LAB_DIR / "data" / "reference.npz",
                        mean=normalized.reshape(REFERENCE_SIZE, -1).mean(axis=1),
                        std=normalized.reshape(REFERENCE_SIZE, -1).std(axis=1),
                        indices=idx)

    card = {
        "name": "fashion-mnist-cnn-pruned50-int8",
        "version": "1.1.0",
        "file": "model.onnx",
        "sha256": sha256(target),
        "size_bytes": target.stat().st_size,
        "source": "Lab 7 TeacherCNN, structured pruning (50% of filters) + 3-epoch fine-tune; "
                  "Lab 8 ONNX export (opset 17); ONNX Runtime static int8 quantization "
                  "(QDQ, per-channel int8 weights, uint8 activations, reduce_range=True, "
                  "calibrated on the Lab 8 500 training images)",
        "why_this_artifact": "Lab 8 Task 5 deployment choice for Edge/Mobile: best accuracy-latency-size "
                             "trade-off (0.9265 accuracy, 0.106 ms batch-1 latency, 0.49 MB). "
                             "Re-quantized with reduce_range=True after CI showed the Lab 8 int8 file "
                             "lost 4 points of accuracy on x86 (AVX2 saturation)",
        "lab8_reference_accuracy": 0.9265,
        "accuracy_full_test_set_arm64": full_test_accuracy(target),
        "regression_threshold": round(0.9265 - 0.02, 4),
        "input_schema": {"name": "image", "shape": [28, 28], "dtype": "float32",
                         "description": "one grayscale image, pixels scaled to [0, 1] then normalized "
                                        "as (x - mean) / std",
                         "mean": MEAN, "std": STD,
                         "allowed_range": [(0 - MEAN) / STD, (1 - MEAN) / STD]},
        "output_schema": {"probabilities": "10 floats, softmax of the logits, sum to 1",
                          "labels": LABELS},
        "onnx_input_name": "image", "onnx_input_shape": ["batch", 1, 28, 28], "onnx_output_name": "logits",
        "data_files": {"test_1000.npz": sha256(LAB_DIR / "data" / "test_1000.npz"),
                       "reference.npz": sha256(LAB_DIR / "data" / "reference.npz")},
    }
    (LAB_DIR / "model" / "model_card.json").write_text(json.dumps(card, indent=2))
    print(json.dumps({k: card[k] for k in ["sha256", "size_bytes", "regression_threshold"]}, indent=2))


if __name__ == "__main__":
    main()
