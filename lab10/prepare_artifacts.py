"""
Lab 10 Task 1: select the final model artifact and freeze the data the service needs

Run once, with the Lab 6 environment (it needs torchvision to read
Fashion-MNIST):

    lab06/.venv/bin/python lab10/prepare_artifacts.py

It writes small files that are committed, so the service, its tests and
CI need neither PyTorch nor a dataset download:

    lab10/model/model.onnx        the Lab 8 ONNX pruned int8 model (0.49 MB)
    lab10/model/model_card.json   schema, provenance, SHA256, reference accuracy
    lab10/data/test_1000.npz      the first 1,000 Fashion-MNIST test images (uint8) and labels
    lab10/data/reference.npz      drift reference: features of 5,000 random training images

Fashion-MNIST is MIT-licensed (Zalando Research); the 1,000-image subset
is included for the regression test with that attribution.
"""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from torchvision import datasets

LAB_DIR = Path(__file__).resolve().parent
ROOT = LAB_DIR.parent
SOURCE_MODEL = ROOT / "lab08" / "onnx" / "pruned_structured_50_int8.onnx"
DATA_ROOT = ROOT / "data"
MEAN, STD = 0.2860, 0.3530
LABELS = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
          "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
SEED = 42
REFERENCE_SIZE = 5000


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    (LAB_DIR / "model").mkdir(exist_ok=True)
    (LAB_DIR / "data").mkdir(exist_ok=True)

    target = LAB_DIR / "model" / "model.onnx"
    shutil.copyfile(SOURCE_MODEL, target)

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
        "version": "1.0.0",
        "file": "model.onnx",
        "sha256": sha256(target),
        "size_bytes": target.stat().st_size,
        "source": "Lab 7 TeacherCNN, structured pruning (50% of filters) + 3-epoch fine-tune; "
                  "Lab 8 ONNX export (opset 17) and ONNX Runtime static int8 quantization "
                  "(QDQ, per-channel weights, calibrated on 500 training images)",
        "why_this_artifact": "Lab 8 Task 5 deployment choice for Edge/Mobile: best accuracy-latency-size "
                             "trade-off (0.9265 accuracy, 0.106 ms batch-1 latency, 0.49 MB)",
        "reference_accuracy_full_test_set": 0.9265,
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
