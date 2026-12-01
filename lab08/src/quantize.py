"""
Lab 08 Tasks 2 and 3: post-training dynamic and static quantization

Task 2: dynamic quantization (int8 weights for every nn.Linear,
activations quantized per batch at run time).
Task 3: static quantization (int8 weights and activations for conv and
linear layers), calibrated on 500 random training images.

Both use the qnnpack backend (ARM / Apple Silicon); see common.py.

Calibration study (Task 3): the same static quantization calibrated on
different data, to show why the calibration set must look like real
inputs:
    real_500_seed_*   500 random training images, 3 different random draws
    real_50           only 50 random training images
    one_class_500     500 training images of a single class (Bag)
    noise_500         500 images of Gaussian noise
    blank_500         500 all-background images (pixel value 0 before normalising)

Usage:
    python lab08/src/quantize.py

Outputs:
    lab08/results/ptq_comparison.csv
    lab08/results/calibration_study.csv
"""

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (RESULTS, calibration_loader, choose_backend, describe, dynamic_quantize, images,
                    lab07, load_model, loaders, single_thread, static_quantize, warm_up)

BAG_CLASS = 8


def count_quantized_layers(model):
    names = [type(m).__name__ for m in model.modules()]
    return {
        "quantized_linear_layers": sum(n in ("Linear", "LinearReLU") and "quantized" in str(type(m))
                                       for n, m in zip(names, model.modules())),
        "quantized_conv_layers": sum("quantized" in str(type(m)) and "Conv" in n
                                     for n, m in zip(names, model.modules())),
    }


def input_qparams(model):
    """Scale and zero-point chosen for the network input (static models only)."""

    scale = getattr(model, "conv1_input_scale_0", None)
    zero_point = getattr(model, "conv1_input_zero_point_0", None)
    if scale is None:
        return {}
    scale, zero_point = float(scale), int(zero_point)
    return {"input_scale": scale, "input_zero_point": zero_point,
            "input_range_min": (0 - zero_point) * scale, "input_range_max": (255 - zero_point) * scale}


def calibration_sets(train_set, size=500):
    """name -> list of image batches."""

    sets = {}
    for seed in [42, 1, 2]:
        sets[f"real_500_seed_{seed}"] = list(images(calibration_loader(train_set, size, seed)))
    sets["real_50"] = list(images(calibration_loader(train_set, 50)))

    targets = torch.as_tensor([train_set.dataset.targets[i] for i in train_set.indices]) \
        if hasattr(train_set.dataset, "targets") else None
    if targets is not None:
        bag = torch.nonzero(targets == BAG_CLASS).flatten()[:size].tolist()
        sets["one_class_500"] = list(images(DataLoader(Subset(train_set, bag), batch_size=100)))

    generator = torch.Generator().manual_seed(0)
    sets["noise_500"] = [torch.randn(100, 1, 28, 28, generator=generator) for _ in range(size // 100)]
    blank = (0 - lab07.MEAN) / lab07.STD
    sets["blank_500"] = [torch.full((100, 1, 28, 28), blank) for _ in range(size // 100)]
    return sets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--fake", action="store_true", help="random data (tests only)")
    args = parser.parse_args()
    single_thread()

    backend = choose_backend()
    print(f"quantized backend: {backend}")
    baseline = load_model("baseline")
    train_set, test_loader = loaders(args.fake)
    warm_up(baseline)

    # ---- Tasks 2 and 3 ----
    rows = [describe("float32", baseline, test_loader, {"backend": "none (float32)"})]
    dynamic = dynamic_quantize(baseline)
    rows.append(describe("dynamic_int8", dynamic, test_loader,
                         {"backend": backend, **count_quantized_layers(dynamic)}))
    static = static_quantize(baseline, images(calibration_loader(train_set)), backend)
    rows.append(describe("static_int8_calib_500_real", static, test_loader,
                         {"backend": backend, **count_quantized_layers(static), **input_qparams(static)}))
    lab07.write_csv(args.results / "ptq_comparison.csv", rows)

    # ---- Task 3 calibration study ----
    base_acc = rows[0]["test_accuracy"]
    study = []
    for name, batches in calibration_sets(train_set).items():
        model = static_quantize(baseline, batches, backend)
        acc = lab07.evaluate(model, test_loader)["accuracy"]
        study.append({"calibration_set": name, "images": sum(len(b) for b in batches),
                      "test_accuracy": acc, "accuracy_drop_vs_float32": base_acc - acc,
                      **input_qparams(model)})
        print(f"  calibration {name:20s} acc {acc:.4f}", flush=True)
    lab07.write_csv(args.results / "calibration_study.csv", study)


if __name__ == "__main__":
    main()
