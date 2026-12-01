"""
Lab 08 Task 5: combine compression and quantization, compare all variants

Variants (the seven the lab asks for, plus a few extras):

    PyTorch, float32
        baseline                 Lab 7 teacher
        pruned                   Lab 7 structured pruning, 50% of filters removed
        pruned_global_90         Lab 7 unstructured global pruning, 90% zeros (extra)
        distilled                Lab 7 distilled student
    PyTorch, int8 (qnnpack)
        dynamic_quant            baseline, dynamic int8 (Linear layers)
        static_quant             baseline, static int8 (conv + linear)
        pruned+dynamic_quant     structured-pruned, dynamic int8
        pruned+static_quant      structured-pruned, static int8
        pruned_global_90+static_quant   (extra: zeros + int8, see gzip size)
        distilled+dynamic_quant  distilled student, dynamic int8
        distilled+static_quant   distilled student, static int8
    ONNX Runtime (extra; Task 4 showed it is faster than PyTorch on this CPU)
        onnx_*_fp32              exported float32 model
        onnx_*_int8              ONNX Runtime static int8 (QDQ, per-channel
                                 weights), calibrated on the same 500 images

Static quantization is always calibrated on the same 500 random training
images as Task 3. Latency: batch 1, 1 thread, median of 200 calls.

Usage:
    python lab08/src/variants.py

Outputs:
    lab08/results/variant_comparison.csv
    lab08/results/variants.png
    lab08/onnx/*_int8.onnx                  (git-ignored)
"""

import argparse
import gzip
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ONNX_DIR, RESULTS, calibration_loader, choose_backend, describe, dynamic_quantize,
                    images, lab07, load_model, loaders, single_thread, static_quantize, warm_up)
from export_onnx import export, make_session, onnx_latency

REQUIRED = ["baseline", "pruned", "distilled", "dynamic_quant", "static_quant",
            "pruned+static_quant", "distilled+static_quant"]


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def torch_variants(backend, calibration):
    """name -> (model, runtime label, precision, float32 source model)."""

    base = load_model("baseline")
    pruned = load_model("pruned_structured_50")
    pruned90 = load_model("pruned_global_90")
    distilled = load_model("student_distilled")

    def static(model):
        return static_quantize(model, calibration, backend)

    return {
        "baseline": (base, "float32", base),
        "pruned": (pruned, "float32", pruned),
        "pruned_global_90": (pruned90, "float32", pruned90),
        "distilled": (distilled, "float32", distilled),
        "dynamic_quant": (dynamic_quantize(base), "int8 dynamic", base),
        "static_quant": (static(base), "int8 static", base),
        "pruned+dynamic_quant": (dynamic_quantize(pruned), "int8 dynamic", pruned),
        "pruned+static_quant": (static(pruned), "int8 static", pruned),
        "pruned_global_90+static_quant": (static(pruned90), "int8 static", pruned90),
        "distilled+dynamic_quant": (dynamic_quantize(distilled), "int8 dynamic", distilled),
        "distilled+static_quant": (static(distilled), "int8 static", distilled),
    }


def onnx_int8(fp32_path, int8_path, calibration):
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.batches = iter([{"image": x.numpy()} for x in calibration])

        def get_next(self):
            return next(self.batches, None)

    pre_path = int8_path.with_name(int8_path.stem + "_pre.onnx")
    quant_pre_process(str(fp32_path), str(pre_path))
    quantize_static(str(pre_path), str(int8_path), Reader(), quant_format=QuantFormat.QDQ,
                    per_channel=True, weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)
    pre_path.unlink()


def describe_onnx(name, path, params, test_loader):
    session = make_session(path)
    correct = 0
    for x, y in test_loader:
        correct += int((session.run(["logits"], {"image": x.numpy()})[0].argmax(1) == y.numpy()).sum())
    latency_1, latency_1_p90 = onnx_latency(session, 1)
    latency_128, _ = onnx_latency(session, 128, runs=30)
    data = path.read_bytes()
    row = {
        "variant": name,
        "runtime": "onnxruntime",
        "precision": "int8 static" if name.endswith("int8") else "float32",
        "parameters": params,
        "test_accuracy": correct / len(test_loader.dataset),
        "size_mb": len(data) / 1e6,
        "gzip_size_mb": len(gzip.compress(data, compresslevel=6)) / 1e6,
        "latency_ms_batch1": latency_1,
        "latency_ms_batch1_p90": latency_1_p90,
        "throughput_samples_per_s_batch128": 128 / (latency_128 / 1000),
    }
    print(f"  {name:32s} acc {row['test_accuracy']:.4f}  {row['size_mb']:.3f} MB  "
          f"{latency_1:.3f} ms", flush=True)
    return row


def plot(rows, path):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    colors = {("pytorch", "float32"): "tab:blue", ("pytorch", "int8 dynamic"): "tab:orange",
              ("pytorch", "int8 static"): "tab:red", ("onnxruntime", "float32"): "tab:green",
              ("onnxruntime", "int8 static"): "tab:purple"}

    for ax, key, label in [(axes[0], "latency_ms_batch1", "latency, batch 1, 1 thread (ms, log scale)"),
                           (axes[1], "size_mb", "file size (MB, log scale)")]:
        for (runtime, precision), color in colors.items():
            sub = [r for r in rows if r["runtime"] == runtime and r["precision"] == precision]
            ax.scatter([r[key] for r in sub], [r["test_accuracy"] for r in sub], color=color, s=60,
                       label=f"{runtime}, {precision}", edgecolor="black", linewidth=0.5)
            for r in sub:
                ax.annotate(r["variant"], (r[key], r["test_accuracy"]), fontsize=7,
                            xytext=(4, 3), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("test accuracy")
    axes[0].set_title("Accuracy vs latency")
    axes[1].set_title("Accuracy vs size")
    axes[0].legend(fontsize=8, loc="center left")

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--onnx-dir", type=Path, default=ONNX_DIR)
    parser.add_argument("--fake", action="store_true", help="random data (tests only)")
    args = parser.parse_args()
    single_thread()

    backend = choose_backend()
    train_set, test_loader = loaders(args.fake)
    calibration = list(images(calibration_loader(train_set)))

    rows = []
    variants = torch_variants(backend, calibration)
    warm_up(variants["baseline"][0])
    for name, (model, precision, source) in variants.items():
        rows.append(describe(name, model, test_loader, {
            "runtime": "pytorch", "precision": precision, "backend": backend if "int8" in precision else "",
            "parameters": count_parameters(source), "required_by_lab": name in REQUIRED}))

    args.onnx_dir.mkdir(parents=True, exist_ok=True)
    for name, label in [("baseline", "baseline"), ("pruned_structured_50", "pruned"),
                        ("student_distilled", "distilled")]:
        model = load_model(name)
        fp32_path = args.onnx_dir / f"{name}.onnx"
        if not fp32_path.exists():
            export(model, fp32_path)
        int8_path = args.onnx_dir / f"{name}_int8.onnx"
        onnx_int8(fp32_path, int8_path, calibration)
        params = count_parameters(model)
        for variant, path in [(f"onnx_{label}_fp32", fp32_path), (f"onnx_{label}_int8", int8_path)]:
            rows.append({**describe_onnx(variant, path, params, test_loader), "backend": "CPUExecutionProvider",
                         "required_by_lab": False})

    lab07.write_csv(args.results / "variant_comparison.csv", rows)
    plot(rows, args.results / "variants.png")


if __name__ == "__main__":
    main()
