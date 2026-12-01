"""
Lab 08 Task 4: export to ONNX and check it

For the baseline, the structured-pruned model (50% filters) and both
students:
    1. torch.onnx.export (opset 17, batch dimension dynamic)
    2. onnx.checker.check_model
    3. run the full test set (10,000 images) through PyTorch and ONNX
       Runtime and compare the logits: the largest absolute difference must
       be below 1e-4
    4. compare predicted classes and test accuracy
    5. latency in ONNX Runtime (CPUExecutionProvider, 1 intra-op thread,
       the same settings as the PyTorch numbers: batch 1, median of 200
       calls after 20 warm-up calls)

Usage:
    python lab08/src/export_onnx.py

Outputs:
    lab08/onnx/*.onnx                       (git-ignored)
    lab08/results/onnx_validation.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ONNX_DIR, RESULTS, lab07, load_model, loaders, single_thread, warm_up

MODELS = ["baseline", "pruned_structured_50", "student_plain", "student_distilled"]
OPSET = 17
TOLERANCE = 1e-4


def export(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model.eval(), torch.zeros(1, 1, 28, 28), str(path),
        input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=OPSET,
    )
    onnx.checker.check_model(onnx.load(str(path)))


def make_session(path, threads=lab07.LATENCY_THREADS):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def compare(model, session, test_loader):
    """Max |torch - onnx| over all test logits, and agreement of predictions."""

    max_diff, mean_diff, n = 0.0, 0.0, 0
    torch_correct = onnx_correct = same_prediction = 0
    with torch.no_grad():
        for x, y in test_loader:
            expected = model(x).numpy()
            got = session.run(["logits"], {"image": x.numpy()})[0]
            diff = np.abs(expected - got)
            max_diff = max(max_diff, float(diff.max()))
            mean_diff += float(diff.sum())
            n += diff.size
            torch_pred, onnx_pred = expected.argmax(1), got.argmax(1)
            torch_correct += int((torch_pred == y.numpy()).sum())
            onnx_correct += int((onnx_pred == y.numpy()).sum())
            same_prediction += int((torch_pred == onnx_pred).sum())
    total = len(test_loader.dataset)
    return {
        "max_abs_logit_diff": max_diff,
        "mean_abs_logit_diff": mean_diff / n,
        "within_1e-4": max_diff < TOLERANCE,
        "torch_test_accuracy": torch_correct / total,
        "onnx_test_accuracy": onnx_correct / total,
        "same_prediction_fraction": same_prediction / total,
    }


def onnx_latency(session, batch_size, runs=lab07.RUNS):
    x = np.random.default_rng(0).standard_normal((batch_size, 1, 28, 28)).astype(np.float32)
    return lab07.time_calls(lambda: session.run(["logits"], {"image": x}), runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--onnx-dir", type=Path, default=ONNX_DIR)
    parser.add_argument("--fake", action="store_true", help="random data (tests only)")
    args = parser.parse_args()
    single_thread()

    _, test_loader = loaders(args.fake)
    rows = []
    for i, name in enumerate(MODELS):
        model = load_model(name)
        if i == 0:
            warm_up(model)
        path = args.onnx_dir / f"{name}.onnx"
        export(model, path)
        session = make_session(path)
        if i == 0:
            onnx_latency(session, 1)  # discarded warm-up

        torch_1, _ = lab07.measure_latency(model, batch_size=1)
        torch_128, _ = lab07.measure_latency(model, batch_size=128, runs=30)
        ort_1, ort_1_p90 = onnx_latency(session, 1)
        ort_128, _ = onnx_latency(session, 128, runs=30)

        row = {
            "model": name,
            "opset": OPSET,
            "onnx_file_mb": path.stat().st_size / 1e6,
            **compare(model, session, test_loader),
            "torch_latency_ms_batch1": torch_1,
            "onnx_latency_ms_batch1": ort_1,
            "onnx_latency_ms_batch1_p90": ort_1_p90,
            "torch_throughput_batch128": 128 / (torch_128 / 1000),
            "onnx_throughput_batch128": 128 / (ort_128 / 1000),
            "onnxruntime_version": ort.__version__,
        }
        rows.append(row)
        print(f"  {name:22s} max diff {row['max_abs_logit_diff']:.2e}  "
              f"torch {torch_1:.3f} ms  onnx {ort_1:.3f} ms", flush=True)

    lab07.write_csv(args.results / "onnx_validation.csv", rows)


if __name__ == "__main__":
    main()
