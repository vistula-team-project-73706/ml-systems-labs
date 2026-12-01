"""
Lab 08 Task 1: quantize one weight tensor by hand

Symmetric quantization with zero-point 0:

    qmax  = 2^(bits - 1) - 1          127 for 8-bit, 7 for 4-bit, 1 for 2-bit
    scale = max(|W|) / qmax
    q     = clamp(round(W / scale), -qmax, qmax)     (the stored integers)
    W_hat = q * scale                                (reconstruction)

Per-tensor: one scale for the whole tensor.
Per-channel: one scale for each output channel (row), from that channel's
own max(|W|).

The main tensor is conv3.weight of the Lab 7 baseline (128 x 64 x 3 x 3,
73,728 weights). fc1.weight (144 x 6,272) is done too, for comparison.
For each case the quantized tensor is also put back into the model and
test accuracy is measured, with all other layers left in float32.

Usage:
    python lab08/src/manual_quant.py

Outputs:
    lab08/results/manual_quant.csv
    lab08/results/manual_quant.png
"""

import argparse
import copy
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, lab07, load_model, loaders

BITS = [8, 4, 2]
TENSORS = ["conv3.weight", "fc1.weight"]


def quantize_symmetric(w, bits, per_channel):
    """Return (q, scale, w_hat). q holds integers in [-qmax, qmax]."""

    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        max_abs = w.abs().reshape(w.shape[0], -1).max(dim=1).values
        scale = (max_abs / qmax).reshape(-1, *([1] * (w.dim() - 1)))
    else:
        scale = w.abs().max() / qmax
    scale = torch.clamp(scale, min=torch.finfo(w.dtype).tiny)  # an all-zero channel
    q = torch.clamp(torch.round(w / scale), -qmax, qmax)
    return q.to(torch.int8), scale, q * scale


def error_stats(w, w_hat):
    err = w - w_hat
    mse = err.pow(2).mean().item()
    signal = w.pow(2).mean().item()
    return {
        "mse": mse,
        "max_abs_error": err.abs().max().item(),
        "sqnr_db": 10 * math.log10(signal / mse) if mse > 0 else float("inf"),
    }


def run(model, test_loader, tensors=TENSORS, bits_list=BITS):
    rows = []
    base_acc = lab07.evaluate(model, test_loader)["accuracy"]
    state = model.state_dict()

    for tensor_name in tensors:
        w = state[tensor_name]
        for bits in bits_list:
            for per_channel in [False, True]:
                q, scale, w_hat = quantize_symmetric(w, bits, per_channel)
                quantized_model = copy.deepcopy(model)
                quantized_model.load_state_dict({**state, tensor_name: w_hat})
                acc = lab07.evaluate(quantized_model, test_loader)["accuracy"]
                rows.append({
                    "tensor": tensor_name,
                    "shape": "x".join(str(s) for s in w.shape),
                    "bits": bits,
                    "scaling": "per-channel" if per_channel else "per-tensor",
                    "qmax": 2 ** (bits - 1) - 1,
                    "scale_min": scale.min().item(),
                    "scale_max": scale.max().item(),
                    **error_stats(w, w_hat),
                    "fraction_rounded_to_zero": (q == 0).float().mean().item(),
                    "distinct_levels_used": torch.unique(q).numel(),
                    "storage_bits_per_weight": bits,
                    "test_accuracy_float_model": base_acc,
                    "test_accuracy_this_tensor_quantized": acc,
                })
                print(f"  {tensor_name} {bits}-bit {rows[-1]['scaling']:11s} "
                      f"MSE {rows[-1]['mse']:.3e}  SQNR {rows[-1]['sqnr_db']:.1f} dB  acc {acc:.4f}",
                      flush=True)
    return rows


def plot(rows, model, path):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))

    ax = axes[0]
    for tensor_name, marker in zip(TENSORS, ["o", "s"]):
        for scaling, style in [("per-tensor", "-"), ("per-channel", "--")]:
            sub = [r for r in rows if r["tensor"] == tensor_name and r["scaling"] == scaling]
            ax.plot([r["bits"] for r in sub], [r["mse"] for r in sub], marker + style,
                    label=f"{tensor_name}, {scaling}")
    ax.set_yscale("log")
    ax.set_xticks(BITS)
    ax.set_xlabel("bits")
    ax.set_ylabel("MSE (log scale)")
    ax.set_title("Reconstruction error")
    ax.legend(fontsize=8)

    ax = axes[1]
    for tensor_name, marker in zip(TENSORS, ["o", "s"]):
        for scaling, style in [("per-tensor", "-"), ("per-channel", "--")]:
            sub = [r for r in rows if r["tensor"] == tensor_name and r["scaling"] == scaling]
            ax.plot([r["bits"] for r in sub], [r["test_accuracy_this_tensor_quantized"] for r in sub],
                    marker + style, label=f"{tensor_name}, {scaling}")
    ax.axhline(rows[0]["test_accuracy_float_model"], color="grey", linestyle=":", label="float32 model")
    ax.set_xticks(BITS)
    ax.set_xlabel("bits")
    ax.set_ylabel("test accuracy")
    ax.set_title("Accuracy with only this tensor quantized")
    ax.legend(fontsize=8)

    ax = axes[2]
    w = model.state_dict()["conv3.weight"].flatten()
    ax.hist(w.numpy(), bins=200, color="tab:blue", alpha=0.7)
    for bits, color in [(4, "tab:orange"), (2, "tab:red")]:
        qmax = 2 ** (bits - 1) - 1
        scale = w.abs().max().item() / qmax
        for level in range(-qmax, qmax + 1):
            ax.axvline(level * scale, color=color, linewidth=0.8,
                       label=f"{bits}-bit per-tensor levels" if level == -qmax else None)
    ax.set_yscale("log")
    ax.set_xlabel("weight value")
    ax.set_title("conv3.weight distribution and quantization levels")
    ax.legend(fontsize=8)

    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()

    model = load_model("baseline")
    _, test_loader = loaders()
    rows = run(model, test_loader)
    lab07.write_csv(args.results / "manual_quant.csv", rows)
    plot(rows, model, args.results / "manual_quant.png")


if __name__ == "__main__":
    main()
