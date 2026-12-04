"""
Lab 09 Task 5: roofline-style experiment

1. Square float32 matrix multiplication, n in [128, 256, 512, 1024, 2048]:
       achieved FLOP/s = 2 n^3 / time
       arithmetic intensity (ideal) = 2 n^3 FLOP / (3 n^2 x 4 bytes) = n / 6 FLOP/byte
2. Element-wise add c = a + b of float32 vectors, N from 2^12 to 2^26:
       achieved bandwidth = 3 x 4 x N / time      (read a, read b, write c)
       arithmetic intensity = N FLOP / 12 N bytes = 1/12 FLOP/byte
3. The two CNN workloads from Tasks 2 and 3 (batch 1 and batch 128), placed
   with an estimated intensity.

Each workload runs on 1 thread and on max threads, in fresh processes.
Peaks (protocol section 9):
    memory: 200 GB/s, Apple's published M1 Pro bandwidth
    compute: derived NEON float32 peak (Apple publishes none):
             3.228 GHz x 32 FLOP/cycle = 103 GFLOP/s per performance core,
             686 GFLOP/s for 6 performance + 2 efficiency cores
PyTorch's matmul on this machine uses Apple Accelerate, which can use the
undocumented AMX matrix units, so the measured matmul ceiling is also shown.

Usage:
    python lab09/src/roofline.py

Outputs:
    lab09/results/roofline_matmul.csv
    lab09/results/roofline_add.csv
    lab09/results/roofline_classification.csv
    lab09/results/roofline.png
"""

import csv
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (MAX_THREADS, PUBLISHED_BANDWIDTH_GBS, base_parser, check_conditions, derived_peak_gflops,
                    run_worker, write_csv)

MATMUL_SIZES = [128, 256, 512, 1024, 2048]
ADD_SIZES = [2 ** k for k in range(12, 27, 2)]       # 4,096 ... 67,108,864 floats
CNN_FLOP_PER_IMAGE = 2 * 8_355_744                   # Lab 7: 8,355,744 MACs
CNN_WEIGHT_BYTES = 997_434 * 4
CNN_ACTIVATION_BYTES_PER_IMAGE = 4 * (28 * 28 + 32 * 28 * 28 + 32 * 14 * 14 + 64 * 14 * 14
                                      + 64 * 7 * 7 + 128 * 7 * 7 + 144 + 10)


def median_seconds(result):
    return statistics.median(result["measured_seconds"])


def cnn_points(results_dir):
    """(label, intensity, achieved GFLOP/s) for the CNN at batch 1 and 128, if measured."""

    points = []
    path = results_dir / "throughput.csv"
    if not path.exists():
        return points
    rows = {int(r["batch"]): r for r in csv.DictReader(open(path))}
    for batch in [1, 128]:
        if batch in rows:
            seconds = float(rows[batch]["batch_latency_median_ms"]) / 1000
            flops = batch * CNN_FLOP_PER_IMAGE
            traffic = CNN_WEIGHT_BYTES + batch * CNN_ACTIVATION_BYTES_PER_IMAGE
            points.append((f"CNN batch {batch}", flops / traffic, flops / seconds / 1e9))
    return points


def classify(intensity, ridge):
    return "compute-bound" if intensity > ridge else "memory-bound"


def main():
    args = base_parser(__doc__).parse_args()
    check_conditions("roofline.py", args.results, args.allow_battery)
    sizes = [128, 256] if args.quick else MATMUL_SIZES
    add_sizes = [2 ** 12, 2 ** 16] if args.quick else ADD_SIZES
    reps = 10 if args.quick else 100
    thread_settings = [1, MAX_THREADS]

    matmul_rows, add_rows = [], []
    for threads in thread_settings:
        for n in sizes:
            s = median_seconds(run_worker({"mode": "matmul", "n": n, "threads": threads, "reps": reps}))
            matmul_rows.append({"threads": threads, "n": n, "median_ms": s * 1000,
                                "achieved_gflops": 2 * n ** 3 / s / 1e9, "intensity_flop_per_byte": n / 6,
                                "derived_neon_peak_gflops": derived_peak_gflops(threads)})
            print(f"matmul n={n:5d} threads={threads}: {matmul_rows[-1]['achieved_gflops']:8.1f} GFLOP/s", flush=True)
        for n in add_sizes:
            s = median_seconds(run_worker({"mode": "add", "n": n, "threads": threads, "reps": reps}))
            add_rows.append({"threads": threads, "N": n, "working_set_mb": 12 * n / 1e6, "median_ms": s * 1000,
                             "achieved_gb_per_s": 12 * n / s / 1e9, "achieved_gflops": n / s / 1e9,
                             "intensity_flop_per_byte": 1 / 12})
            print(f"add N={n:9d} threads={threads}: {add_rows[-1]['achieved_gb_per_s']:7.1f} GB/s "
                  f"(working set {add_rows[-1]['working_set_mb']:.1f} MB)", flush=True)
    write_csv(args.results / "roofline_matmul.csv", matmul_rows)
    write_csv(args.results / "roofline_add.csv", add_rows)

    # Ceilings and ridge points
    neon_peak = derived_peak_gflops(MAX_THREADS)
    measured_matmul_peak = max(r["achieved_gflops"] for r in matmul_rows)
    dram_add = [r["achieved_gb_per_s"] for r in add_rows if r["working_set_mb"] > 100]
    measured_dram_bw = max(dram_add) if dram_add else max(r["achieved_gb_per_s"] for r in add_rows)
    ridge_neon = neon_peak / PUBLISHED_BANDWIDTH_GBS
    ridge_measured = measured_matmul_peak / PUBLISHED_BANDWIDTH_GBS

    classification = []
    for r in matmul_rows:
        if r["threads"] == MAX_THREADS:
            classification.append({"workload": f"matmul n={r['n']}", "threads": r["threads"],
                                   "intensity_flop_per_byte": r["intensity_flop_per_byte"],
                                   "achieved": f"{r['achieved_gflops']:.1f} GFLOP/s",
                                   "class_vs_neon_ridge": classify(r["intensity_flop_per_byte"], ridge_neon),
                                   "class_vs_measured_ridge": classify(r["intensity_flop_per_byte"], ridge_measured)})
    big_add = max((r for r in add_rows if r["threads"] == MAX_THREADS), key=lambda r: r["N"])
    classification.append({"workload": f"add N={big_add['N']}", "threads": MAX_THREADS,
                           "intensity_flop_per_byte": 1 / 12,
                           "achieved": f"{big_add['achieved_gb_per_s']:.1f} GB/s",
                           "class_vs_neon_ridge": classify(1 / 12, ridge_neon),
                           "class_vs_measured_ridge": classify(1 / 12, ridge_measured)})
    for label, intensity, gflops in cnn_points(args.results):
        classification.append({"workload": label + " (1 thread)", "threads": 1,
                               "intensity_flop_per_byte": intensity, "achieved": f"{gflops:.1f} GFLOP/s",
                               "class_vs_neon_ridge": classify(intensity, ridge_neon),
                               "class_vs_measured_ridge": classify(intensity, ridge_measured)})
    for row in classification:
        row["ridge_neon"] = ridge_neon
        row["ridge_measured"] = ridge_measured
    write_csv(args.results / "roofline_classification.csv", classification)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6.5))
    x = np.logspace(-2, 3, 200)
    ax.plot(x, np.minimum(neon_peak, PUBLISHED_BANDWIDTH_GBS * x), "k-", linewidth=2,
            label=f"roofline: 200 GB/s published, {neon_peak:.0f} GFLOP/s derived NEON peak")
    ax.plot(x, np.minimum(measured_matmul_peak, PUBLISHED_BANDWIDTH_GBS * x), "k:", linewidth=1.5,
            label=f"measured matmul ceiling {measured_matmul_peak:.0f} GFLOP/s (Accelerate / AMX)")
    ax.axhline(derived_peak_gflops(1), color="grey", linestyle="--", linewidth=1,
               label=f"derived NEON peak, 1 core: {derived_peak_gflops(1):.0f} GFLOP/s")
    ax.plot(x, measured_dram_bw * x, color="tab:green", linestyle="--", linewidth=1,
            label=f"measured add bandwidth (DRAM-size arrays): {measured_dram_bw:.0f} GB/s")
    for threads, marker in [(1, "o"), (MAX_THREADS, "s")]:
        sub = [r for r in matmul_rows if r["threads"] == threads]
        ax.scatter([r["intensity_flop_per_byte"] for r in sub], [r["achieved_gflops"] for r in sub],
                   marker=marker, color="tab:blue", s=60, zorder=5, label=f"matmul, {threads} thread(s)")
        for r in sub:
            ax.annotate(f"n={r['n']}", (r["intensity_flop_per_byte"], r["achieved_gflops"]), fontsize=7,
                        xytext=(4, -10 if threads == 1 else 4), textcoords="offset points")
        sub = [r for r in add_rows if r["threads"] == threads]
        ax.scatter([1 / 12] * len(sub), [r["achieved_gflops"] for r in sub], marker=marker, color="tab:red",
                   s=40, zorder=5, alpha=0.7, label=f"add (all N), {threads} thread(s)")
    for label, intensity, gflops in cnn_points(args.results):
        ax.scatter([intensity], [gflops], marker="*", s=180, color="tab:purple", zorder=6)
        ax.annotate(label, (intensity, gflops), fontsize=8, xytext=(5, 5), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP / byte)")
    ax.set_ylabel("achieved performance (GFLOP/s)")
    ax.set_title("Roofline, Apple M1 Pro CPU (float32)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(args.results / "roofline.png", dpi=120)
    print(f"wrote {args.results / 'roofline.png'}")


if __name__ == "__main__":
    main()
