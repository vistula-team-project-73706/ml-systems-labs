"""
Lab 09 Task 3: throughput against batch size

Batch sizes [1, 2, 4, 8, 16, 32, 64, 128], 1 thread, warm-up 10,
repetitions 100, 3 fresh processes per batch size. Throughput = batch /
median batch latency. "Stops improving" = the first batch size after which
doubling the batch adds less than 5% throughput, or less than the
run-to-run spread.

Usage:
    python lab09/src/throughput.py

Outputs:
    lab09/results/throughput.csv
    lab09/results/throughput.png
"""

import csv
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import base_parser, check_conditions, percentile, run_worker, write_csv

BATCHES = [1, 2, 4, 8, 16, 32, 64, 128]
REPEATS = 3
GAIN_THRESHOLD = 0.05


def plateau(rows):
    """The batch size where throughput stops improving, and the gain beyond it.

    That is the batch with the highest throughput, if no larger batch beats
    it by more than 5% or by more than the run-to-run spread. Looking only
    at the first dip would be fooled by a local drop (here batch 2, and the
    kernel switch at batch 16).
    """

    best = max(rows, key=lambda r: r["throughput_mean"])
    later = [r for r in rows if r["batch"] > best["batch"]]
    for r in later:
        spread = (best["throughput_max"] - best["throughput_min"]) / best["throughput_mean"]
        if r["throughput_mean"] / best["throughput_mean"] - 1 > max(GAIN_THRESHOLD, spread):
            return None, None
    best_later = max((r["throughput_mean"] for r in later), default=best["throughput_mean"])
    return best["batch"], best_later / best["throughput_mean"] - 1


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--replot", action="store_true",
                        help="recompute the plateau and redraw from the saved throughput.csv (no measuring)")
    args = parser.parse_args()
    if args.replot:
        rows = [{k: (float(v) if k not in ("plateau_starts_here",) and v not in ("", "True", "False") else v)
                 for k, v in r.items()} for r in csv.DictReader(open(args.results / "throughput.csv"))]
        for r in rows:
            r["batch"] = int(r["batch"])
            r["processes"] = int(r["processes"])
        finish(rows, args)
        return
    check_conditions("throughput.py", args.results, args.allow_battery)
    batches = [1, 4, 16] if args.quick else BATCHES
    repeats = 2 if args.quick else REPEATS
    reps = 20 if args.quick else 100

    rows = []
    for batch in batches:
        per_process = []
        for _ in range(repeats):
            r = run_worker({"mode": "inference", "runtime": "pytorch", "batch": batch, "threads": 1, "reps": reps})
            ms = [s * 1000 for s in r["measured_seconds"]]
            per_process.append({"median_ms": percentile(ms, 50), "p95_ms": percentile(ms, 95)})
        throughputs = [batch / (p["median_ms"] / 1000) for p in per_process]
        median_ms = statistics.median(p["median_ms"] for p in per_process)
        rows.append({
            "batch": batch,
            "batch_latency_median_ms": median_ms,
            "batch_latency_p95_ms": statistics.median(p["p95_ms"] for p in per_process),
            "latency_per_sample_ms": median_ms / batch,
            "throughput_mean": statistics.fmean(throughputs),
            "throughput_min": min(throughputs),
            "throughput_max": max(throughputs),
            "processes": repeats,
        })
        print(f"batch {batch:3d}: {rows[-1]['throughput_mean']:8.0f} samples/s "
              f"(range {min(throughputs):.0f}-{max(throughputs):.0f}), batch latency {median_ms:.3f} ms", flush=True)

    finish(rows, args)


def finish(rows, args):
    """Gains, plateau, CSV and plot (shared by a measuring run and --replot)."""

    for a, b in zip(rows, rows[1:]):
        b["gain_vs_previous"] = b["throughput_mean"] / a["throughput_mean"] - 1
    stop, gain = plateau(rows)
    for r in rows:
        r["plateau_starts_here"] = r["batch"] == stop
        r["kernel"] = "im2col + matmul (_slow_conv2d)" if r["batch"] < 16 else "NNPACK"
    write_csv(args.results / "throughput.csv", rows)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    x = [r["batch"] for r in rows]
    y = [r["throughput_mean"] for r in rows]
    err = [[r["throughput_mean"] - r["throughput_min"] for r in rows],
           [r["throughput_max"] - r["throughput_mean"] for r in rows]]
    ax = axes[0]
    ax.errorbar(x, y, yerr=err, marker="o", capsize=4, label="mean of 3 processes (bars = min-max)")
    if stop:
        ax.axvline(stop, color="tab:red", linestyle="--", label=f"peak; stops improving after batch {stop}")
    ax.axvspan(12, 160, color="tab:orange", alpha=0.08, label="batch >= 16: PyTorch switches conv to NNPACK")
    ax.set_xscale("log", base=2)
    ax.set_xticks(x, [str(b) for b in x])
    ax.set_xlabel("batch size")
    ax.set_ylabel("throughput (samples/s)")
    ax.set_title("Throughput vs batch size (1 thread)")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(x, [r["batch_latency_median_ms"] for r in rows], "o-", label="whole batch (median)")
    ax.plot(x, [r["latency_per_sample_ms"] for r in rows], "s-", label="per sample")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(x, [str(b) for b in x])
    ax.set_xlabel("batch size")
    ax.set_ylabel("latency (ms, log scale)")
    ax.set_title("The price of batching: each request waits for the whole batch")
    ax.legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(args.results / "throughput.png", dpi=120)
    print(f"wrote {args.results / 'throughput.png'}; plateau after batch {stop}")


if __name__ == "__main__":
    main()
