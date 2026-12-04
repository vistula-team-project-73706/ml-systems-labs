"""
Lab 09 Task 4: thread scaling

Thread counts [1, 2, 4, 8, max]. On this machine max = os.cpu_count() = 8,
so "8" and "max" are the same setting and are measured once. Each count
runs in its own fresh process (3 processes each), because a thread pool
cannot shrink once created (Lab 8).

Two workloads:
    batch 1     the protocol's single-sample inference
    batch 128   a batch large enough to give threads real work to share

Speed-up = median time on 1 thread / median time on N threads, plotted
against ideal linear speed-up (N).

Usage:
    python lab09/src/threads.py

Outputs:
    lab09/results/thread_scaling.csv
    lab09/results/thread_scaling.png
"""

import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MAX_THREADS, base_parser, check_conditions, percentile, run_worker, write_csv

REPEATS = 3


def thread_counts():
    counts = []
    for n in [1, 2, 4, 8, MAX_THREADS]:
        if n not in counts:
            counts.append(n)
    return counts


def main():
    args = base_parser(__doc__).parse_args()
    check_conditions("threads.py", args.results, args.allow_battery)
    counts = [1, 2] if args.quick else thread_counts()
    repeats = 2 if args.quick else REPEATS
    reps = 20 if args.quick else 100

    rows = []
    for batch in [1, 128]:
        for threads in counts:
            medians = []
            for _ in range(repeats):
                r = run_worker({"mode": "inference", "runtime": "pytorch", "batch": batch,
                                "threads": threads, "reps": reps})
                medians.append(percentile([s * 1000 for s in r["measured_seconds"]], 50))
            rows.append({"batch": batch, "threads": threads,
                         "label": f"{threads} (max)" if threads == MAX_THREADS else str(threads),
                         "median_ms": statistics.median(medians),
                         "min_ms": min(medians), "max_ms": max(medians), "processes": repeats})
            print(f"batch {batch:3d} threads {threads}: {rows[-1]['median_ms']:.3f} ms "
                  f"(range {min(medians):.3f}-{max(medians):.3f})", flush=True)

    for batch in [1, 128]:
        base = next(r for r in rows if r["batch"] == batch and r["threads"] == 1)["median_ms"]
        for r in rows:
            if r["batch"] == batch:
                r["speedup"] = base / r["median_ms"]
                r["ideal_speedup"] = r["threads"]
                r["parallel_efficiency"] = r["speedup"] / r["threads"]
    write_csv(args.results / "thread_scaling.csv", rows)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    ax.plot(counts, counts, "k--", label="ideal linear speed-up")
    for batch, marker in [(1, "o"), (128, "s")]:
        sub = [r for r in rows if r["batch"] == batch]
        ax.plot([r["threads"] for r in sub], [r["speedup"] for r in sub], marker + "-",
                label=f"batch {batch}")
    ax.axhline(1, color="grey", linewidth=0.8)
    ax.axvline(6.5, color="tab:orange", linestyle=":", label="beyond 6 = efficiency cores")
    ax.set_xticks(counts)
    ax.set_xlabel("threads")
    ax.set_ylabel("speed-up vs 1 thread")
    ax.set_title("Thread scaling vs ideal")
    ax.legend(fontsize=8)

    ax = axes[1]
    for batch, marker in [(1, "o"), (128, "s")]:
        sub = [r for r in rows if r["batch"] == batch]
        ax.errorbar([r["threads"] for r in sub], [r["median_ms"] for r in sub],
                    yerr=[[r["median_ms"] - r["min_ms"] for r in sub], [r["max_ms"] - r["median_ms"] for r in sub]],
                    marker=marker, capsize=4, label=f"batch {batch}")
    ax.set_yscale("log")
    ax.set_xticks(counts)
    ax.set_xlabel("threads")
    ax.set_ylabel("median latency (ms, log scale)")
    ax.set_title("Latency by thread count (bars = range of 3 processes)")
    ax.legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(args.results / "thread_scaling.png", dpi=120)
    print(f"wrote {args.results / 'thread_scaling.png'}")


if __name__ == "__main__":
    main()
