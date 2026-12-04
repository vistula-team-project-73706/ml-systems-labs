"""
Lab 09 Task 2: single-sample latency, percentiles and cold start

Protocol: batch 1, 1 thread, warm-up 10, repetitions 100, seed 42, one
fresh process per run. Five runs:
    - all 5 give the cold-start numbers: import torch, model load, first
      call, then the 10 warm-up calls
    - run 1 is the main run for the histogram and the p50 / p95 / p99 table
    - runs 2-5 show how much the percentiles move between processes

Usage:
    python lab09/src/latency.py

Outputs:
    lab09/results/latency_summary.csv    p50/p95/p99 per run and pooled
    lab09/results/latency_raw.csv        every call of every run (ms)
    lab09/results/cold_start.csv         cold-start pieces per run
    lab09/results/latency_histogram.png
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import base_parser, check_conditions, run_worker, summarise_ms, write_csv

RUNS = 5


def main():
    args = base_parser(__doc__).parse_args()
    check_conditions("latency.py", args.results, args.allow_battery)
    runs = 2 if args.quick else RUNS
    reps = 20 if args.quick else 100

    raw, summary, cold = [], [], []
    for run in range(1, runs + 1):
        r = run_worker({"mode": "inference", "runtime": "pytorch", "batch": 1, "threads": 1, "reps": reps})
        for i, s in enumerate(r["warmup_seconds"], 1):
            raw.append({"run": run, "phase": "warmup", "call": i, "latency_ms": s * 1000})
        for i, s in enumerate(r["measured_seconds"], 1):
            raw.append({"run": run, "phase": "measured", "call": i, "latency_ms": s * 1000})
        summary.append({"run": run, **summarise_ms(r["measured_seconds"])})
        warm_p50 = summary[-1]["p50_ms"]
        cold.append({
            "run": run,
            "import_torch_ms": r["import_seconds"] * 1000,
            "model_load_ms": r["load_seconds"] * 1000,
            "first_call_ms": r["first_call_seconds"] * 1000,
            "second_call_ms": r["warmup_seconds"][1] * 1000,
            "warmup_calls_2_to_10_mean_ms": sum(r["warmup_seconds"][1:]) / max(len(r["warmup_seconds"]) - 1, 1) * 1000,
            "warm_p50_ms": warm_p50,
            "first_call_vs_warm_p50": r["first_call_seconds"] * 1000 / warm_p50,
            "time_to_first_prediction_ms": (r["import_seconds"] + r["load_seconds"] + r["first_call_seconds"]) * 1000,
        })
        s = summary[-1]
        print(f"run {run}: p50 {s['p50_ms']:.4f}  p95 {s['p95_ms']:.4f}  p99 {s['p99_ms']:.4f} ms   "
              f"first call {cold[-1]['first_call_ms']:.2f} ms", flush=True)

    pooled = [row["latency_ms"] / 1000 for row in raw if row["phase"] == "measured"]
    summary.append({"run": "all runs pooled", **summarise_ms(pooled)})
    write_csv(args.results / "latency_raw.csv", raw)
    write_csv(args.results / "latency_summary.csv", summary)
    write_csv(args.results / "cold_start.csv", cold)

    main_run = [row["latency_ms"] for row in raw if row["run"] == 1 and row["phase"] == "measured"]
    warm = [row["latency_ms"] for row in raw if row["run"] == 1 and row["phase"] == "warmup"]
    s = summary[0]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    ax.hist(main_run, bins=30, color="tab:blue", alpha=0.8, label=f"{len(main_run)} measured calls")
    for q, style in [("p50", "-"), ("p95", "--"), ("p99", ":")]:
        ax.axvline(s[f"{q}_ms"], color="black", linestyle=style, label=f"{q} = {s[f'{q}_ms']:.4f} ms")
    ax.set_xlabel("latency (ms)")
    ax.set_ylabel("calls")
    ax.set_title("Single-sample latency, run 1 (1 thread, after 10 warm-up calls)")
    ax.legend(fontsize=8)

    ax = axes[1]
    for run in range(1, runs + 1):
        seq = [row["latency_ms"] for row in raw if row["run"] == run]
        ax.plot(range(1, len(seq) + 1), seq, marker=".", linewidth=0.8, alpha=0.8, label=f"run {run}")
    ax.axvspan(0.5, len(warm) + 0.5, color="grey", alpha=0.15, label="warm-up (discarded)")
    ax.set_yscale("log")
    ax.set_xlabel("call number in the process")
    ax.set_ylabel("latency (ms, log scale)")
    ax.set_title("Cold start: every call of every fresh process")
    ax.legend(fontsize=7, ncol=2)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.results / "latency_histogram.png", dpi=120)
    print(f"wrote {args.results / 'latency_histogram.png'}")


if __name__ == "__main__":
    main()
