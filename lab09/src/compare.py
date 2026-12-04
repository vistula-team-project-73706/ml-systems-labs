"""
Lab 09 Task 7: PyTorch vs ONNX Runtime under the same protocol

For each model (the baseline CNN, required, and the distilled student from
Lab 7 as a second case): 10 rounds; in each round one fresh PyTorch process
and one fresh ONNX Runtime process, in alternating order (A B, B A, A B, ...)
so drift in temperature or background load affects both equally. Every
process: batch 1, 1 thread, warm-up 10, repetitions 100, seed 42.

Each process gives one median latency. The 10 medians per runtime are the
sample; their spread is the run-to-run variation. A difference counts as
real only if (protocol section 8):
    1. Mann-Whitney U on the 10 + 10 medians: p < 0.05
    2. the 95% confidence intervals of the mean median do not overlap
    3. |difference| > 2 x the larger run-to-run standard deviation

Usage:
    python lab09/src/compare.py

Outputs:
    lab09/results/runtime_compare_runs.csv     one row per process
    lab09/results/runtime_compare.csv          statistics and verdict
    lab09/results/runtime_compare.png
"""

import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import base_parser, check_conditions, mean_ci95, percentile, run_worker, write_csv

ROUNDS = 10
MODELS = ["baseline", "student_distilled"]
RUNTIMES = ["pytorch", "onnxruntime"]


def verdict(a, b):
    """Statistics for two lists of per-process medians (ms)."""

    mean_a, lo_a, hi_a = mean_ci95(a)
    mean_b, lo_b, hi_b = mean_ci95(b)
    sd = max(statistics.stdev(a), statistics.stdev(b))
    diff = mean_b - mean_a
    p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
    checks = {
        "mann_whitney_p_below_0.05": p < 0.05,
        "ci95_do_not_overlap": hi_a < lo_b or hi_b < lo_a,
        "difference_above_2x_run_to_run_sd": abs(diff) > 2 * sd,
    }
    return {
        "pytorch_mean_ms": mean_a, "pytorch_ci95_low": lo_a, "pytorch_ci95_high": hi_a,
        "pytorch_run_to_run_sd_ms": statistics.stdev(a),
        "pytorch_min_max_ms": f"{min(a):.4f}-{max(a):.4f}",
        "onnx_mean_ms": mean_b, "onnx_ci95_low": lo_b, "onnx_ci95_high": hi_b,
        "onnx_run_to_run_sd_ms": statistics.stdev(b),
        "onnx_min_max_ms": f"{min(b):.4f}-{max(b):.4f}",
        "difference_onnx_minus_pytorch_ms": diff,
        "relative_difference": diff / mean_a,
        "mann_whitney_p": p,
        **checks,
        "verdict": ("real difference: ONNX Runtime " + ("faster" if diff < 0 else "slower"))
        if all(checks.values()) else "no difference beyond run-to-run variation",
    }


def main():
    args = base_parser(__doc__).parse_args()
    check_conditions("compare.py", args.results, args.allow_battery)
    rounds = 4 if args.quick else ROUNDS
    reps = 20 if args.quick else 100

    runs = []
    for model in MODELS:
        for round_ in range(1, rounds + 1):
            order = RUNTIMES if round_ % 2 else RUNTIMES[::-1]
            for runtime in order:
                r = run_worker({"mode": "inference", "runtime": runtime, "model": model,
                                "batch": 1, "threads": 1, "reps": reps})
                ms = [s * 1000 for s in r["measured_seconds"]]
                runs.append({"model": model, "round": round_, "runtime": runtime,
                             "position_in_round": order.index(runtime) + 1,
                             "median_ms": percentile(ms, 50), "p95_ms": percentile(ms, 95),
                             "p99_ms": percentile(ms, 99), "first_call_ms": r["first_call_seconds"] * 1000,
                             "load_ms": r["load_seconds"] * 1000})
                print(f"{model:17s} round {round_:2d} {runtime:11s} median {runs[-1]['median_ms']:.4f} ms",
                      flush=True)
    write_csv(args.results / "runtime_compare_runs.csv", runs)

    summary = []
    for model in MODELS:
        a = [r["median_ms"] for r in runs if r["model"] == model and r["runtime"] == "pytorch"]
        b = [r["median_ms"] for r in runs if r["model"] == model and r["runtime"] == "onnxruntime"]
        summary.append({"model": model, "processes_per_runtime": len(a), **verdict(a, b)})
        print(f"{model}: {summary[-1]['verdict']} (p = {summary[-1]['mann_whitney_p']:.2g}, "
              f"diff {summary[-1]['difference_onnx_minus_pytorch_ms']:+.4f} ms)")
    write_csv(args.results / "runtime_compare.csv", summary)

    fig, axes = plt.subplots(1, len(MODELS), figsize=(12, 4.8))
    for ax, model, s in zip(axes, MODELS, summary):
        for i, (runtime, color) in enumerate([("pytorch", "tab:blue"), ("onnxruntime", "tab:orange")]):
            vals = [r["median_ms"] for r in runs if r["model"] == model and r["runtime"] == runtime]
            ax.scatter([i + (j - len(vals) / 2) * 0.02 for j in range(len(vals))], vals, color=color, alpha=0.7,
                       label=f"{runtime}: one dot = one fresh process")
            mean, lo, hi = mean_ci95(vals)
            ax.errorbar([i + 0.25], [mean], yerr=[[mean - lo], [hi - mean]], fmt="D", color="black", capsize=6)
        ax.set_xticks([0, 1], ["PyTorch", "ONNX Runtime"])
        ax.set_ylabel("median latency per process (ms)")
        ax.set_title(f"{model}\n{s['verdict']}\n(p = {s['mann_whitney_p']:.2g}; black = mean, 95% CI)", fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(args.results / "runtime_compare.png", dpi=120)
    print(f"wrote {args.results / 'runtime_compare.png'}")


if __name__ == "__main__":
    main()
