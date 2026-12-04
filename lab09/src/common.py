"""
Lab 09: shared code

- paths to the Lab 7 model and the Lab 8 ONNX export
- run_worker: run one measurement in a fresh process with a fixed thread count
- check_conditions: enforce and record the protocol's controlled conditions
- statistics helpers (percentiles, confidence intervals)
"""

import csv
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = LAB_DIR.parent
LAB07 = PROJECT_ROOT / "lab07" / "src"
TEACHER = PROJECT_ROOT / "lab07" / "checkpoints" / "teacher.pt"
ONNX_BASELINE = PROJECT_ROOT / "lab08" / "onnx" / "baseline.onnx"
MODELS = {
    # name: (PyTorch checkpoint, ONNX export from Lab 8)
    "baseline": (TEACHER, ONNX_BASELINE),
    "student_distilled": (PROJECT_ROOT / "lab07" / "checkpoints" / "student_distilled.pt",
                          PROJECT_ROOT / "lab08" / "onnx" / "student_distilled.onnx"),
}
RESULTS = LAB_DIR / "results"
WORKER = Path(__file__).resolve().parent / "worker.py"

sys.path.append(str(LAB07))

WARMUP = 10
REPS = 100
SEED = 42
MAX_THREADS = os.cpu_count()
LOAD_WARNING = 2.0

# M1 Pro, for the roofline (protocol section 9).
PUBLISHED_BANDWIDTH_GBS = 200.0        # Apple's published unified-memory bandwidth
P_CORES, P_GHZ = 6, 3.228              # performance cores, max clock
E_CORES, E_GHZ = 2, 2.064              # efficiency cores, max clock
P_FLOP_PER_CYCLE = 4 * 4 * 2           # 4 x 128-bit NEON FMA pipes x 4 float32 x 2 (FMA)
E_FLOP_PER_CYCLE = 2 * 4 * 2           # 2 x 128-bit NEON pipes


def derived_peak_gflops(threads):
    """Derived (not published) float32 NEON peak for `threads` threads."""

    p = min(threads, P_CORES)
    e = min(max(threads - P_CORES, 0), E_CORES)
    return p * P_GHZ * P_FLOP_PER_CYCLE + e * E_GHZ * E_FLOP_PER_CYCLE


# ============================================================
# 1. DATA
# ============================================================

def test_images(batch):
    """The first `batch` Fashion-MNIST test images, normalised as in Labs 3-8."""

    import importlib.util

    spec = importlib.util.spec_from_file_location("lab07_common", LAB07 / "common.py")
    lab07 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lab07)
    _, _, test_set = lab07.make_datasets()
    import torch

    return torch.stack([test_set[i][0] for i in range(batch)])


# ============================================================
# 2. FRESH-PROCESS MEASUREMENTS
# ============================================================

def run_worker(cfg):
    """Run worker.py in a new process with `cfg["threads"]` threads; return its JSON."""

    cfg = {"warmup": WARMUP, "reps": REPS, "seed": SEED, **cfg}
    env = {**os.environ,
           "OMP_NUM_THREADS": str(cfg["threads"]),
           "VECLIB_MAXIMUM_THREADS": str(cfg["threads"]),
           "PYTHONHASHSEED": str(SEED)}
    done = subprocess.run([sys.executable, str(WORKER), json.dumps(cfg)], env=env,
                          capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"worker failed for {cfg}:\n{done.stderr[-2000:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


# ============================================================
# 3. CONTROLLED CONDITIONS
# ============================================================

def power_state():
    """('AC Power' or 'Battery Power', battery percent) from pmset, or (None, None)."""

    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, check=False).stdout
    except FileNotFoundError:
        return None, None
    source = re.search(r"'(.+?)'", out)
    percent = re.search(r"(\d+)%", out)
    return (source.group(1) if source else None), (int(percent.group(1)) if percent else None)


def check_conditions(script, results_dir=RESULTS, allow_battery=False):
    """Record the conditions and stop if the laptop is on battery (protocol section 7)."""

    import psutil

    source, percent = power_state()
    load1 = os.getloadavg()[0]
    cpu = psutil.cpu_percent(interval=1.0)
    row = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "script": script,
        "power_source": source,
        "battery_percent": percent,
        "load_average_1min": round(load1, 2),
        "cpu_percent_1s": cpu,
        "load_flag": "HIGH" if load1 > LOAD_WARNING else "ok",
        "machine": platform.machine(),
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / "conditions.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)
    print(f"conditions: {source}, battery {percent}%, load {load1:.2f}, cpu {cpu:.0f}%", flush=True)
    if source == "Battery Power" and not allow_battery:
        raise SystemExit("Protocol: plug in the charger before measuring (or pass --allow-battery for a test).")
    if load1 > LOAD_WARNING:
        print(f"WARNING: load average {load1:.2f} > {LOAD_WARNING}; close other apps (row flagged HIGH)")
    return row


# ============================================================
# 4. STATISTICS AND OUTPUT
# ============================================================

def percentile(values, q):
    """Linear-interpolation percentile (same as numpy's default)."""

    s = sorted(values)
    k = (len(s) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarise_ms(seconds):
    ms = [s * 1000 for s in seconds]
    return {
        "n": len(ms),
        "p50_ms": percentile(ms, 50),
        "p95_ms": percentile(ms, 95),
        "p99_ms": percentile(ms, 99),
        "mean_ms": statistics.fmean(ms),
        "std_ms": statistics.stdev(ms) if len(ms) > 1 else 0.0,
        "min_ms": min(ms),
        "max_ms": max(ms),
    }


def mean_ci95(values):
    """Mean and 95% t-confidence interval (low, high)."""

    from scipy import stats

    mean = statistics.fmean(values)
    if len(values) < 2:
        return mean, mean, mean
    half = stats.t.ppf(0.975, len(values) - 1) * statistics.stdev(values) / len(values) ** 0.5
    return mean, mean - half, mean + half


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


def base_parser(description):
    import argparse

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--allow-battery", action="store_true",
                        help="tests only: run even on battery (breaks the protocol)")
    parser.add_argument("--quick", action="store_true", help="tests only: fewer repeats")
    return parser


def now():
    return time.perf_counter()
