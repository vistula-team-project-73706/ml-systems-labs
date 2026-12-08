"""
Lab 10 Task 4: load test with Locust at concurrency [1, 10, 50, 100]

For each concurrency level:
    1. start a fresh uvicorn server (1 worker, the model loaded once),
       logging to its own temporary folder
    2. run Locust headless: N users, all started at once, 35 s; the first
       5 s are discarded as warm-up
    3. client-side p50/p95/p99 from every recorded response (float ms)
    4. server-side p50/p95/p99 of the whole /predict handler and of the
       model call alone, from the server's request log

Also measures the same model offline (no HTTP), with the Lab 9 protocol:
ONNX Runtime, 1 thread, batch 1, warm-up 10, 100 repetitions, 5 processes.

Usage (from the repository root):
    lab10/.venv/bin/python lab10/loadtest/run_loadtest.py

Outputs:
    lab10/results/loadtest.csv
    lab10/results/offline_latency.csv
    lab10/results/loadtest.png
"""

import argparse
import csv
import json
import os
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LAB = Path(__file__).resolve().parents[1]
PY = Path(sys.executable)
LEVELS = [1, 10, 50, 100]
DURATION_S = 35
WARMUP_S = 5
PORT = 8765


def pct(values, q):
    return float(np.percentile(values, q)) if len(values) else float("nan")


def wait_for_port(port, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.2)
    raise RuntimeError("server did not start")


def power_source():
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
        return out.split("'")[1]
    except Exception:  # noqa: BLE001
        return "unknown"


def run_level(users, duration, warmup):
    logdir = Path(tempfile.mkdtemp(prefix=f"lab10_load_{users}_"))
    env = {**os.environ, "LAB10_LOG_DIR": str(logdir), "OMP_NUM_THREADS": "1"}
    server = subprocess.Popen([str(PY.parent / "uvicorn"), "app.main:app", "--app-dir", str(LAB),
                               "--port", str(PORT), "--workers", "1", "--log-level", "warning"],
                              env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        wait_for_port(PORT)
        times_path = logdir / "client_times.csv"
        locust = subprocess.run(
            [str(PY.parent / "locust"), "-f", str(LAB / "loadtest" / "locustfile.py"), "--headless",
             "-u", str(users), "-r", str(users), "-t", f"{duration}s", "--host", f"http://127.0.0.1:{PORT}",
             "--only-summary", "--csv", str(logdir / "locust")],
            env={**env, "LOADTEST_TIMES": str(times_path)}, capture_output=True, text=True)
        cpu_warning = "CPU usage above 90%" in (locust.stderr + locust.stdout)
    finally:
        server.send_signal(signal.SIGINT)
        server.wait(timeout=20)

    rows = list(csv.DictReader(open(times_path)))
    start = float(rows[0]["unix_time"])
    kept = [r for r in rows if float(r["unix_time"]) - start >= warmup]
    client = [float(r["response_ms"]) for r in kept if r["ok"] == "True"]
    failures = sum(r["ok"] != "True" for r in kept)
    span = float(kept[-1]["unix_time"]) - float(kept[0]["unix_time"])

    server_log = [json.loads(line) for line in open(logdir / "requests.jsonl")]
    t_first = server_log[0]["time"]
    server_ms = [r["latency_ms"] for r in server_log]
    model_ms = [r["inference_ms"] for r in server_log]
    skip = int(len(server_log) * warmup / duration)  # same warm-up share as the client side
    server_ms, model_ms = server_ms[skip:], model_ms[skip:]
    locust_stats = next(r for r in csv.DictReader(open(logdir / "locust_stats.csv")) if r["Name"] == "Aggregated")
    shutil.rmtree(logdir, ignore_errors=True)
    del t_first

    return {
        "users": users,
        "requests_measured": len(client),
        "failures": failures,
        "throughput_rps": len(client) / span if span > 0 else float("nan"),
        "client_p50_ms": pct(client, 50), "client_p95_ms": pct(client, 95), "client_p99_ms": pct(client, 99),
        "client_mean_ms": statistics.fmean(client),
        "server_handler_p50_ms": pct(server_ms, 50), "server_handler_p95_ms": pct(server_ms, 95),
        "server_handler_p99_ms": pct(server_ms, 99),
        "model_p50_ms": pct(model_ms, 50), "model_p95_ms": pct(model_ms, 95), "model_p99_ms": pct(model_ms, 99),
        "locust_p50_ms_rounded": locust_stats["50%"], "locust_p95_ms_rounded": locust_stats["95%"],
        "locust_p99_ms_rounded": locust_stats["99%"],
        "locust_cpu_warning": cpu_warning,
    }


def offline(processes=5):
    """Lab 9 protocol for the served model, without HTTP."""

    code = r"""
import json, time, sys
import numpy as np, onnxruntime as ort
sys.path.insert(0, sys.argv[1])
from app.preprocessing import normalize_raw
o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.inter_op_num_threads = 1
s = ort.InferenceSession(sys.argv[1] + "/model/model.onnx", o, providers=["CPUExecutionProvider"])
x = normalize_raw(np.load(sys.argv[1] + "/data/test_1000.npz")["images"][0]).reshape(1, 1, 28, 28)
t = []
for i in range(110):
    t0 = time.perf_counter(); s.run(["logits"], {"image": x}); t.append((time.perf_counter() - t0) * 1000)
print(json.dumps(t[10:]))
"""
    rows = []
    for p in range(1, processes + 1):
        out = subprocess.run([str(PY), "-c", code, str(LAB)], capture_output=True, text=True,
                             env={**os.environ, "OMP_NUM_THREADS": "1"}, check=True)
        ms = json.loads(out.stdout.strip().splitlines()[-1])
        rows.append({"process": p, "p50_ms": pct(ms, 50), "p95_ms": pct(ms, 95), "p99_ms": pct(ms, 99)})
    return rows


def plot(rows, offline_p50, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    users = [r["users"] for r in rows]
    ax = axes[0]
    for q, style in [("p50", "o-"), ("p95", "s--"), ("p99", "^:")]:
        ax.plot(users, [r[f"client_{q}_ms"] for r in rows], style, label=f"client {q} (HTTP, end to end)")
    ax.plot(users, [r["model_p50_ms"] for r in rows], "x-", color="grey", label="model call p50 (server log)")
    ax.axhline(offline_p50, color="black", linewidth=0.8, label=f"offline p50, no HTTP ({offline_p50:.3f} ms)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(users, [str(u) for u in users])
    ax.set_xlabel("concurrent users")
    ax.set_ylabel("latency (ms, log scale)")
    ax.set_title("Online latency vs concurrency")
    ax.legend(fontsize=7)
    ax = axes[1]
    ax.plot(users, [r["throughput_rps"] for r in rows], "o-")
    ax.set_xscale("log")
    ax.set_xticks(users, [str(u) for u in users])
    ax.set_xlabel("concurrent users")
    ax.set_ylabel("requests per second")
    ax.set_title("Throughput (1 uvicorn worker)")
    for ax in axes:
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="tests only: short runs")
    parser.add_argument("--results", type=Path, default=LAB / "results")
    args = parser.parse_args()
    duration, warmup = (8, 2) if args.quick else (DURATION_S, WARMUP_S)

    source = power_source()
    print(f"power: {source}, load average {os.getloadavg()[0]:.2f}", flush=True)
    off = offline(2 if args.quick else 5)
    offline_p50 = statistics.median(r["p50_ms"] for r in off)
    rows = []
    for users in ([1, 10] if args.quick else LEVELS):
        row = run_level(users, duration, warmup)
        row["power_source"] = source
        rows.append(row)
        print(f"{users:3d} users: {row['throughput_rps']:7.0f} req/s  client p50 {row['client_p50_ms']:.2f}  "
              f"p95 {row['client_p95_ms']:.2f}  p99 {row['client_p99_ms']:.2f} ms  "
              f"model p50 {row['model_p50_ms']:.3f} ms  failures {row['failures']}", flush=True)

    args.results.mkdir(parents=True, exist_ok=True)
    for name, data in [("loadtest.csv", rows), ("offline_latency.csv", off)]:
        with open(args.results / name, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    plot(rows, offline_p50, args.results / "loadtest.png")
    print(f"offline p50 (median of processes) {offline_p50:.4f} ms; wrote {args.results}")


if __name__ == "__main__":
    main()
