"""Lab 09 tests: statistics, protocol enforcement, the fresh-process worker and the verdict rule."""

import statistics
import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import common
from compare import verdict
from throughput import plateau


# ---------- statistics ----------

def test_percentile_matches_numpy():
    rng = np.random.default_rng(0)
    values = list(rng.lognormal(size=101))
    for q in [50, 95, 99]:
        assert common.percentile(values, q) == pytest.approx(np.percentile(values, q))


def test_summary_orders_percentiles():
    s = common.summarise_ms([0.001, 0.002, 0.003, 0.010])
    assert s["p50_ms"] <= s["p95_ms"] <= s["p99_ms"] <= s["max_ms"]
    assert s["p50_ms"] == pytest.approx(2.5)


def test_confidence_interval_contains_mean_and_shrinks_with_n():
    rng = np.random.default_rng(1)
    small = list(rng.normal(10, 1, 5))
    large = list(rng.normal(10, 1, 500))
    m, lo, hi = common.mean_ci95(small)
    assert lo < m < hi
    _, lo2, hi2 = common.mean_ci95(large)
    assert hi2 - lo2 < hi - lo


def test_derived_peak():
    assert common.derived_peak_gflops(1) == pytest.approx(3.228 * 32)
    assert common.derived_peak_gflops(6) == pytest.approx(6 * 3.228 * 32)
    assert common.derived_peak_gflops(8) == pytest.approx(6 * 3.228 * 32 + 2 * 2.064 * 16)


# ---------- verdict and plateau rules ----------

def test_verdict_finds_a_clear_difference():
    a = [1.00, 1.01, 0.99, 1.00, 1.02, 0.98, 1.00, 1.01, 0.99, 1.00]
    b = [x + 0.5 for x in a]
    v = verdict(a, b)
    assert v["verdict"].startswith("real difference: ONNX Runtime slower")
    assert all(v[k] for k in ["mann_whitney_p_below_0.05", "ci95_do_not_overlap",
                              "difference_above_2x_run_to_run_sd"])


def test_verdict_rejects_a_difference_inside_the_noise():
    rng = np.random.default_rng(2)
    a = list(rng.normal(1.0, 0.05, 10))
    b = list(rng.normal(1.01, 0.05, 10))
    assert verdict(a, b)["verdict"] == "no difference beyond run-to-run variation"


def test_plateau_detection():
    rows = [{"batch": b, "throughput_mean": t, "throughput_min": t, "throughput_max": t}
            for b, t in [(1, 100), (2, 180), (4, 300), (8, 310), (16, 312)]]
    assert plateau(rows)[0] == 16 or plateau(rows)[0] == 8
    dip = [{"batch": b, "throughput_mean": t, "throughput_min": t, "throughput_max": t}
           for b, t in [(1, 3400), (2, 3340), (4, 3780), (8, 4080), (16, 2700), (32, 3050), (128, 3310)]]
    assert plateau(dip) == (8, pytest.approx(3310 / 4080 - 1))


# ---------- protocol enforcement ----------

def test_refuses_to_measure_on_battery(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "power_state", lambda: ("Battery Power", 50))
    with pytest.raises(SystemExit):
        common.check_conditions("test", tmp_path)
    row = common.check_conditions("test", tmp_path, allow_battery=True)
    assert row["power_source"] == "Battery Power"
    assert (tmp_path / "conditions.csv").read_text().count("\n") == 3  # header + 2 rows


def test_conditions_on_ac_power(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "power_state", lambda: ("AC Power", 100))
    assert common.check_conditions("test", tmp_path)["power_source"] == "AC Power"


# ---------- fresh-process worker ----------

@pytest.mark.parametrize("threads", [1, 2])
def test_worker_sets_requested_threads(threads):
    r = common.run_worker({"mode": "add", "n": 1000, "threads": threads, "warmup": 1, "reps": 3})
    assert r["torch_threads"] == threads
    assert len(r["measured_seconds"]) == 3


def test_worker_matmul_and_add():
    m = common.run_worker({"mode": "matmul", "n": 64, "threads": 1, "warmup": 1, "reps": 2})
    assert all(s > 0 for s in m["measured_seconds"])


@pytest.mark.skipif(not common.TEACHER.exists() or not common.ONNX_BASELINE.exists(),
                    reason="needs the Lab 7 model and Lab 8 ONNX export")
@pytest.mark.parametrize("runtime", ["pytorch", "onnxruntime"])
def test_worker_inference_records_cold_start(runtime):
    r = common.run_worker({"mode": "inference", "runtime": runtime, "batch": 2, "threads": 1,
                           "warmup": 3, "reps": 5})
    assert len(r["warmup_seconds"]) == 3
    assert r["warmup_seconds"][0] == r["first_call_seconds"]
    assert len(r["measured_seconds"]) == 5
    assert r["load_seconds"] > 0 and r["import_seconds"] > 0
