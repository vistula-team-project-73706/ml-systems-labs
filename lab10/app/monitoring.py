"""
Monitoring (Task 6): request log, drift tests and alerts.

Every /predict request is appended to logs/requests.jsonl. Drift compares
the recent requests' input feature (the mean normalized pixel value of each
image) with the same feature on 5,000 training images (data/reference.npz):

    KS test      scipy.stats.ks_2samp; alert if p < 0.01
    PSI          10 bins at the reference deciles; alert if PSI > 0.2

An alert is appended to logs/alerts.jsonl.
"""

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats

LAB_DIR = Path(__file__).resolve().parents[1]
REFERENCE = LAB_DIR / "data" / "reference.npz"
KS_ALPHA = 0.01
PSI_LIMIT = 0.2
WINDOW = 200
MIN_REQUESTS = 50
FEATURE = "input_mean"


def log_dir():
    return Path(os.environ.get("LAB10_LOG_DIR", LAB_DIR / "logs"))


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class JsonlLog:
    """Append-only JSON-lines file, safe for concurrent requests in one process."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()

    def write(self, record):
        line = json.dumps(record, separators=(",", ":"))
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a") as f:
                f.write(line + "\n")

    def tail(self, n):
        if not self.path.exists():
            return []
        with open(self.path) as f:
            lines = f.readlines()[-n:]
        return [json.loads(line) for line in lines if line.strip()]


def load_reference(feature=FEATURE):
    return np.load(REFERENCE)[feature.replace("input_", "")]


def psi(reference, recent, bins=10):
    """Population stability index with bins at the reference quantiles."""

    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(recent, edges)[0] / len(recent)
    ref = np.clip(ref, 1e-6, None)
    cur = np.clip(cur, 1e-6, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def check_drift(recent, reference):
    """KS and PSI for a list of recent feature values. Returns a dict with `alert`."""

    recent = np.asarray(recent, dtype=float)
    if len(recent) < MIN_REQUESTS:
        return {"requests": len(recent), "alert": False,
                "status": f"not enough requests (need {MIN_REQUESTS})"}
    ks = stats.ks_2samp(recent, reference)
    value = psi(reference, recent)
    reasons = []
    if ks.pvalue < KS_ALPHA:
        reasons.append(f"KS p = {ks.pvalue:.2e} < {KS_ALPHA}")
    if value > PSI_LIMIT:
        reasons.append(f"PSI = {value:.3f} > {PSI_LIMIT}")
    return {
        "requests": len(recent),
        "feature": FEATURE,
        "recent_mean": float(recent.mean()),
        "reference_mean": float(np.mean(reference)),
        "ks_statistic": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue),
        "psi": value,
        "alert": bool(reasons),
        "reasons": reasons,
        "status": "DRIFT ALERT" if reasons else "ok",
    }


def run_drift_check(request_log, alert_log, reference, window=WINDOW):
    records = request_log.tail(window)
    result = {"time": now_iso(), "window": window,
              **check_drift([r[FEATURE] for r in records], reference)}
    if result["alert"]:
        alert_log.write(result)
    return result
