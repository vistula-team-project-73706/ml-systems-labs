"""
Lab 10 Task 6: drift alert demonstration

Sends real requests through the FastAPI service (in-process TestClient, the
same app and logging as in production) in phases of 200 requests, and runs
the drift check (GET /drift, last 200 requests) after each phase:

    day 1  normal         test images 0-199, unchanged
    day 2  mild shift     test images 200-399, every pixel +10/255 (brighter)
    day 3  strong shift   test images 400-599, every pixel +40/255
    day 4  strong shift   test images 600-799, every pixel +40/255
    day 5  strong shift   test images 800-999, every pixel +40/255

Shifted images are clipped to [0, 255], so they still pass input validation:
drift is data that is valid but different, which validation cannot catch.
Labels are known for these test images, so accuracy per phase is measured
too, and after each "day" the retraining policy (app/policy.py) is applied.

Usage (from the repository root):
    lab10/.venv/bin/python lab10/monitoring/simulate_drift.py

Outputs (lab10/results/drift_demo/):
    requests.jsonl   every logged request (the service's own request log)
    alerts.jsonl     the alerts the drift check raised
    drift_days.csv   per day: KS p, PSI, alert, accuracy, retraining decision
    drift.png        reference vs daily input distributions
"""

import csv
import json
import os
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "results" / "drift_demo"
DAYS = [("day 1 normal", 0, 0), ("day 2 mild shift +10", 200, 10), ("day 3 strong shift +40", 400, 40),
        ("day 4 strong shift +40", 600, 40), ("day 5 strong shift +40", 800, 40)]
PER_DAY = 200
REFERENCE_ACCURACY = 0.9265


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    os.environ["LAB10_LOG_DIR"] = str(OUT)
    sys.path.insert(0, str(LAB))
    from fastapi.testclient import TestClient

    from app.main import app
    from app.monitoring import load_reference
    from app.policy import should_retrain
    from app.preprocessing import normalize_raw

    data = np.load(LAB / "data" / "test_1000.npz")
    images, labels = data["images"].astype(np.int16), data["labels"]
    rows, alert_history, day_features = [], [], {}
    with TestClient(app) as client:
        for name, start, shift in DAYS:
            correct, means = 0, []
            for i in range(start, start + PER_DAY):
                raw = np.clip(images[i] + shift, 0, 255).astype(np.uint8)
                x = normalize_raw(raw)
                r = client.post("/predict", json={"image": x.tolist()})
                assert r.status_code == 200, r.text
                correct += r.json()["predicted_class"] == int(labels[i])
                means.append(float(x.mean()))
            day_features[name] = means
            drift = client.get("/drift").json()
            alert_history.append(drift["alert"])
            accuracy = correct / PER_DAY
            retrain, reason = should_retrain(alert_history, accuracy, REFERENCE_ACCURACY)
            rows.append({"day": name, "pixel_shift": shift, "requests": PER_DAY,
                         "recent_mean_feature": drift["recent_mean"], "reference_mean_feature": drift["reference_mean"],
                         "ks_statistic": drift["ks_statistic"], "ks_pvalue": drift["ks_pvalue"], "psi": drift["psi"],
                         "drift_alert": drift["alert"], "alert_reasons": "; ".join(drift["reasons"]),
                         "accuracy": accuracy, "retrain": retrain, "policy_reason": reason})
            print(f"{name:24s} KS p = {drift['ks_pvalue']:.2e}  PSI = {drift['psi']:.3f}  "
                  f"{drift['status']:11s} accuracy {accuracy:.3f}  retrain: {retrain} ({reason})", flush=True)

    with open(OUT / "drift_days.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    reference = load_reference()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bins = np.linspace(min(reference.min(), -0.8), max(max(max(v) for v in day_features.values()), reference.max()), 50)
    ax.hist(reference, bins=bins, density=True, alpha=0.4, color="grey", label="training reference (5,000 images)")
    for (name, values), color in zip(list(day_features.items())[:3], ["tab:green", "tab:orange", "tab:red"]):
        ax.hist(values, bins=bins, density=True, histtype="step", linewidth=2, color=color, label=name)
    ax.set_xlabel("mean normalized pixel value of a request")
    ax.set_ylabel("density")
    ax.set_title("Input drift: reference vs recent requests")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "drift.png", dpi=120)
    print(json.dumps({"alerts_logged": sum(1 for _ in open(OUT / "alerts.jsonl")) if (OUT / "alerts.jsonl").exists()
                      else 0, "requests_logged": sum(1 for _ in open(OUT / "requests.jsonl"))}))


if __name__ == "__main__":
    main()
