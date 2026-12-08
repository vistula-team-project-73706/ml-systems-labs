"""
Daily drift check (Task 6): run once a day, for example from cron.

Reads the last 200 requests from logs/requests.jsonl, compares their input
feature with the training reference (KS test and PSI), prints the result
and appends an alert to logs/alerts.jsonl if p < 0.01 or PSI > 0.2.
Exit code 1 on an alert, so a scheduler can notify someone.

Usage (from the repository root):
    lab10/.venv/bin/python lab10/monitoring/check_drift.py
    LAB10_LOG_DIR=lab10/results/drift_demo lab10/.venv/bin/python lab10/monitoring/check_drift.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import monitoring  # noqa: E402


def main():
    folder = monitoring.log_dir()
    result = monitoring.run_drift_check(monitoring.JsonlLog(folder / "requests.jsonl"),
                                        monitoring.JsonlLog(folder / "alerts.jsonl"),
                                        monitoring.load_reference())
    print(json.dumps(result, indent=2))
    return 1 if result["alert"] else 0


if __name__ == "__main__":
    sys.exit(main())
