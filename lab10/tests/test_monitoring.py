"""Drift detection and retraining policy."""

import numpy as np
import pytest

from app import monitoring
from app.policy import should_retrain

REF = monitoring.load_reference()


def test_no_alert_on_samples_from_the_reference():
    rng = np.random.default_rng(0)
    recent = rng.choice(REF, size=200, replace=False)
    result = monitoring.check_drift(recent, REF)
    assert result["alert"] is False and result["ks_pvalue"] > 0.01 and result["psi"] < 0.2


def test_alert_on_shifted_inputs():
    recent = np.random.default_rng(1).choice(REF, size=200) + 0.5
    result = monitoring.check_drift(recent, REF)
    assert result["alert"] is True and result["ks_pvalue"] < 0.01 and result["psi"] > 0.2


def test_psi_zero_for_identical_distributions():
    assert monitoring.psi(REF, REF) == pytest.approx(0.0, abs=1e-9)


def test_alert_is_written_to_log(tmp_path):
    requests = monitoring.JsonlLog(tmp_path / "requests.jsonl")
    alerts = monitoring.JsonlLog(tmp_path / "alerts.jsonl")
    for v in np.random.default_rng(2).choice(REF, 100) + 0.6:
        requests.write({monitoring.FEATURE: float(v)})
    result = monitoring.run_drift_check(requests, alerts, REF)
    assert result["alert"] is True
    assert len(alerts.tail(10)) == 1


@pytest.mark.parametrize("days, accuracy, expected", [
    ([True, True, True], 0.92, True),
    ([False, True, True, True], None, True),
    ([True, True, False], 0.92, False),
    ([True, False, True, True], 0.92, False),
    ([False, False], 0.85, True),             # drop of 0.0765 > 0.05
    ([False, False], 0.8800, False),          # drop of 0.0465
])
def test_retraining_policy(days, accuracy, expected):
    assert should_retrain(days, accuracy)[0] is expected
