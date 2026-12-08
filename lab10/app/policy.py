"""
Retraining trigger policy (Task 6), as code so it can be tested.

Retrain when EITHER
    1. the daily drift check has raised an alert on 3 consecutive days, OR
    2. accuracy on a labelled sample of recent traffic has dropped by more
       than 5 percentage points below the reference accuracy (0.9265).

The full policy, with who does what, is in monitoring/retraining_policy.md.
"""

CONSECUTIVE_DRIFT_DAYS = 3
MAX_ACCURACY_DROP = 0.05


def should_retrain(daily_drift_alerts, recent_accuracy=None, reference_accuracy=0.9265):
    """daily_drift_alerts: one bool per day, oldest first. Returns (decision, reason)."""

    streak = 0
    for alert in reversed(daily_drift_alerts):
        if not alert:
            break
        streak += 1
    if streak >= CONSECUTIVE_DRIFT_DAYS:
        return True, f"drift alert on {streak} consecutive days (limit {CONSECUTIVE_DRIFT_DAYS})"
    if recent_accuracy is not None and reference_accuracy - recent_accuracy > MAX_ACCURACY_DROP:
        return True, (f"accuracy dropped {reference_accuracy - recent_accuracy:.3f} "
                      f"(> {MAX_ACCURACY_DROP}) to {recent_accuracy:.4f}")
    return False, f"no trigger (drift streak {streak} day(s))"
