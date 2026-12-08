# Retraining trigger policy

Service: Fashion-MNIST classifier, model `fashion-mnist-cnn-pruned50-int8`
v1.1.0 (`model/model_card.json`). Reference accuracy: **0.9265** (full
test set, Lab 8).

## What is monitored

| Signal | How | Frequency | Alert when |
|---|---|---|---|
| Input drift | KS test (`scipy.stats.ks_2samp`) and PSI on the mean normalized pixel value of the last 200 requests, compared with 5,000 training images | once a day (`monitoring/check_drift.py`), and on demand (`GET /drift`) | KS p < 0.01 **or** PSI > 0.2 |
| Accuracy | predictions compared with labels on a labelled sample of recent traffic (for example user corrections, or a weekly hand-labelled sample) | weekly, or when enough labels have arrived | see trigger 2 |
| Service health | `GET /health`, error rate (400/500), p99 latency | continuously | 5xx > 1% or p99 > 50 ms (from the load test) |

## Triggers (implemented in `app/policy.py`, tested in `tests/test_monitoring.py`)

Retrain when **either**:

1. **Persistent drift:** the daily drift check raised an alert on **3
   consecutive days**. One day can be a one-off (a promotion, a holiday,
   a single unusual client). Three days in a row means the input
   distribution has really changed.
2. **Accuracy drop:** accuracy on a labelled sample of recent traffic is
   **more than 5 percentage points** below the reference, that is below
   0.8765. This triggers at once, without waiting for drift days: lost
   accuracy is the damage that drift only predicts.

Not a trigger on its own: a single drift alert. It is logged in
`logs/alerts.jsonl` and investigated, but the model keeps serving.

## What happens on a trigger

1. Freeze a snapshot of recent requests (inputs or their hashes, logs) and
   any labels collected.
2. Retrain with the Lab 6 pipeline (YAML config, MLflow). Add the new data
   to the training set. Keep the old test set **and** a new test set from
   recent traffic.
3. Re-run the Lab 7–8 steps (pruning, int8 export) and the Lab 10 tests.
   The regression test threshold applies to the old test set, so the new
   model may not get worse on known data.
4. Deploy only if the new model is at least as good on both test sets.
   Update `model_card.json` (version, SHA256, reference accuracy) and the
   drift reference (`data/reference.npz`) together.
5. Roll back by redeploying the previous model file and card. Both are
   versioned in git.

## Limits of this policy

- The drift feature is a single number per image (mean brightness). It
  catches brightness and contrast shifts, but **not** a change that keeps
  the mean the same, for example a new kind of clothing with the same
  average brightness. A second feature (pixel standard deviation, already
  logged) or the model's confidence distribution would cover more.
- Accuracy needs labels, and labels arrive late or not at all in
  production. Until they arrive, drift is the early warning.
- 200 requests per window: the accuracy of 200 labelled images has a
  standard error of about ±1.7 points at 93%. So an "accuracy drop" should
  be measured on at least about 1,000 labelled images before it triggers.
  The drift demo (`results/drift_demo/`) shows this noise: day 1 scored
  0.960 on its 200 images, above the reference.
