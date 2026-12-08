# Lab 10 — Deployment and MLOps

## Goal

Turn the Fashion-MNIST model into a service and run it like a real one:

- a validated FastAPI API;
- unit, API and regression tests in CI;
- a load test;
- request logging, drift detection, alerting and a retraining policy;
- an analysis of hidden technical debt.

The individual project gets its milestone too: a **deployed prototype** of
the waste classifier.

Sections marked **Measured** contain numbers copied from `results/` and
the CI logs. Sections marked **Explanation** are my reasoning about them.

## Environment

- Apple M1 Pro, 16 GB, macOS. The load test ran on **AC power** (recorded
  in `results/loadtest.csv`).
- Service environment `lab10/.venv`, Python 3.11.18, with the versions
  pinned in the repo's `requirements.txt`:
  - FastAPI 0.111.0, uvicorn 0.30.1, ONNX Runtime 1.18.0, NumPy 1.26.4,
    SciPy 1.13.1, httpx 0.27.0, pytest 8.2.2 (`lab10/requirements.txt`,
    which is what CI installs);
  - Locust 2.28.0 and Matplotlib 3.9.0 for load testing
    (`requirements-loadtest.txt`).
- The service needs **no PyTorch**: it runs an ONNX model with ONNX
  Runtime.
- CI: GitHub Actions, `ubuntu-latest` (x86-64), Python 3.11.

## Task coverage

| Task | Marks | Requirement | Where | Evidence |
|---|---:|---|---|---|
| 1 | 10 | Final model artifact; input 28×28 float32 normalized; output 10 probabilities | `model/model.onnx`, `model/model_card.json`, `prepare_artifacts.py` | model card |
| 2 | 25 | FastAPI: load once, `POST /predict`, `GET /health`, validate shape and range, clear 400s | `app/main.py`, `app/preprocessing.py` | `tests/test_api.py` |
| 3 | 20 | Preprocessing unit tests, API tests with `TestClient`, regression test ≥ Lab 8 accuracy − 0.02 on fixed 1,000 images | `tests/` | 37 tests, CI |
| 4 | 15 | Locust at 1/10/50/100 users; p50/p95/p99; compare with Lab 9 offline | `loadtest/` | `results/loadtest.csv`, `loadtest.png`, `offline_latency.csv` |
| 5 | 15 | GitHub Actions on every push; one passing and one deliberately failing run | `.github/workflows/lab10-tests.yml` | runs listed below |
| 6 | 25 | Request log, KS/PSI drift, simulated drift and alert, retraining policy, two sources of technical debt | `app/monitoring.py`, `app/policy.py`, `monitoring/` | `results/drift_demo/` |
| 7 | 5 | Commit; Docker optional; project milestone: deployed prototype | `project/serve/` | `project/results/prototype_demo.json` |

**Graded evidence:**

- passing CI: Task 5;
- load-test table: Task 4;
- drift alert demonstration in the logs:
  `results/drift_demo/alerts.jsonl` and `requests.jsonl`;
- debt analysis: Task 6.

## Task 1: Model artifact and schemas

**Artifact:** `model/model.onnx` (0.49 MB, SHA256 `9513dd0b…`), version
**1.1.0**.

- It is the Lab 8 Task 5 choice for Edge/Mobile: the Lab 7 CNN with 50% of
  its filters removed (structured pruning), exported to ONNX and quantized
  to int8 by ONNX Runtime.
- It had the best accuracy, latency and size balance in Lab 8: 0.9265
  accuracy, 0.106 ms, 0.49 MB.
- One change from Lab 8: it was re-quantized with `reduce_range=True` after
  CI showed the Lab 8 int8 file is **not portable** to x86 CPUs (see Task
  5).
- Accuracy on the full test set (10,000 images) on ARM: **0.9267**.

`model_card.json` holds everything the service and the tests need: the
hash, the source and the schemas.

| | Schema |
|---|---|
| **Input** | JSON `{"image": [[…28 floats…] × 28]}`: one grayscale 28 × 28 image, float32, **normalized** like the training data, `(pixel/255 − 0.2860) / 0.3530`. So every valid value is in **[−0.8102, 2.0227]** |
| **Output** | `probabilities`: 10 floats (softmax, sum to 1), plus `predicted_class`, `label` (e.g. "Ankle boot"), `confidence`, `model_version`, `inference_ms` |

`prepare_artifacts.py` builds the model file and freezes two small data
files that are committed, so the tests and CI need neither PyTorch nor a
dataset download:
- `data/test_1000.npz`: the first 1,000 Fashion-MNIST test images, uint8,
  with labels. Fashion-MNIST is MIT-licensed.
- `data/reference.npz`: drift reference features of 5,000 random training
  images (seed 42).

## Task 2: FastAPI service

`app/main.py`:

| Requirement | How |
|---|---|
| Load the model once at startup | FastAPI `lifespan` creates one ONNX Runtime session (1 intra-op thread). A test sends 5 requests and checks the load counter did not change |
| `POST /predict` | Validates the input, runs the model, applies softmax, logs the request, returns the output schema |
| `GET /health` | `status`, `model_loaded`, model name, version, SHA256, uptime |
| Validate shape and range, clear 400 | See the table below |
| Extra: `GET /drift` | Runs the KS/PSI drift check on the last 200 logged requests (Task 6) |

FastAPI answers bad bodies with **422** by default. The service overrides
that handler, so **every** invalid request gets **400** with a list of
what is wrong. Examples from the tests:

| Request | Response |
|---|---|
| 27 × 28 image | 400 `image must have shape [28, 28], got [27, 28]` |
| Raw pixels (e.g. 200.0) | 400 `pixel values must be normalized: expected range [-0.8102, 2.0227] ((x/255 - 0.286) / 0.353), got [200.0000, 200.0000]` |
| NaN or infinity | 400 `image contains NaN or infinite values` |
| Ragged rows or text | 400 `image must be a 28x28 array of numbers` |
| Missing field, wrong JSON type, malformed JSON | 400 `invalid request` with the field and reason |

## Task 3: Tests

**37 tests** in `lab10/tests`, all passing locally and in CI:

| File | Tests | What |
|---|---:|---|
| `test_preprocessing.py` | 14 | normalization maps 0/255 to the schema range; valid image passes; 8 kinds of invalid input raise clear errors; NaN/inf; softmax; input hash stable and sensitive; drift features |
| `test_api.py` | 11 | `/health`; `/predict` returns 10 probabilities summing to 1 and the correct class; model loaded once; 5 kinds of invalid body → 400 with details; malformed JSON → 400; every prediction logged with time, input hash, prediction, confidence, latency; `/drift` needs ≥ 50 requests |
| `test_regression.py` | 2 | threshold = Lab 8 accuracy 0.9265 − 0.02 = **0.9065**; accuracy on the fixed 1,000 images ≥ threshold |
| `test_monitoring.py` | 10 | no alert on reference-like data; alert on shifted data; PSI = 0 for identical data; alert written to the log; 6 retraining-policy cases |

**Measured:** regression accuracy on the fixed 1,000 images is **0.9360**
on macOS ARM and passes on CI x86. The threshold is 0.9065.

## Task 4: Load test

Setup (`loadtest/run_loadtest.py`):
- A fresh uvicorn server for each level: **1 worker**, model loaded once,
  ONNX Runtime 1 thread.
- Locust users send `POST /predict` with real test images, back to back
  with no think time, so N users means at most N requests in flight.
- Each level runs 35 s; the first 5 s are discarded as warm-up.
- Locust rounds its percentiles to whole milliseconds, which is too coarse
  here, so every response time is also recorded as a float. Locust's own
  rounded values agree (`results/loadtest.csv`).
- Server-side times come from the server's request log.
- The **offline** row uses the Lab 9 protocol for the same model, with no
  HTTP: ONNX Runtime, 1 thread, batch 1, warm-up 10, 100 repetitions, 5
  processes.

**Measured** (`results/loadtest.csv`, `results/offline_latency.csv`; AC
power, 0 failures, no Locust CPU warning):

| Users | Requests (after warm-up) | Throughput (req/s) | **Client p50** (ms) | **Client p95** | **Client p99** | Server handler p50 / p99 | Model call p50 / p99 |
|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 21,027 | 714 | **1.32** | **1.77** | **1.97** | 0.147 / 0.258 | 0.099 / 0.159 |
| 10 | 45,310 | 1,536 | **5.58** | **7.94** | **8.91** | 0.292 / 1.216 | 0.167 / 0.778 |
| 50 | 44,621 | 1,511 | **27.60** | **42.84** | **51.82** | 0.655 / 3.358 | 0.327 / 2.438 |
| 100 | 45,852 | 1,552 | **52.39** | **77.24** | **92.55** | 0.402 / 4.296 | 0.211 / 3.109 |
| **Offline, this model** (Lab 9 protocol) | 5 × 100 | — | **0.082** | 0.085–0.098 | 0.108–0.118 | — | — |
| **Lab 9 offline, baseline CNN** (ONNX RT, for reference) | 10 × 100 | — | 0.2995 (mean of process medians) | — | — | — | — |

![Load test](results/loadtest.png)

**Explanation:**

- **At 1 user, the HTTP service is 16× slower than the model.**
  - The client waits 1.32 ms (p50), but the model call takes 0.099 ms
    inside the server and 0.082 ms offline.
  - The difference is the cost of being a web service:
    - the client encodes the image to JSON;
    - HTTP over a socket;
    - the server parses JSON and Pydantic validates 784 floats;
    - our own validation, softmax and logging;
    - the response is encoded to JSON and parsed by the client.
  - The model, the thing optimised in Labs 7–8, is under 10% of the
    latency a user feels.
- **Throughput saturates at about 1,540 req/s from 10 users on.**
  - Every extra user only adds waiting time. By Little's law,
    latency ≈ users ÷ throughput: 100 / 1,552 ≈ 64 ms per round trip,
    which matches the measured mean of 52 ms plus the client's own time
    between requests.
  - Server-side handler time stays below 0.7 ms (p50) at every level.
    The rest of the 27–52 ms is **queueing**: requests waiting for the
    single uvicorn worker.
  - That worker is **one Python process**. JSON parsing and validation
    need the Python interpreter lock (GIL), so the per-request Python
    work of about 0.65 ms caps one worker at about 1,500 req/s, whatever
    the CPU has left.
  - Scaling out means more uvicorn workers (`--workers N`, one model copy
    each), not a faster model.
- **The tail grows faster than the median.** p99 ÷ p50 is 1.5 at 1 user
  and 1.8–1.9 at 50–100 users. Under contention, the model call's own p99
  rises from 0.16 ms to 3.1 ms: threads in the server's pool and the
  Locust client compete for cores on the same laptop.
- **Compared with Lab 9:**
  - Lab 9's offline p50 for the full-size baseline CNN in ONNX Runtime was
    0.2995 ms. The served model (pruned + int8) is 3.7× faster offline
    (0.082 ms), which is what Labs 7–8 aimed for.
  - Online, that gain mostly disappears: 0.22 ms saved per request,
    against 1.32 ms at 1 user and over 50 ms at 100 users.
  - **Offline benchmarks measure the model; online latency is set by
    serialisation, the framework and queueing.**
- **Limitation:** Locust and the server ran on the same laptop, so they
  competed for CPU. A real test would put the client on another machine.

## Task 5: Continuous integration

`.github/workflows/lab10-tests.yml` runs on **every push** (any branch)
and on manual dispatch:
1. check out the code;
2. set up Python 3.11 with a pip cache;
3. `pip install -r lab10/requirements.txt`;
4. `pytest lab10/tests -v`.

**Measured: all runs so far**

| Run | Branch, commit | Result | What happened |
|---|---|---|---|
| [48112070090](https://github.com/vistula-team-project-73706/ml-systems-labs/actions/runs/48112070090) | main `9ca9066` | ❌ | `FileNotFoundError: lab10/data/test_1000.npz`. The repo's root `.gitignore` excludes every `data/` folder, so the frozen test data was never committed. It passed on my laptop only because the files existed there |
| [48112273014](https://github.com/vistula-team-project-73706/ml-systems-labs/actions/runs/48112273014) | main `28755c1` | ❌ | **Regression test failed on x86:** accuracy 0.8930 < 0.9065, while the same file gives 0.9340 on ARM (details below) |
| [48112570417](https://github.com/vistula-team-project-73706/ml-systems-labs/actions/runs/48112570417) | main `fccf27a` | ✅ **passing run**: 37 passed | Model re-quantized with `reduce_range=True` |
| [48112785270](https://github.com/vistula-team-project-73706/ml-systems-labs/actions/runs/48112785270) | `ci-failure-demo` `2fd9d1f` | ❌ **deliberately failing run** | Normalization mean set to 0.5 instead of 0.2860 in the model card |

**The deliberately failing run.**
- The commit on the `ci-failure-demo` branch puts a plausible bug into the
  serving side: a wrong normalization constant. `main` was never broken.
- CI failed with **5 failing tests**, which catch it at three levels:
  - the **unit** test: the normalization range no longer maps pixels 0 and
    255 to the schema range;
  - three **API** tests: correctly normalized test images now fall outside
    the validated range and get 400;
  - the **regression** test: accuracy **0.9010 < 0.9065**.

**What CI found on its own** (the two unplanned failures):

1. **Data missing from the repository.** The tests depended on files that
   existed only locally. CI on a clean checkout is the only thing that
   notices this. The fix is an explicit `!data/` in `lab10/.gitignore`.
2. **The int8 model was not portable.**
   - The Lab 8 int8 file gave **0.9340 on ARM but 0.8930 on x86**: same
     file, same data, 4.1 points apart.
   - The reason: on x86 CPUs with AVX2, ONNX Runtime's uint8 × int8
     kernel uses an instruction (`VPMADDUBSW`) that can **saturate** its
     intermediate sums. ONNX Runtime's documentation recommends
     `reduce_range=True` (7-bit weights) for this case.
   - After re-quantizing with it, accuracy is **0.9360 (ARM)** on the 1,000
     images and the x86 run passes. On ARM the full-test accuracy is
     unchanged (0.9267 vs 0.9265).
   - Without CI on a different CPU architecture, this model would have
     shipped 4 points worse to every x86 server.

## Task 6: Monitoring

### Request log

Every successful `/predict` appends one line to `logs/requests.jsonl`,
thread-safe:

```json
{"time":"2026-12-08T17:08:44.375+00:00","input_hash":"47e4dcdf…f379","prediction":9,"label":"Ankle boot","confidence":0.999972,"latency_ms":1.6547,"inference_ms":0.9463,"input_mean":-0.336128,"input_std":0.763198,"model_version":"1.1.0"}
```

- **Required fields:** time, input hash, prediction, confidence, latency.
- `input_hash` is the SHA256 of the float32 input. It identifies repeated
  inputs without storing the image.
- `input_mean` and `input_std` are the drift features.

### Drift detection

`app/monitoring.py`:
- The **recent** distribution is the mean normalized pixel value of each of
  the last 200 requests.
- The **reference** is the same feature on 5,000 random training images.
- **KS test:** `scipy.stats.ks_2samp`. Alert if **p < 0.01**.
- **PSI:** 10 bins at the reference deciles. Alert if **PSI > 0.2**.
- An alert is appended to `logs/alerts.jsonl`. Available through
  `GET /drift` and the daily `monitoring/check_drift.py`, which exits with
  code 1 on an alert so a scheduler can notify someone.

### Drift alert demonstration

`monitoring/simulate_drift.py` sends 1,000 real requests through the
service as five "days" of 200, raising every pixel's brightness from day 2
on, and runs the drift check after each day:
- Shifted images are clipped to [0, 255] and still pass validation.
  **Drift is valid but different data, which input validation cannot
  catch.**
- Labels are known, so accuracy per day is measured too.

**Measured** (`results/drift_demo/drift_days.csv`; the logs are
`results/drift_demo/requests.jsonl`, 1,000 lines, and `alerts.jsonl`, 4
alerts):

| Day | Input | KS statistic | KS p | PSI | Alert | Accuracy (200 images) | Retrain? |
|---|---|---:|---:|---:|---|---:|---|
| 1 | normal | 0.066 | 0.354 | 0.035 | no | 0.960 | no |
| 2 | pixels +10/255 | 0.140 | **9.5e-04** | **0.237** | **ALERT** (both) | 0.930 | no (1 day) |
| 3 | pixels +40/255 | 0.461 | 6.8e-38 | 4.220 | **ALERT** | 0.905 | no (2 days) |
| 4 | pixels +40/255 | 0.456 | 4.8e-37 | 4.074 | **ALERT** | 0.860 | **YES**: 3 consecutive days |
| 5 | pixels +40/255 | 0.455 | 7.0e-37 | 4.025 | **ALERT** | 0.910 | yes (4 days) |

An alert line, as written by the service
(`results/drift_demo/alerts.jsonl`):

```json
{"time":"2026-12-08T17:08:45.015+00:00","window":200,"requests":200,"feature":"input_mean","recent_mean":0.13085895,"reference_mean":0.00963840913027525,"ks_statistic":0.14,"ks_pvalue":0.0009539580987329824,"psi":0.2374734136766475,"alert":true,"reasons":["KS p = 9.54e-04 < 0.01","PSI = 0.237 > 0.2"],"status":"DRIFT ALERT"}
```

![Drift](results/drift_demo/drift.png)

**Explanation:**

- **Normal traffic raises no alert** (p = 0.35, PSI = 0.035). Even a mild
  brightness change of 10/255 (4%) is detected by both tests.
- **Drift is visible before accuracy suffers clearly.** On day 2 accuracy
  is still 0.930, inside its noise, but the input distribution has already
  moved. That is why drift is the early warning and accuracy the
  confirmation.
- **Accuracy per 200 images is noisy.** Day 1 scored 0.960, above the
  reference 0.9265, because the standard error at about 93% is ±1.7
  points. The policy therefore asks for at least about 1,000 labels before
  an accuracy trigger.
- Day 4 (0.860) is also below the accuracy limit of 0.8765, so both
  triggers would have fired.

### Retraining trigger policy

The full policy is in `monitoring/retraining_policy.md`. The rule is
implemented in `app/policy.py` and tested by 6 cases. **Retrain when
either**:
1. the daily drift check raises an alert on **3 consecutive days**, or
2. accuracy on labelled recent traffic falls **more than 5 points** below
   0.9265, that is below 0.8765.

A single alert is logged and investigated but does not retrain. On a
trigger:
- retrain with the Lab 6 pipeline on old + new data;
- re-run pruning, int8 export and **this test suite**;
- deploy only if the new model is at least as good on the old and the new
  test sets;
- update the model card and the drift reference together;
- roll back by redeploying the previous versioned file.

### Hidden technical debt (two sources in this system)

**1. Training–serving skew in preprocessing (glue code, duplicated
"magic" constants).**

The model is only correct if requests are normalized exactly as in
training, with mean 0.2860 and std 0.3530. Those two numbers now live in
**three places**:
- the training code (`lab07/src/common.py`);
- the serving contract (`lab10/model/model_card.json`);
- for the project, a second, re-implemented preprocessing: torchvision in
  training, Pillow + NumPy in `project/serve/app.py`.

Nothing in the model file itself records them.
- **Evidence it bites:** the deliberately failing CI run changed one
  constant and silently moved predictions (accuracy 0.9010). In production,
  with clients sending pre-normalized data, a mismatch would not crash:
  it would just give wrong answers.
- **Paid down here, partly:**
  - the serving side reads the constants from one file, the model card;
  - the regression test and the range check would catch a wrong
    constant;
  - for the project, `serve/demo.py` checks **parity** (serving accuracy
    0.9050 = PyTorch accuracy 0.9050 on all 379 test photos).
- **The real fix:** put the normalization inside the exported ONNX graph,
  so there is nothing to duplicate.

**2. Undeclared hardware and data dependencies (the artifact is not
self-contained).**

- The **same int8 model file behaved differently on x86 and ARM** (0.8930
  vs 0.9340). Nothing in the file or the model card said it assumed ARM
  kernels. An undeclared dependency on the serving hardware is exactly
  the kind of debt that stays hidden until it fails in another
  environment.
- The artifact's **lineage depends on files that are not in the
  repository:**
  - `prepare_artifacts.py` reads the git-ignored Lab 7 checkpoints and
    Lab 8 ONNX files;
  - the drift reference is a snapshot of 5,000 training images;
  - the root `.gitignore` silently excluded the frozen test data (CI run
    1).

  Rebuilding version 1.1.0 from a fresh clone is not possible without
  rerunning Labs 6–8.
- **Paid down here, partly:**
  - CI runs on a different CPU architecture than development;
  - the model card records the SHA256 of the model and of both data
    files;
  - the reason for `reduce_range` is documented.
- **The real fix:** a model registry that stores the artifact with its
  lineage, its training data hashes and the hardware it was validated on,
  and CI tests on every target architecture.

*Also noted:*
- **monitoring debt:** the drift check watches one feature, mean
  brightness, and would miss a shift that keeps the mean;
- **configuration debt:** the thresholds 0.01, 0.2, 200 and 3 days are in
  code, not in a config file.

## Task 7: Commit, Docker, project milestone

- **Commit:** everything is in the repository. The logs from the drift demo
  are committed as evidence; the live `logs/` folder is git-ignored.
- **Docker:** optional, and **not done**: Docker is not installed on this
  machine, and I did not want to commit a Dockerfile I could not build and
  test.

### Individual project milestone: deployed prototype

The waste classifier from the project (MobileNetV3-Small, macro F1 0.897)
now runs as a web service: `project/serve/app.py`.
- `project/src/export_onnx.py` exports the trained model to ONNX: largest
  logit difference vs PyTorch **2.96e-05**, same predictions.
- FastAPI: `GET /health`; `POST /predict` takes a **photo upload** (JPEG or
  PNG, at most 10 MB) and returns the waste type, confidence and all 6
  probabilities. The model is loaded once, and every request is logged.
- The preprocessing (resize 256, centre crop 224, ImageNet normalization)
  is re-implemented with Pillow + NumPy, so the service needs no PyTorch.

**Measured** (`project/results/prototype_demo.json`):
- **Parity** over all 379 test photos: serving accuracy **0.9050** and
  macro F1 **0.8973**, identical to the PyTorch evaluation (difference
  0.0). No training–serving skew.
- **Live calls to the running server:**

| Request | Status | Answer |
|---|---|---|
| cardboard10.jpg | 200 | cardboard (0.9999) ✓ |
| glass1.jpg | 200 | glass (0.9998) ✓ |
| metal102.jpg | 200 | metal (0.9895) ✓ |
| paper104.jpg | 200 | paper (1.0) ✓ |
| plastic1.jpg | 200 | **glass** (0.9417) ✗, the known plastic → glass confusion from the confusion matrix |
| trash101.jpg | 200 | trash (1.0) ✓ |
| notes.txt | 400 | "file is not a readable JPEG or PNG image" |
| 8 × 8 PNG | 400 | "image too small: 8x8 (min 32 px per side)" |

6 tests in `project/tests/test_serve.py` cover it. They are skipped in CI,
because they need the TrashNet photos. The model is still 6.1 MB, over the
5 MB target, so int8 quantization remains the next project step.

## Limitations

- One laptop. Locust and the server shared the CPU, so the absolute
  numbers at 50–100 users are pessimistic. One run per concurrency level.
- One uvicorn worker. More workers would raise throughput, and that was
  not measured.
- The drift demo uses an artificial, uniform brightness shift. Real drift
  is usually gradual and multi-dimensional.
- The x86 fix was verified by CI's test results, not by a full x86
  benchmark.
- No Docker image.

## Conclusions

1. **The service works and is protected:** model loaded once, 400s with
   clear messages for every kind of bad input, 37 tests, CI on every push.
2. **CI earned its place by finding two real bugs I had not planned:**
   - test data missing from the repository;
   - an int8 model that lost 4.1 accuracy points on x86. It was fixed with
     `reduce_range=True`.

   The deliberate failure (a wrong normalization constant) was caught by 5
   tests at three levels.
3. **Online latency is set by the serving stack, not the model.** The
   model takes 0.08–0.10 ms; one request takes 1.32 ms end to end at 1
   user and 52 ms at 100 users. One Python worker saturates at about
   1,540 req/s, and the rest is queueing.
4. **Drift detection works and fires early:** a 4% brightness shift gives
   KS p = 9.5e-04 and PSI = 0.237 while accuracy still looks normal. The
   3-day rule then triggers retraining.
5. **Technical debt** lives in the glue: duplicated normalization
   constants, and undeclared hardware and data dependencies of the
   artifact.
6. **Project:** a deployed prototype with exact training–serving parity.
   The next step is int8 to meet the 5 MB target.

## Reproducing

From the repository root:

```bash
lab06/.venv/bin/python lab10/prepare_artifacts.py          # once: model + frozen data
lab10/.venv/bin/python -m pytest lab10/tests -q             # 37 tests (also run by CI)
lab10/.venv/bin/uvicorn app.main:app --app-dir lab10 --port 8000
lab10/.venv/bin/python lab10/loadtest/run_loadtest.py       # Task 4 (charger in)
lab10/.venv/bin/python lab10/monitoring/simulate_drift.py   # Task 6 demo
lab10/.venv/bin/python lab10/monitoring/check_drift.py      # daily drift check
lab06/.venv/bin/python project/src/export_onnx.py           # project: ONNX export
lab10/.venv/bin/python project/serve/demo.py                # project: parity + live demo
```

Create `lab10/.venv` with Python 3.11 and
`pip install -r lab10/requirements-loadtest.txt` (plus `pillow==10.3.0`
for the project prototype).
