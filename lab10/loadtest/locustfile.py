"""
Locust user for the load test (Task 4).

Each simulated user sends POST /predict with one of the fixed test images,
then immediately sends the next request when the answer arrives (closed
loop, no think time). So N users = N requests in flight at most.

Locust rounds its own percentiles to whole milliseconds, which is too coarse
for a service answering in about 1-2 ms. So every response time (a float in
ms) is also recorded through the request event and written to the CSV named
by the LOADTEST_TIMES environment variable when the test stops.
"""

import csv
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from locust import HttpUser, constant, events, task

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.preprocessing import normalize_raw  # noqa: E402

DATA = np.load(Path(__file__).resolve().parents[1] / "data" / "test_1000.npz")
PAYLOADS = [{"image": normalize_raw(img).tolist()} for img in DATA["images"][:100]]
TIMES = []


@events.request.add_listener
def record(request_type, name, response_time, response_length, exception, **kwargs):
    TIMES.append((time.time(), response_time, exception is None))


@events.quitting.add_listener
def dump(environment, **kwargs):
    path = os.environ.get("LOADTEST_TIMES")
    if path:
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["unix_time", "response_ms", "ok"])
            writer.writerows(TIMES)


class PredictUser(HttpUser):
    wait_time = constant(0)

    @task
    def predict(self):
        with self.client.post("/predict", json=random.choice(PAYLOADS), catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"status {r.status_code}")
