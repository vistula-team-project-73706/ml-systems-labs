# Lab 9 — Benchmarking and Acceleration Concepts

## Goal

Measure the Fashion-MNIST CNN from Labs 7 and 8 the way a benchmark should
be measured:

1. Write the protocol first.
2. Report distributions, not single numbers.
3. Explain the results with hardware limits (roofline).
4. Estimate energy and carbon honestly.
5. Compare two runtimes with a statistical test instead of a gut feeling.

Sections marked **Measured** contain numbers copied from `results/*.csv`.
Sections marked **Explanation** are my reasoning about them.

## Environment and conditions

- Apple MacBook Pro, **Apple M1 Pro**: 8 cores (6 performance at up to
  3.228 GHz, 2 efficiency at up to 2.064 GHz), 16 GB unified memory,
  macOS.
- Python 3.11.18, PyTorch 2.3.1 (BLAS: Apple Accelerate), ONNX Runtime
  1.18.0, CodeCarbon 2.4.2. Full list in `results/versions.txt`.
- Workload: TeacherCNN, 997,434 parameters, 16.7 MFLOP per image, from
  `lab07/checkpoints/teacher.pt`. Its ONNX export is
  `lab08/onnx/baseline.onnx`.

**Conditions actually recorded** (`results/conditions.csv`, one row per
script):

| Script | Power | Battery | Load avg (1 min) | CPU busy at start |
|---|---|---:|---:|---:|
| latency.py | AC Power | 59% | 2.72 | 21.5% |
| throughput.py | AC Power | 59% | 3.71 | 27.6% |
| threads.py | AC Power | 59% | 7.96 | 26.2% |
| roofline.py | AC Power | 59% | 11.6 | 25.8% |
| compare.py | AC Power | 59% | 10.92 | 26.0% |
| energy.py | AC Power | 59% | 9.33 | 25.2% |

**Deviation from the protocol:**

- ✅ The charger was plugged in for every run.
- ❌ The "close other apps" rule was **not fully met**. At the start of
  each script, before any of my own measuring began, 21–27% of total CPU
  was busy, about 2 of the 8 cores. Every row is therefore flagged
  `HIGH`.
- The rising load average in later rows comes partly from my own
  multi-threaded runs.

Where this background load visibly affected results, it is pointed out
below: the p99 tail in Task 2 and the 8-thread results in Task 4.

## Task coverage

| Task | Marks | Requirement | Where | Evidence |
|---|---:|---|---|---|
| 1 | 15 | Protocol written before measuring: warm-up 10, reps 100, seed 42, controlled conditions, Ch. 12.4 checklist | `protocol.md` | the protocol, `results/conditions.csv` |
| 2 | 20 | Single-sample p50 / p95 / p99, histogram, cold start | `src/latency.py` | `latency_summary.csv`, `cold_start.csv`, `latency_histogram.png` |
| 3 | 15 | Throughput vs batch [1 … 128]; where it stops improving | `src/throughput.py` | `throughput.csv`, `throughput.png` |
| 4 | 15 | Threads [1, 2, 4, 8, max]; speed-up vs ideal | `src/threads.py` | `thread_scaling.csv`, `thread_scaling.png` |
| 5 | 25 | Matmul FLOP/s, element-wise add bandwidth, published peak, classification | `src/roofline.py` | `roofline_*.csv`, `roofline.png` |
| 6 | 15 | CodeCarbon energy and carbon of one training and one inference run; why estimates | `src/energy.py` | `energy.csv` |
| 7 | 10 | PyTorch vs ONNX Runtime under the same protocol; beyond run-to-run variation? | `src/compare.py` | `runtime_compare.csv`, `runtime_compare_runs.csv`, `runtime_compare.png` |

**Graded evidence:**

- written protocol: `protocol.md`;
- percentile and scaling plots: Tasks 2–4;
- roofline classification: Task 5;
- statistically honest comparison: Task 7.

## How the measurements were made

The full rules are in `protocol.md`. In short:

- **One configuration per fresh process** (`src/worker.py`). In Lab 8 I
  found that `torch.set_num_threads(1)` cannot shrink a thread pool that
  already exists. So each setting starts a new Python process, and the
  thread count is set before anything runs, through
  `torch.set_num_threads`, `OMP_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS`.
  A test checks that the requested thread count is the one PyTorch
  reports.
- **10 warm-up calls, then 100 measured calls**, timed with
  `time.perf_counter()`. Seed 42.
- **Repeated in several fresh processes:** 5 for latency, 3 for
  throughput and threads, 10 per runtime for Task 7. The spread between
  processes is the run-to-run variation.
- The scripts **refuse to run on battery**. A first attempt on battery was
  correctly stopped.

## Task 1: Benchmark protocol

The protocol is in `protocol.md`, written before any measurement. It
follows the Chapter 12.4 checklist:

1. problem definition;
2. dataset (real test images);
3. model and runtimes;
4. metrics;
5. harness rules;
6. system specification;
7. run rules (charger, closed apps, idle minute);
8. result interpretation, including the 3-part rule for Task 7;
9. limitations known in advance.

## Task 2: Single-sample latency and cold start

**Measured** (`results/latency_summary.csv`, batch 1, 1 thread):

| Run (fresh process) | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) | Std (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 1 (histogram) | **0.2990** | **0.3146** | **0.3205** | 0.3013 | 0.0074 | 0.3288 |
| 2 | 0.2932 | 0.2945 | 0.2970 | 0.2933 | 0.0008 | 0.2975 |
| 3 | 0.2978 | 0.3052 | 0.4214 | 0.3020 | 0.0225 | 0.4825 |
| 4 | 0.2936 | 0.2979 | 0.3010 | 0.2941 | 0.0025 | 0.3137 |
| 5 | 0.2939 | 0.3180 | 0.4720 | 0.3004 | 0.0355 | 0.5953 |
| **All 500 calls** | **0.2943** | **0.3097** | **0.3436** | 0.2982 | 0.0194 | 0.5953 |

**Measured** (`results/cold_start.csv`):

| Run | `import torch` (ms) | Model load (ms) | 1st call (ms) | 2nd call (ms) | 1st call ÷ warm p50 | Time to first prediction (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 698.5 | 10.1 | **11.06** | 0.33 | **37×** | 719.6 |
| 2 | 460.7 | 4.8 | 0.85 | 0.32 | 2.9× | 466.4 |
| 3 | 470.6 | 4.8 | 0.84 | 0.33 | 2.8× | 476.2 |
| 4 | 456.2 | 4.6 | 0.61 | 0.31 | 2.1× | 461.4 |
| 5 | 457.3 | 4.5 | 0.62 | 0.31 | 2.1× | 462.4 |

![Latency histogram and cold start](results/latency_histogram.png)

**Explanation:**

- **Typical latency is 0.29–0.30 ms.** The p50 of the five processes stays
  within 0.293–0.299 ms (2% apart), so the median is a stable number.
- **The tail is not stable.**
  - p99 ranges from 0.297 ms (run 2) to 0.472 ms (run 5).
  - The right-hand plot shows isolated spikes of up to 0.6 ms in runs 3
    and 5, at random call numbers.
  - These are interruptions from other processes: about 2 cores were busy
    with other apps during the runs. This is why the protocol asks for
    p95/p99 and repeated processes. A single run's p99 would have been
    either flattering (0.297) or alarming (0.472).
- **Cold start has two levels.**
  - The **very first process** (run 1) paid an 11.06 ms first call, 37× the
    warm latency, plus a slower `import torch` (698 ms) and model load
    (10.1 ms). The library and model files were not yet in the operating
    system's file cache, and PyTorch was setting up its kernels for the
    first time.
  - **Later fresh processes** still pay a first call 2–3× slower than
    warm (0.61–0.85 ms), because caches are empty in each new process.
    The files are already cached, though, so `import torch` drops to
    about 460 ms.
- **The cost a user really feels is the process start, not the first
  inference.** Time to first prediction is 461–720 ms, and **97–99% of it
  is `import torch`**. For a short-lived or serverless deployment, the
  framework import dominates by a factor of over 1,000 compared with the
  inference itself. Keeping the process alive (a warm server) removes
  this cost.
- **The 10 warm-up calls are enough:** by the 2nd call, latency is already
  within about 10% of the warm p50 (0.31–0.33 ms).

## Task 3: Throughput vs batch size

**Measured** (`results/throughput.csv`, 1 thread, 3 processes per batch
size):

| Batch | Batch latency, median (ms) | Per sample (ms) | Throughput (samples/s) | Range over 3 processes | Gain vs previous | Convolution kernel |
|---:|---:|---:|---:|---|---:|---|
| 1 | 0.292 | 0.292 | 3,414 | 3,391–3,432 | — | im2col + matmul |
| 2 | 0.599 | 0.299 | 3,341 | 3,322–3,359 | −2.1% | im2col + matmul |
| 4 | 1.057 | 0.264 | 3,782 | 3,761–3,801 | +13.2% | im2col + matmul |
| 8 | 1.960 | 0.245 | **4,080** | 4,061–4,097 | +7.9% | im2col + matmul |
| 16 | 5.934 | 0.371 | 2,696 | 2,694–2,698 | **−33.9%** | NNPACK |
| 32 | 10.475 | 0.327 | 3,054 | 3,051–3,056 | +13.3% | NNPACK |
| 64 | 19.784 | 0.309 | 3,235 | 3,235–3,236 | +5.9% | NNPACK |
| 128 | 38.589 | 0.301 | 3,315 | 3,310–3,317 | +2.5% | NNPACK |

![Throughput vs batch size](results/throughput.png)

**Explanation:**

- **Throughput stops improving after batch 8** (4,080 samples/s, +19.5%
  over batch 1). No larger batch comes back to that level: batch 128
  reaches 3,315 (−18.8% vs batch 8). The differences are much larger than
  the run-to-run ranges (all within ±1%), so they are real.
- **Why it drops at 16:** PyTorch changes how it computes the
  convolutions at batch 16. I checked this with the profiler:
  - for batch 8 and 15 the operator is `aten::_slow_conv2d_forward`, an
    im2col + matrix multiplication that runs on Apple's Accelerate
    library;
  - for batch 16 it is `aten::_nnpack_spatial_convolution`;
  - PyTorch's rule is to use NNPACK only from batch 16 upwards;
  - on one thread, NNPACK is slower for this model than the Accelerate
    path, so throughput falls by 34% at the switch and then recovers only
    slowly.

  This is a **software** cliff, not a hardware one: the library's choice,
  not the CPU, sets the shape of the curve.
- **The cost of batching is latency.** Every request in a batch waits for
  the whole batch: 1.96 ms at batch 8 and 38.6 ms at batch 128, against
  0.29 ms alone. For this model on 1 thread, batching buys at most 19%
  more throughput for 6.7× the latency (batch 8). Beyond batch 8 it makes
  both worse.

## Task 4: Thread scaling

`max` = `os.cpu_count()` = 8, so "8" and "max" are the same setting and
were measured once. 3 fresh processes per point.

**Measured** (`results/thread_scaling.csv`):

| Batch | Threads | Median (ms) | Range (ms) | Speed-up | Ideal | Efficiency |
|---:|---:|---:|---|---:|---:|---:|
| 1 | 1 | 0.292 | 0.292–0.292 | 1.00 | 1 | 100% |
| 1 | 2 | 0.198 | 0.198–0.199 | 1.48 | 2 | 74% |
| 1 | 4 | **0.161** | 0.160–0.167 | **1.82** | 4 | 45% |
| 1 | 8 (max) | 0.206 | 0.193–0.224 | 1.42 | 8 | 18% |
| 128 | 1 | 38.60 | 38.58–38.65 | 1.00 | 1 | 100% |
| 128 | 2 | 21.73 | 21.72–21.75 | 1.78 | 2 | 89% |
| 128 | 4 | **14.70** | 14.62–14.74 | **2.63** | 4 | 66% |
| 128 | 8 (max) | 16.85 | 16.81–17.07 | 2.29 | 8 | 29% |

![Thread scaling](results/thread_scaling.png)

**Explanation:**

- **Far from linear, and 8 threads are slower than 4** for both batch
  sizes. The best setting is 4 threads: 1.82× at batch 1 and 2.63× at
  batch 128.
- **Batch 1 scales worst** (45% efficiency at 4 threads). One image is
  only 16.7 MFLOP, about 0.3 ms of work, so splitting it into 4 or 8
  pieces leaves each thread a few microseconds of work per layer. The
  fixed cost of waking and synchronising threads is then a large share.
- **Batch 128 scales better** (89% at 2 threads), because there is enough
  work per thread. But it still flattens.
- **Reasons 8 threads lose:**
  - **Amdahl's law:** parts of each forward pass (Python dispatch, small
    layers, pooling, the final layer) do not parallelise.
  - **Heterogeneous cores:** threads 7 and 8 must run on efficiency cores,
    which are much slower. A parallel layer finishes only when its slowest
    thread does, so the fast cores wait for the slow ones.
  - **Background load:** about 2 cores were busy with other apps (see
    Conditions). With 8 threads, at least one thread had to share a core.
    The 8-thread results have the widest ranges (batch 1:
    0.193–0.224 ms), which is consistent with this.
  - Memory bandwidth is not the limit here (Task 5: this CNN is not
    memory-bound).
- This matches the **"linear scaling assumption"** pitfall in Chapter
  12.7: adding threads does not add proportional speed.

## Task 5: Roofline-style experiment

### Peaks

- **Memory bandwidth, published:** Apple specifies **200 GB/s** unified
  memory bandwidth for the M1 Pro (shared by CPU, GPU and other units).
- **Compute, derived** (Apple publishes no CPU FLOP/s figure):
  - Each performance core has 4 × 128-bit NEON units doing fused
    multiply-add: 4 units × 4 float32 × 2 = 32 FLOP per cycle, × 3.228 GHz
    = **103.3 GFLOP/s per core**.
  - 6 performance cores + 2 efficiency cores (16 FLOP/cycle × 2.064 GHz)
    = **685.8 GFLOP/s**.
- **Ridge point** (the arithmetic intensity at which the bottleneck
  changes): 685.8 / 200 = **3.4 FLOP/byte**.

### Matrix multiplication: achieved FLOP/s = 2n³ / time

**Measured** (`results/roofline_matmul.csv`). Arithmetic intensity
(ideal: each matrix moved once) = n / 6 FLOP/byte.

| n | Intensity (FLOP/B) | 1 thread (GFLOP/s) | ÷ derived 1-core peak | 8 threads (GFLOP/s) | ÷ derived 8-core peak |
|---:|---:|---:|---:|---:|---:|
| 128 | 21.3 | 868 | 8.4× | 887 | 1.3× |
| 256 | 42.7 | 1,201 | 11.6× | 1,182 | 1.7× |
| 512 | 85.3 | **1,307** | **12.7×** | **1,909** | **2.8×** |
| 1024 | 170.7 | 914 | 8.8× | 1,859 | 2.7× |
| 2048 | 341.3 | 957 | 9.3× | 1,859 | 2.7× |

### Element-wise add: achieved bandwidth = 3 × 4 × N / time

**Measured** (`results/roofline_add.csv`). Intensity = 1 FLOP / 12 bytes
= 0.083 FLOP/byte.

| N | Data moved (MB) | 1 thread (GB/s) | 8 threads (GB/s) |
|---:|---:|---:|---:|
| 4,096 | 0.05 | 59.0 | 59.0 |
| 262,144 | 3.1 | 95.7 | 153.1 |
| 1,048,576 | 12.6 | 94.6 | **264.8** |
| 4,194,304 | 50.3 | 80.6 | 103.9 |
| 16,777,216 | 201.3 | 77.3 | 108.2 |
| 67,108,864 | 805.3 | 76.4 | **115.8** |

### Classification

**Measured** (`results/roofline_classification.csv`):

| Workload | Intensity (FLOP/B) | Achieved | vs ridge 3.4 | Evidence | Class |
|---|---:|---|---|---|---|
| matmul, n = 128 … 2048 (8 threads) | 21–341 | 887–1,909 GFLOP/s | far above | flat near the compute ceiling for n ≥ 512, far below the bandwidth line | **compute-bound** |
| add, N = 67 M (8 threads) | 0.083 | 115.8 GB/s = 9.7 GFLOP/s | far below | 0.5% of compute capacity, but 58% of the published bandwidth, and no faster with more data | **memory-bound** |
| CNN batch 1 (1 thread) | ≈ 4.0 (est.) | 57.1 GFLOP/s | just above | well below both ceilings | **compute / overhead-bound**, not memory |
| CNN batch 128 (1 thread) | ≈ 67 (est.) | 55.4 GFLOP/s | far above | weights reused 128×; runs on NEON (NNPACK) | **compute-bound** |

CNN intensity is estimated: 16.7 MFLOP per image ÷ (weights read once +
every activation written once).

![Roofline](results/roofline.png)

**Explanation:**

- **Matrix multiplication beats the "peak" by 8–13× on one core.** One
  thread reached 1,307 GFLOP/s against a derived NEON peak of
  103 GFLOP/s. That is impossible on the normal vector units.
  - PyTorch on this Mac uses **Apple Accelerate** for BLAS
    (`BLAS_INFO=accelerate` in `torch.__config__`). Accelerate is known
    to run large matrix products on Apple's **AMX matrix coprocessor**,
    undocumented hardware next to the CPU clusters.
  - So the honest compute ceiling for matmul is the **measured
    1,909 GFLOP/s**, not the derived NEON figure. With it, the ridge point
    moves to 1,909 / 200 ≈ **9.5 FLOP/byte**.
  - This is a real-world case of Chapter 11.3's specialised **matrix
    units** (like tensor cores and systolic arrays), and of the **hardware
    lottery** (Chapter 12.9): the operation that maps onto the special
    unit is 10× faster than everything else.
- **The matmul curve** rises with n (128 → 512) as the fixed call overhead
  is amortised. It is flat from n = 512 at 8 threads (1,859–1,909) and
  falls on 1 thread for n ≥ 1024. The 1024 and 2048 matrices (4 MB and
  16 MB each) no longer fit the caches next to one cluster, so the
  matrices must be streamed in pieces. Even then, at intensity ≥ 170 the
  workload stays compute-bound.
- **Add is memory-bound in every respect.**
  - It does one addition per 12 bytes.
  - Its speed follows **where the data lives**, not the CPU: up to
    265 GB/s while the 3 arrays fit in the caches (12.6 MB), then
    104–116 GB/s once they must come from DRAM (≥ 50 MB).
  - 116 GB/s is **58% of the published 200 GB/s**. The 200 GB/s is shared
    with the GPU and is a theoretical maximum. The CPU clusters alone are
    known to reach only part of it, and about 2 cores were busy with
    other apps.
  - One thread reaches 76 GB/s: a single core cannot keep enough memory
    requests in flight to use all the bandwidth.
- **The CNN is limited by neither roof.**
  - At batch 1 its estimated intensity (≈ 4) is close to the NEON ridge
    (3.4), so the roofline alone cannot place it. The evidence decides:
    the 4 MB of weights stay in the 12 MB performance-cluster cache
    between calls, so actual DRAM traffic per call is much lower and it
    is **not memory-bound**.
  - Its 57 GFLOP/s is only 4% of what the same core reaches on one large
    matmul. Time goes into many small operations: 5 layers, pooling,
    im2col reshaping and per-call dispatch. That is **overhead-bound**
    compute, the reason ONNX Runtime can beat PyTorch on small models
    (Task 7).
  - At batch 128 the intensity is high (≈ 67) and the CNN is clearly
    compute-bound, but it runs NNPACK on NEON (55 GFLOP/s, 54% of the
    1-core NEON peak), not the AMX. That links back to Task 3.

## Task 6: Energy and carbon (CodeCarbon)

Setup: `OfflineEmissionsTracker(country_iso_code="POL")`, so no network
calls and Poland's grid factor, sampling every second. Each run is in its
own process. CPU power came from Apple's power counters (see below).

- **Training run:** the same CNN trained from scratch for 3 epochs on
  55,000 images (165,000 samples), 8 threads.
- **Inference run:** all 10,000 test images, one at a time, 1 thread,
  after 10 warm-up calls.

**Measured by CodeCarbon** (`results/energy.csv`):

| Run | Compute time (s) | CodeCarbon window (s) | Energy (J) | of which CPU (J) | of which RAM (J) | g CO₂eq | Energy per sample |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training, 3 epochs | 98.5 | 104.1 | **1,541** (0.428 Wh) | 1,113 | 428 | **0.271** | 9.3 mJ per training sample |
| Inference, 10,000 images | 2.96 | 8.43 | **50.3** | 14.4 | 35.8 | **0.0088** | **5.0 mJ per prediction** |

Grid factor used: **633 g CO₂eq/kWh** (Poland).
**Break-even:** 1,541 J ÷ 5.03 mJ ≈ **306,000 predictions** use as much
energy as this training run.

**Explanation (Chapter 18.3.4):**

- One training run of 3 epochs costs as much as about 306,000
  single-image predictions. A deployed waste or clothing classifier
  answering even 10,000 requests a day would pass that in about a month,
  after which **inference dominates the lifetime energy**. That is the
  book's point: training is a large one-time cost, inference is small per
  request but unbounded.
- Both are tiny in absolute terms: 0.27 g CO₂eq is about what a petrol car
  emits in 2 metres. Large-scale AI is different only because of scale.

### What was measured and what was estimated

**How CodeCarbon got the CPU power in this run.**
- CodeCarbon reads real power on a Mac only if `sudo powermetrics` works.
- In this run it did: `powermetrics` ran as root during `energy.py` and
  left a root-owned `powermetrics_log.txt` (not committed).
- The CPU energy also cannot come from the fallback. The fallback is a
  constant 5 W (chip TDP × 50%), which would give 5 W × 104 s = 520 J for
  training, but the run recorded 1,113 J.
- So the **CPU (and GPU) power was read from Apple's on-chip power
  counters**.
- The `cpu_power_w` column (3.5 W, 0.56 W) is CodeCarbon's **last
  reading**, taken after the work had finished, not the average. The
  averages are energy ÷ window:
  - **10.7 W** for 8-thread training;
  - **1.7 W** for 1-thread inference.

  Both are plausible for this chip.
- In an earlier test of mine without admin rights, CodeCarbon logged *"No
  CPU tracking mode found. Falling back on CPU constant mode"*. **The same
  script gives a measurement on one machine setup and a guess on
  another.** `energy.py` now records which method was used, in a
  `power_method` column, for future runs.

**Why the totals are still estimates:**

1. **RAM power is not measured.** It is a rule of thumb, 3/8 W per GB ×
   16 GB = **6 W**, whether or not the memory is used. It makes up **28%
   of the training figure** (428 J) and **71% of the inference figure**
   (35.8 of 50.3 J). That share is an artefact of the model, not a finding
   about memory.
2. **The counters are machine-wide, not per process.** powermetrics
   reports the whole CPU complex. About 2 cores were busy with other apps
   during the run (see Conditions), so part of the "CPU energy" belongs to
   them.
3. **The window is wider than the work.** CodeCarbon's inference window
   was 8.43 s for 2.96 s of computing, because of start and stop overhead
   and 1-second sampling. The idle time inside the window is counted, so
   the per-prediction figure is inflated. Short workloads are poorly
   suited to 1-second sampling.
4. **Boundary** (Chapter 12.8): only the chip (CPU, GPU) and modelled RAM
   are counted, not the display, SSD, fans, power-supply losses or
   charging losses. Wall-socket energy is higher.
5. **Grid factor:** 633 g/kWh is an annual national average. The real
   intensity depends on the hour and on the electricity contract (Scope 2).
   Manufacturing the laptop (Scope 3) is not included at all.
6. **One run each.** The run-to-run variation of the energy figures was
   not measured.

## Task 7: PyTorch vs ONNX Runtime under the same protocol

Both runtimes are run with the identical protocol:

- batch 1, 1 thread, warm-up 10, reps 100, seed 42;
- 10 fresh processes per runtime, **alternating order** (A B, B A, …).

Required case: the baseline CNN (`lab08/onnx/baseline.onnx`). Second
case: the Lab 7 distilled student.

Decision rule (`protocol.md` §8): a difference is real only if
1. Mann-Whitney U p < 0.05,
2. the 95% CIs do not overlap, and
3. the difference is larger than 2 × the run-to-run standard deviation.

**Measured** (`results/runtime_compare.csv`, statistics over the 10
per-process medians):

| Model | PyTorch mean (95% CI), ms | Run-to-run SD | ONNX RT mean (95% CI), ms | Run-to-run SD | Difference | p (M-W U) | Verdict |
|---|---|---:|---|---:|---:|---:|---|
| Baseline CNN | 0.2929 (0.2921–0.2937) | 0.0011 | 0.2995 (0.2991–0.2999) | 0.0005 | **+0.0066 ms (+2.2%)** | 0.00018 | **real: ONNX RT slower** |
| Distilled student | 0.1198 (0.1196–0.1200) | 0.0003 | 0.0536 (0.0526–0.0546) | 0.0014 | **−0.0662 ms (−55%)** | 0.00018 | **real: ONNX RT 2.2× faster** |

All three criteria hold in both cases.

![Runtime comparison](results/runtime_compare.png)

**Explanation:**

- **Baseline CNN: PyTorch is faster by 2.2%, and the difference is real.**
  - The difference (0.0066 ms) is 6× the PyTorch run-to-run SD.
  - All 10 PyTorch processes (0.2918–0.2949 ms) were faster than all 10
    ONNX Runtime processes (0.2986–0.3001 ms). The two groups do not
    overlap at all (p = 0.00018).
  - **Statistically real is not the same as practically important,
    though.** 6.6 µs per prediction would not change any deployment
    decision.
  - This confirms the Lab 8 single-run observation (0.362 vs 0.396 ms),
    now with the statistics behind it.
- **Small student: ONNX Runtime is 2.2× faster.** This difference is 48×
  the larger run-to-run SD.
  - With 1.1 MFLOP per image, the student is dominated by per-call
    overhead: PyTorch's Python dispatch for each layer.
  - ONNX Runtime runs the whole graph in C++ with fused operators, so the
    overhead nearly disappears.
  - For the larger baseline, the actual arithmetic dominates. PyTorch's
    convolution path on Accelerate is at least as fast as ONNX Runtime's.
- **The general lesson:** "which runtime is faster" has no single answer.
  It depends on the model, and the answer must come with its run-to-run
  variation. Without the repeated processes, the baseline's 2.2% could not
  be told apart from noise.

## Tests

`tests/test_lab09.py`, 14 tests:

- the percentile function matches NumPy;
- percentile ordering and confidence intervals;
- the derived peak arithmetic;
- the Task 7 verdict rule, both a clear difference and noise;
- plateau detection, including the dip shape measured here;
- the scripts refuse to measure on battery and record conditions;
- each worker process really runs with the requested thread count;
- matmul and add workers;
- PyTorch and ONNX Runtime inference workers record their cold-start
  timings.

All pass.

## Limitations

- **Background load:** other apps used about 2 of 8 cores during every
  script (21–27% CPU at start), against the protocol. Medians and
  run-to-run spreads were small anyway (p50 within 2% across processes,
  throughput within ±1%), but the p99 tails (Task 2) and the 8-thread
  points (Task 4) were affected. A repeat with all apps closed would
  probably give a lower p99 and slightly better 8-thread scaling.
- **One machine**, macOS, CPU only. macOS cannot pin threads to particular
  cores or fix the clock frequency for a normal user.
- **Compute peak:** the NEON peak is derived, and the matmul ceiling
  comes from Apple's undocumented AMX unit. Neither is a published
  figure.
- **CNN arithmetic intensity is estimated** from the layer shapes, not
  measured with hardware counters (macOS gives no access to them without
  administrator rights).
- **Cold start:** the OS file cache cannot be emptied without
  administrator rights, so only the first process of the session shows a
  truly cold disk.
- **Energy:** CPU power was measured with powermetrics, but RAM is
  modelled, the counters are machine-wide (including background apps) and
  the 1-second sampling window is wider than short workloads. The totals
  are estimates (Task 6).

## Conclusions

1. **Protocol first pays off:**
   - fresh processes avoided the thread-pool trap from Lab 8;
   - repeated processes exposed an unstable p99 (0.297–0.472 ms) behind a
     stable p50 (0.293–0.299 ms);
   - the battery check stopped one invalid run.
2. **Latency:** p50 0.294 ms, p95 0.310 ms, p99 0.344 ms (pooled).
   Cold start is dominated by `import torch` (about 460–700 ms), not by
   the first inference (0.6–11 ms).
3. **Throughput** peaks at batch 8 (4,080 samples/s) and falls by 34% at
   batch 16, when PyTorch switches its convolution algorithm (to NNPACK).
4. **Threads:** at best 1.82× (batch 1) and 2.63× (batch 128) at 4
   threads. 8 threads are slower than 4, because of efficiency cores,
   synchronisation and background load.
5. **Roofline:**
   - matmul is compute-bound;
   - add is memory-bound (116 GB/s, 58% of the published 200 GB/s);
   - the small CNN is overhead-bound and runs far below both ceilings;
   - matmul reached 1,909 GFLOP/s, 2.8× the derived NEON peak, because
     Accelerate uses the AMX matrix unit.
6. **Energy:** CPU power measured with powermetrics; RAM modelled; totals
   are estimates. One 3-epoch training run ≈ 1.5 kJ and 0.27 g CO₂eq,
   equal to about 306,000 predictions.
7. **Runtimes:** ONNX Runtime is 2.2% *slower* for the baseline (real but
   negligible) and 2.2× *faster* for the small student (real and large).
   Both verdicts pass all three criteria.

## Reproducing

Plug in the charger and close other apps first (`protocol.md` §7). From
the repository root, with `P=lab06/.venv/bin/python`:

```bash
$P -m pytest lab09/tests -q
$P lab09/src/latency.py
$P lab09/src/throughput.py
$P lab09/src/threads.py
$P lab09/src/roofline.py
$P lab09/src/compare.py
$P lab09/src/energy.py
```

`throughput.py --replot` recomputes the plateau and redraws the plot from
the saved CSV without measuring again.

## Outputs

| File | Content |
|---|---|
| `protocol.md` | Task 1 |
| `results/conditions.csv` | Power, battery, load at each script start |
| `results/latency_summary.csv`, `latency_raw.csv`, `cold_start.csv`, `latency_histogram.png` | Task 2 |
| `results/throughput.csv`, `throughput.png` | Task 3 |
| `results/thread_scaling.csv`, `thread_scaling.png` | Task 4 |
| `results/roofline_matmul.csv`, `roofline_add.csv`, `roofline_classification.csv`, `roofline.png` | Task 5 |
| `results/energy.csv` | Task 6 |
| `results/runtime_compare.csv`, `runtime_compare_runs.csv`, `runtime_compare.png` | Task 7 |
| `results/versions.txt` | Package versions |
