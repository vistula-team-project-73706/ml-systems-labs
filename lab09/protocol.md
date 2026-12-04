# Lab 9 — Benchmark protocol

Written **before** any Lab 9 measurement was taken (Task 1). The scripts
follow it, and `results/conditions.csv` records the conditions of every
run so they can be checked against it.

Structure: the benchmark components checklist of Reddi, Chapter 12.4.

## 1. Problem definition

- **Workload:** single-sample inference (batch 1) of the Fashion-MNIST CNN
  from Labs 7 and 8 (TeacherCNN, 997,434 parameters, 8,355,744 MACs =
  16.7 MFLOP per image, test accuracy 0.9202).
- **Question:** how fast is one prediction, how stable is that speed, and
  how does speed change with batch size, thread count and runtime?
- **Out of scope:** accuracy (already measured in Labs 7 and 8: none of the
  settings here change the computed values), training speed (only for the
  energy estimate in Task 6), and GPU or Neural Engine execution.

## 2. Dataset (inputs)

- Real Fashion-MNIST test images, normalised as in Labs 3–8. Batch *b*
  uses the first *b* test images.
- The values do not change the amount of work for this dense CNN, but real
  images avoid any special case of random or constant inputs.

## 3. Model and runtimes

| Name | What | Source |
|---|---|---|
| PyTorch | `TeacherCNN`, float32, eager mode, `torch.inference_mode()` | `lab07/checkpoints/teacher.pt` |
| ONNX Runtime | The same model exported in Lab 8 (opset 17), `CPUExecutionProvider` | `lab08/onnx/baseline.onnx` |

Lab 8 showed that the two give the same predictions (largest logit
difference 6.68e-05).

## 4. Metrics

- **Latency:** wall-clock time of one `model(x)` call, from
  `time.perf_counter()`. Reported as **p50, p95 and p99** of the measured
  calls, plus mean and standard deviation. Not as a single number.
- **Cold start:** process start → `import torch` → model load → first call,
  each timed separately, in fresh processes.
- **Throughput:** batch size ÷ median batch latency, in samples per second.
- **Thread scaling:** speed-up = median time on 1 thread ÷ median time on
  *N* threads, plotted against ideal linear speed-up (*N*).
- **Roofline:** achieved FLOP/s of matrix multiplication (2n³ / time) and
  achieved memory bandwidth of element-wise add (3 × 4 × N / time),
  against the published or derived peaks of the CPU.
- **Energy and carbon:** CodeCarbon estimates (kWh, kg CO₂eq).

## 5. Benchmark harness (measurement rules)

| Rule | Value |
|---|---|
| Warm-up calls (discarded, but recorded for the cold-start analysis) | **10** |
| Measured repetitions per configuration | **100** |
| Random seed | **42** (`random`, NumPy, PyTorch) |
| Threads for Tasks 2, 3 and 7 | **1** |
| Threads for Task 4 | 1, 2, 4, 8 and max (= 8 logical CPUs on this machine) |
| One configuration per process | yes |
| Order of runtimes in Task 7 | alternating (A B B A …) |
| Independent repeats (fresh processes) for Tasks 2, 3, 4 and 7 | 5, 3, 3 and 10 |

**One configuration per process.** Lab 8 showed that
`torch.set_num_threads(1)` does not shrink a thread pool that has already
been created: after one 8-thread call, a "1-thread" run used 2.25 cores.
So every configuration runs in its own fresh Python process. The thread
count is set *before* the first model call, through
`torch.set_num_threads`, `OMP_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS`
(Apple Accelerate, used by PyTorch for matrix multiplication on this
machine), or ONNX Runtime's `intra_op_num_threads`.

**Repeats, not single runs.** Each configuration is run in several fresh
processes. The spread between those processes is the **run-to-run
variation**, and the comparisons in Tasks 3, 4 and 7 are judged against it.

## 6. System specification

- Apple MacBook Pro, **Apple M1 Pro**: 8 CPU cores (6 performance at up to
  3.2 GHz, 2 efficiency), 16 GB unified memory, macOS.
- Python 3.11.18, PyTorch 2.3.1 (BLAS: Apple Accelerate), ONNX Runtime
  1.18.0, NumPy 1.26.4, CodeCarbon 2.4.2 (full list in
  `results/versions.txt`).
- Environment: `lab06/.venv`.

## 7. Run rules (controlled conditions)

Before every measurement session:

1. **Plug in the charger.** The scripts read the power source with
   `pmset -g batt` and **refuse to run on battery**, because macOS lowers
   CPU performance on battery.
2. **Close other applications** (browser, IDE indexing, music, sync).
3. Leave the laptop idle for about a minute first, so the one-minute load
   average drops.
4. Do not touch the laptop while a script runs. Keep the lid open and
   ventilation clear.

Every script writes one row to `results/conditions.csv` when it starts:
time, power source, battery %, 1-minute load average and total CPU use
over one second. Rows with a load average above 2 are flagged.

## 8. Result interpretation

- **Report the spread, not only the centre:** percentiles, standard
  deviation, the range between processes.
- **Statistically honest comparison (Task 7):** a difference between
  runtimes is called real only if all three hold:
  1. Mann-Whitney U test on the per-process medians, p < 0.05;
  2. the 95% confidence intervals of the two means do not overlap;
  3. the difference is larger than twice the run-to-run standard deviation
     of either runtime.

  Otherwise the result is "no difference beyond run-to-run variation".
- **Roofline:** a workload is classified as compute-bound or memory-bound
  by its arithmetic intensity compared with the ridge point, and checked
  against which ceiling its achieved performance approaches.
- **Energy:** always labelled as an estimate, with the method used.

## 9. Known limitations, stated in advance

- One laptop, one operating system, CPU only.
- macOS does not let a normal user pin a process to particular cores or
  turn off frequency boost. The OS decides whether a thread runs on a
  performance or an efficiency core.
- The OS file cache cannot be emptied without administrator rights, so a
  "cold start" here is a cold *process*, not a cold disk.
- Apple does not publish a peak FLOP/s figure for the M1 Pro CPU. The
  compute peak is derived from the microarchitecture and labelled as
  derived. The 200 GB/s memory bandwidth is Apple's published figure.
- CodeCarbon cannot read power on macOS without administrator rights; see
  Task 6.
