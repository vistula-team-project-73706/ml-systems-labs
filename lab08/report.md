# Lab 8 — Quantization and Export

## Goal

Make the Lab 7 models smaller and cheaper with lower numerical precision,
then export them to a portable format:

1. Quantize a weight tensor by hand to see what is lost at 8, 4 and 2
   bits.
2. Apply post-training dynamic and static int8 quantization.
3. Export to ONNX and check it gives the same outputs.
4. Combine quantization with Lab 7's pruning and distillation, and choose
   a variant for Cloud, Edge, Mobile and TinyML.
5. Commit the individual-project baseline (Task 6).

Sections marked **Measured** contain numbers copied from the CSV and JSON
files in `results/` and `project/results/`. Sections marked
**Explanation** are my reasoning about those numbers.

## Environment

- Apple M1 Pro (ARM64), macOS, CPU only.
- Python 3.11.18, PyTorch 2.3.1, ONNX 1.16.1, ONNX Runtime 1.18.0 (the
  versions pinned in `requirements.txt`), in `lab06/.venv`.
- **Quantized backend: `qnnpack`.** It is PyTorch's int8 backend for ARM
  CPUs (Apple Silicon). `fbgemm` is the x86 backend for Intel/AMD, and
  `torch.backends.quantized.supported_engines` on this machine lists only
  `qnnpack`. `common.choose_backend()` picks the backend from the CPU type
  and every CSV records it.
- Models: the trained Lab 7 models (`lab07/checkpoints/`, git-ignored).
  The baseline is TeacherCNN (997,434 parameters, test accuracy 0.9202).
- **Latency:** batch 1, median of 200 calls after 20 warm-up calls, on
  1 CPU thread. Throughput: batch 128, 1 thread. ONNX Runtime uses
  `intra_op_num_threads=1`.

### A measurement fix that also explains Lab 7

`torch.set_num_threads(1)` does not shrink a thread pool that already
exists. I checked this on this machine:

| First call in the process | Batch-128 throughput, "1 thread" | CPU time / wall time |
|---|---:|---:|
| 1-thread call | 2,521 samples/s | 1.01 |
| 8-thread call, then switch to 1 thread | 3,605 samples/s | 2.25 |

After one 8-thread pass, a "1-thread" batch-128 run really used about 2.25
cores. Batch-1 latency was not affected. So all Lab 8 measurement scripts
switch to 1 thread *before* any model runs (`common.single_thread()`).
This is also why some Lab 7 batch-128 numbers measured inside the training
scripts were about 50% higher. The Lab 7 report is updated with this
cause.

## Task coverage

| Task | Marks | Requirement | Where | Evidence |
|---|---:|---|---|---|
| 1 | 20 | Quantize one tensor by hand, scale max\|W\|/127, zero-point 0; 8/4/2-bit MSE; per-tensor vs per-channel | `src/manual_quant.py` | `results/manual_quant.csv`, `manual_quant.png` |
| 2 | 20 | Post-training dynamic quantization: accuracy, size, latency, backend | `src/quantize.py` | `results/ptq_comparison.csv` |
| 3 | 20 | Static quantization calibrated on 500 random training images; why calibration must be representative | `src/quantize.py` | `results/ptq_comparison.csv`, `calibration_study.csv` |
| 4 | 20 | `torch.onnx.export`; outputs within 1e-4; ONNX Runtime latency | `src/export_onnx.py` | `results/onnx_validation.csv` |
| 5 | 20 | One table of baseline, pruned, distilled, dynamic, static, pruned+quant, distilled+quant; plots; deployment choice | `src/variants.py` | `results/variant_comparison.csv`, `variants.png` |
| 6 | 15 | Project milestone: data pipeline, trained baseline, `metrics.json` | `project/` | `project/results/metrics.json`, `project/models/baseline.pt` |

**Graded evidence:**

- manual quantization error analysis: Task 1;
- variant comparison: Task 5;
- ONNX validation: Task 4;
- project baseline committed: Task 6.

## Task 1: Manual quantization of one tensor

Method (`src/manual_quant.py`), symmetric with zero-point 0:

```
qmax  = 2^(bits-1) - 1          (127, 7, 1 for 8, 4, 2 bits)
scale = max(|W|) / qmax          per tensor, or per output channel
q     = clamp(round(W / scale), -qmax, qmax)
W_hat = q * scale
```

The main tensor is `conv3.weight` of the baseline (128 × 64 × 3 × 3 =
73,728 weights). `fc1.weight` (144 × 6,272) is done as well. For each case
the quantized tensor is put back into the model, with all other layers in
float32, and test accuracy is measured (float32 model: 0.9202).

**Measured** (`results/manual_quant.csv`):

| Tensor | Bits | Scaling | MSE | Max \|error\| | SQNR (dB) | Rounded to 0 | Levels used | Test acc |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| conv3 | 8 | per-tensor | 1.01e-06 | 0.00173 | 37.1 | 2.0% | 192 | 0.9199 |
| conv3 | 8 | per-channel | 3.75e-07 | 0.00173 | 41.4 | 1.2% | 250 | 0.9205 |
| conv3 | 4 | per-tensor | 3.30e-04 | 0.0314 | 12.0 | 37.1% | 14 | 0.9186 |
| conv3 | 4 | per-channel | 1.24e-04 | 0.0313 | 16.2 | 21.7% | 15 | 0.9189 |
| conv3 | 2 | per-tensor | 5.00e-03 | 0.220 | 0.2 | **99.4%** | 3 | **0.4004** |
| conv3 | 2 | per-channel | 3.89e-03 | 0.220 | 1.3 | 91.4% | 3 | 0.8841 |
| fc1 | 8 | per-tensor | 9.71e-07 | 0.00170 | 33.6 | 6.2% | 195 | 0.9203 |
| fc1 | 8 | per-channel | 2.86e-07 | 0.00170 | 38.9 | 1.6% | 255 | 0.9202 |
| fc1 | 4 | per-tensor | 2.41e-04 | 0.0309 | 9.6 | 63.9% | 14 | 0.9188 |
| fc1 | 4 | per-channel | 9.27e-05 | 0.0309 | 13.8 | 27.7% | 15 | 0.9200 |
| fc1 | 2 | per-tensor | 2.19e-03 | 0.216 | 0.0 | **99.9%** | 3 | 0.6939 |
| fc1 | 2 | per-channel | 1.96e-03 | 0.215 | 0.5 | 89.7% | 3 | 0.8884 |

![Manual quantization](results/manual_quant.png)

**Explanation:**

- **MSE grows about 300× from 8 to 4 bits** (3.30e-04 / 1.01e-06 for
  conv3). Each bit removed doubles the step size, so the error variance
  rises 4× per bit; four bits is 4⁴ = 256×. This matches the measured
  ratio.
- **8 bits is practically free**: SQNR 33–41 dB and accuracy within 0.0003
  of float32. 4 bits on one layer still costs at most 0.0016.
- **2 bits breaks per-tensor scaling.** The levels are only {−s, 0, +s}
  with s = max\|W\|. Most weights are far smaller than the largest one
  (histogram in the plot), so 99.4% of conv3 weights round to zero.
  SQNR falls to 0.2 dB (noise as large as the signal) and accuracy falls
  to 0.4004.
- **Per-channel scaling always helps**, because each output channel gets
  a scale that fits its own range. The smallest conv3 channel scale is
  0.000497 against 0.00347 for the whole tensor, 7× finer. The gain is
  small at 8 bits (accuracy is already at float level) but decisive at
  2 bits: 0.8841 instead of 0.4004 for conv3, and 0.8884 instead of 0.6939
  for fc1.
- The max \|error\| is the same for both scalings: it is half a step of
  the channel with the largest range, which has the same scale in both
  cases. Per-channel helps the *other* channels, which shows in the MSE.

## Task 2: Post-training dynamic quantization

`torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, torch.qint8)`:
the weights of both linear layers are stored as int8, and activations are
quantized on the fly with each batch's own range. PyTorch has no dynamic
quantization for Conv2d, so the three conv layers stay float32.

## Task 3: Post-training static quantization

FX graph mode, `get_default_qconfig_mapping("qnnpack")`:

1. `prepare_fx` fuses conv + ReLU and inserts observers.
2. 500 random training images (fixed seed) are run through the model to
   record activation ranges.
3. `convert_fx` makes all 3 conv and 2 linear layers int8, with a fixed
   scale and zero-point for every activation.

**Measured**, Tasks 2 and 3 (`results/ptq_comparison.csv`):

| Model | Backend | Int8 layers | Test acc | Size (MB) | Latency b1 (ms) | Throughput b128 (samples/s) |
|---|---|---|---:|---:|---:|---:|
| float32 | — | none | 0.9202 | 3.99 | **0.365** | 2,541 |
| dynamic int8 | qnnpack | 2 linear | 0.9201 | 1.28 | 1.999 | 2,323 |
| static int8 | qnnpack | 3 conv + 2 linear | 0.9201 | **1.01** | 4.107 | **3,168** |

**Explanation:**

- **Accuracy:** both lose only 0.0001. Task 1 showed 8 bits is almost
  lossless for these weights.
- **Size:** static is 4.0× smaller (every weight is int8). Dynamic is
  3.1× smaller, because fc1 holds 90% of the parameters but the conv
  weights stay float32.
- **Latency got worse, not better, on this CPU.**
  - At batch 1, static int8 is **11× slower** than float32 (4.11 vs
    0.365 ms) and dynamic int8 is 5.5× slower.
  - At batch 128, static int8 is 25% faster (3,168 vs 2,541 samples/s),
    while dynamic is still 9% slower.
  - Timing `conv1` alone in the static model gave 0.75 ms. That one
    layer costs twice the whole float32 model. conv1 has 1 input channel
    and 9 weights per filter, so there is almost no work to amortise the
    int8 kernel's fixed per-call cost (packing inputs, requantizing
    outputs).
  - The float32 path uses well-optimised dense kernels. qnnpack is
    tuned for small mobile ARM cores, not for the M1.
  - Dynamic quantization also has to measure each batch's range and
    quantize and dequantize the activations around every linear layer.
  - Note: `torch.profiler` reported only about 0.5 ms of operator CPU
    time per static-int8 call, while wall-clock time was 4.1 ms both
    inside and outside the profiler. I could not explain this difference,
    so I report wall-clock time, which is what a user waits for.
- **Conclusion for PyTorch on this machine:** int8 qnnpack is worth it for
  size, and for throughput at large batches. It is not worth it for batch-1
  latency. ONNX Runtime's int8 (Task 5) behaves differently.

### Why the calibration set must represent real data

Static quantization fixes a scale and zero-point for every activation,
from the ranges seen during calibration. At inference, a value outside the
calibrated range is **clipped**. A range that is too wide wastes the 256
available levels, so the steps are coarse. The calibration data must
therefore produce the same activation ranges as real inputs.

**Measured** (`results/calibration_study.csv`), the same static
quantization calibrated on different data. "Input range" is the range the
quantized model can represent at its input. Real normalised Fashion-MNIST
pixels lie between −0.81 (background) and 2.02 (white).

| Calibration set | Images | Test acc | Drop vs float32 | Input scale | Input range |
|---|---:|---:|---:|---:|---|
| 500 random training images (seed 42) | 500 | 0.9201 | 0.0001 | 0.0111 | −0.81 … 2.02 |
| 500 random training images (seed 1) | 500 | 0.9198 | 0.0004 | 0.0111 | −0.81 … 2.02 |
| 500 random training images (seed 2) | 500 | 0.9205 | −0.0003 | 0.0111 | −0.81 … 2.02 |
| 50 random training images | 50 | 0.9196 | 0.0006 | 0.0111 | −0.81 … 2.02 |
| 500 images of one class (Bag) | 500 | 0.9194 | 0.0008 | 0.0111 | −0.81 … 2.02 |
| 500 Gaussian-noise images | 500 | 0.9201 | 0.0001 | 0.0322 | −4.12 … 4.09 |
| 500 blank (background-only) images | 500 | **0.5986** | **0.3216** | 0.0032 | −0.81 … **0.00** |

**Explanation:**

- **Too narrow is catastrophic.** Blank images never show a bright pixel,
  so the input range ends at 0.0 and every pixel of the actual garment is
  clipped to the background value. Deeper layers are calibrated on the
  same empty inputs. Accuracy falls by 32 points.
- **Too wide costs resolution.** Noise makes the input range 3× wider
  (scale 0.0322 instead of 0.0111). Real pixels then use only about 88 of
  the 256 levels. Here that still cost nothing (0.9201), because this
  small model on clean 28 × 28 images tolerates coarse steps. With fewer
  bits, or a more sensitive model, wasted levels show up as lost accuracy
  (compare 4 bits in Task 1).
- **Real images give stable results.** Three different random draws of
  500 images give the same ranges and accuracies within ±0.0004. Even 50
  images or one class are enough *for this dataset*, because every
  Fashion-MNIST image has the same background and the same range of
  pixel values.
- That last point does not carry over to real deployments. For the
  waste-photo project, lighting, backgrounds and colours vary by class
  and by camera. A calibration set of only bright indoor photos, or
  only one class, would set ranges that clip real outdoor photos. So the
  calibration subset must be drawn randomly from the real training
  distribution, as in Task 3.

## Task 4: ONNX export and validation

`torch.onnx.export` with opset 17 and a dynamic batch dimension, then
`onnx.checker.check_model`. Each model's logits for all 10,000 test images
are compared between PyTorch and ONNX Runtime (CPUExecutionProvider).

**Measured** (`results/onnx_validation.csv`):

| Model | ONNX file (MB) | Max \|logit diff\| | Within 1e-4 | Same predictions | Test acc torch / ONNX | Latency b1 torch (ms) | Latency b1 ONNX RT (ms) | Throughput b128 ONNX RT |
|---|---:|---:|---|---:|---|---:|---:|---:|
| Baseline | 3.99 | 6.68e-05 | yes | 100% | 0.9202 / 0.9202 | 0.362 | 0.396 | 3,049 |
| Structured pruned 50% | 1.91 | 3.24e-05 | yes | 100% | 0.9268 / 0.9268 | 0.201 | **0.146** | 9,297 |
| Plain student | 0.42 | 1.72e-05 | yes | 100% | 0.9099 / 0.9099 | 0.151 | **0.070** | 18,078 |
| Distilled student | 0.42 | 2.86e-05 | yes | 100% | 0.9061 / 0.9061 | 0.151 | **0.070** | 18,088 |

**Explanation:**

- **All four exports are correct.** The largest difference over 100,000
  logits per model is 6.68e-05, below the 1e-4 tolerance, and every one
  of the 10,000 predictions matches.
- The tiny differences are float32 rounding: ONNX Runtime fuses and
  reorders operations, so sums are added in a different order. Larger
  models accumulate more rounding, which is why the baseline has the
  largest difference.
- **ONNX Runtime is faster for the smaller models**: 2.2× for the
  students (0.070 vs 0.151 ms) and 1.4× for the pruned model. The fixed
  per-call overhead of PyTorch's eager Python dispatch dominates when the
  model is small. For the baseline, PyTorch is 9% faster at batch 1, but
  ONNX Runtime is 20% faster at batch 128 (3,049 vs 2,541).

## Task 5: Variant comparison

All static quantization is calibrated on the same 500 training images.
The two ONNX Runtime int8 variants use `onnxruntime.quantization.
quantize_static` (QDQ format, per-channel int8 weights, uint8
activations).

**Measured** (`results/variant_comparison.csv`; ★ = the seven the lab
asks for):

| Variant | Runtime | Precision | Params | Test acc | Size (MB) | gzip (MB) | Latency b1 (ms) | Throughput b128 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| ★ baseline | PyTorch | fp32 | 997,434 | 0.9202 | 3.99 | 3.71 | 0.365 | 2,544 |
| ★ pruned (structured 50%) | PyTorch | fp32 | 476,474 | 0.9268 | 1.91 | 1.78 | 0.202 | 6,491 |
| pruned (global 90%) | PyTorch | fp32 | 997,434 | 0.9275 | 3.99 | 0.76 | 0.365 | 2,546 |
| ★ distilled | PyTorch | fp32 | 105,866 | 0.9061 | 0.43 | 0.40 | 0.151 | 9,061 |
| ★ dynamic quant | PyTorch | int8 dyn. | 997,434 | 0.9201 | 1.28 | 1.00 | 2.111 | 2,308 |
| ★ static quant | PyTorch | int8 static | 997,434 | 0.9201 | 1.01 | 0.73 | 4.131 | 3,168 |
| pruned + dynamic quant | PyTorch | int8 dyn. | 476,474 | 0.9269 | 0.55 | 0.43 | 1.744 | 5,594 |
| ★ pruned + static quant | PyTorch | int8 static | 476,474 | 0.9275 | 0.48 | 0.36 | 3.840 | 8,550 |
| pruned 90% + static quant | PyTorch | int8 static | 997,434 | 0.9269 | 1.01 | **0.19** | 4.119 | 3,153 |
| distilled + dynamic quant | PyTorch | int8 dyn. | 105,866 | 0.9063 | 0.12 | 0.09 | 1.628 | 7,954 |
| ★ distilled + static quant | PyTorch | int8 static | 105,866 | 0.9063 | **0.11** | **0.08** | 2.998 | 14,333 |
| ONNX baseline | ONNX RT | fp32 | 997,434 | 0.9202 | 3.99 | 3.71 | 0.395 | 3,040 |
| ONNX baseline int8 | ONNX RT | int8 static | 997,434 | 0.9195 | 1.01 | 0.90 | 0.250 | 4,324 |
| ONNX pruned | ONNX RT | fp32 | 476,474 | 0.9268 | 1.91 | 1.78 | 0.146 | 9,250 |
| ONNX pruned int8 | ONNX RT | int8 static | 476,474 | 0.9265 | 0.49 | 0.44 | **0.106** | 11,034 |
| ONNX distilled | ONNX RT | fp32 | 105,866 | 0.9061 | 0.42 | 0.40 | **0.070** | **18,025** |
| ONNX distilled int8 | ONNX RT | int8 static | 105,866 | 0.9052 | 0.12 | 0.10 | 0.073 | 16,301 |

![Accuracy vs latency and size](results/variants.png)

**Explanation:**

- **Quantization and compression stack for size.** Pruned + static int8
  is 0.48 MB (8.2× smaller than the baseline) and keeps the best accuracy
  (0.9275). Distilled + static int8 is 0.11 MB (36× smaller) at 0.9063.
  Unstructured 90% pruning + int8 is 1.01 MB on disk, but gzip shrinks it
  to 0.19 MB because most bytes are zeros.
- **Quantization did not cost accuracy anywhere.** Every int8 variant is
  within 0.001 of its float32 source. The largest loss is ONNX distilled
  int8 (−0.0009).
- **Whether int8 is faster depends on the runtime:**
  - PyTorch qnnpack int8 is slower at batch 1 for every model (Task 3
    explains why).
  - ONNX Runtime int8 is faster for the baseline (0.250 vs 0.395 ms) and
    the pruned model (0.106 vs 0.146 ms).
  - For the distilled student, ONNX Runtime int8 is slightly *slower*
    than its fp32 version (0.073 vs 0.070 ms). The model is so small that
    the extra quantize / dequantize steps cost as much as the cheaper
    arithmetic saves.
- **Structured pruning is the only compression that helps at every
  level:** fewer parameters, less compute, lower latency in both runtimes,
  and it combines well with int8.

### Which variant to deploy

| Target | Typical constraint | Choice | Why |
|---|---|---|---|
| **Cloud** | Throughput and accuracy; size irrelevant | **ONNX pruned, fp32** | Highest accuracy class (0.9268), 9,250 samples/s per thread, no quantization risk. int8 (11,034/s) is an option if cost per request matters more than the last 0.0003 of accuracy. |
| **Edge** (gateway, single-board computer) | Modest CPU, a few MB to spare, low latency | **ONNX pruned, int8** | 0.106 ms (fastest model with ≥ 0.926 accuracy), 0.49 MB, only −0.0003 accuracy. ONNX Runtime runs on ARM and x86 Linux. |
| **Mobile** | App size, battery, latency on a phone CPU | **ONNX pruned, int8** | Same reasons. 0.49 MB is small for an app, and the 2.1 points it keeps over the distilled student are worth more than saving 0.37 MB. ONNX Runtime Mobile can run it. |
| **TinyML** (microcontroller, about 256 KB–1 MB flash, no OS) | Weights must fit in flash, integer-only maths | **distilled + static int8** | The only variant small enough: 105,866 int8 weights ≈ 0.11 MB, and the largest activation (16 × 28 × 28 int8) is 12.5 KB. It would need converting to a microcontroller runtime (e.g. TFLite Micro), which I did not test. |

What I would *not* deploy on this CPU: any PyTorch qnnpack int8 model for
batch-1 use. They are 8–41× slower than the ONNX Runtime versions of the
same models.

## Task 6: Individual project milestone

Project: **offline waste-type classification** from a phone photo
(`lab06/proposal.md`). Everything is in `project/`; see `project/README.md`.

**Data pipeline** (`project/src/pipeline.py`, Lab 4 style, one command):

- **Ingest.** Download TrashNet `dataset-resized.zip` (42.8 MB, MIT
  licence) once to `data/trashnet/` (git-ignored). Check it against the
  SHA256 pinned in the config, then extract only the class folders of
  images, rejecting absolute paths, `..` and other files.
- **Validate** (`project/results/validation_report.md`):
  - 2,527 images, all decode, all 512 × 384 RGB.
  - 6 classes, from 5.4% (trash, 137) to 23.5% (paper, 594).
- **A real data problem found:** 3 photos appear in two classes with
  identical bytes:
  - glass115 = metal91;
  - glass176 = plastic152;
  - glass389 = plastic332.

  Their labels cannot be trusted, so all 6 files are removed before
  splitting. 2,521 images remain.
- **Split:** 70 / 15 / 15, stratified, seed 42 (1,764 / 378 / 379), so the
  same photo cannot be in two splits. `split_manifest.csv` lists every
  image with its split and SHA256. `data_config.yaml` stores the zip and
  manifest hashes.

**Baseline** (`project/src/train_baseline.py`):

- MobileNetV3-Small with ImageNet weights and a new 6-class output layer.
- Fine-tuned for 15 epochs with AdamW (lr 5e-4, cosine schedule), batch
  32, 224 × 224 crops and light augmentation.
- The epoch with the best validation macro F1 is kept (epoch 11, 0.9110).
- Logged to MLflow (`project/mlruns`, git-ignored).

**Measured** (`project/results/metrics.json`, test split, 379 images):

| Metric | Value | Proposal target | Met? |
|---|---:|---:|---|
| Test macro F1 | **0.8973** | ≥ 0.85 | yes |
| Test accuracy | 0.9050 | — | — |
| Latency, batch 1, 1 thread (median) | 16.8 ms | ≤ 50 ms | yes |
| Model file | **6.23 MB** | ≤ 5 MB | **no** |
| Parameters | 1,524,006 | — | — |
| Training time (CPU) | 2,267 s | — | — |

| Class | Precision | Recall | F1 | Test images |
|---|---:|---:|---:|---:|
| cardboard | 0.918 | 0.918 | 0.918 | 61 |
| glass | 0.872 | 0.907 | 0.889 | 75 |
| metal | 0.855 | 0.952 | 0.901 | 62 |
| paper | 0.925 | 0.966 | 0.945 | 89 |
| plastic | 0.937 | 0.819 | 0.874 | 72 |
| trash | 1.000 | **0.750** | 0.857 | 20 |

**Explanation:**

- The baseline meets the quality and latency targets but **not the size
  target** (6.23 MB > 5 MB). That is the expected starting point: the
  proposal plans int8 quantization to reach it, and Tasks 2–5 suggest it
  will work. Int8 cuts weights about 4×, to about 1.6 MB, with almost no
  loss of accuracy.
- The weakest classes are **trash** (recall 0.75: 5 of 20 test images
  were missed) and **plastic** (recall 0.82). Plastic is mostly confused
  with glass (7 of 72), since both are often clear and shiny. Trash is the
  smallest class (5.4%) and the most mixed. This matches the risks in the
  proposal. Possible next steps: a class-weighted loss and more trash
  examples.
- Training overfits (train accuracy 0.99 against validation 0.91), so
  keeping the best validation epoch matters. The test split has only 379
  images (20 trash), so per-class numbers carry large uncertainty.
- The 8-thread latency (37.5 ms) is *higher* than the 1-thread latency
  (16.8 ms). For one small image, the cost of coordinating 8 threads is
  larger than the work it splits.

## Tests

- `lab08/tests/test_quantization.py`, 18 tests:
  - quantization ranges, the half-step error bound and zero-point 0;
  - 2-bit gives only −1, 0 and +1;
  - error grows as bits shrink;
  - per-channel shapes, and per-channel beats per-tensor;
  - an all-zero channel;
  - the backend choice;
  - dynamic and static quantization;
  - a deterministic calibration subset;
  - ONNX agreement within 1e-4, a dynamic batch, and that ONNX int8 is
    smaller.
- `project/tests/test_project.py`, 9 tests:
  - config overrides and the proposal targets;
  - unsafe zip entries are rejected;
  - cross-class duplicates and broken images are detected;
  - deduplication;
  - the split is stratified and deterministic;
  - no leakage in the real manifest;
  - model output shape;
  - classification metrics.

All pass. Run each folder separately, because Lab 7 and Lab 8 both have a
`common.py` module.

## Limitations

- **One machine (M1 Pro), CPU only, 1 thread.** The fbgemm backend (x86)
  was not available to test. On an Intel/AMD CPU, PyTorch int8 often *is*
  faster than float32, so the qnnpack slowdown is specific to this
  backend and these small layers.
- **One run per configuration.** Accuracy differences under about 0.005
  are within noise.
- The ONNX Runtime int8 models use a different quantization tool than the
  PyTorch int8 models, so their accuracies are not exactly comparable.
- **Deployment choices are reasoned, not measured** on real cloud, edge,
  phone or microcontroller hardware. In particular, the TinyML variant was
  not converted to a microcontroller runtime.
- The project baseline was trained once (seed 42). The test set is small,
  so the per-class metrics are rough.

## Conclusions

1. **8-bit quantization is almost free in accuracy**: every int8 model is
   within 0.001 of float32. Going below 8 bits needs per-channel scales:
   at 2 bits, per-channel kept 0.88 accuracy where per-tensor fell to 0.40.
2. **Calibration data must cover the real input range.** Blank
   calibration images clipped real inputs and cost 32 points of accuracy.
3. **Smaller is not automatically faster.** PyTorch qnnpack int8 was
   5–20× slower at batch 1 on this CPU, while ONNX Runtime int8 was 1.4–
   1.6× faster for the larger models. The runtime matters as much as the
   precision.
4. **ONNX export is exact** (max difference 6.68e-05 < 1e-4, 100% same
   predictions) and ONNX Runtime was the fastest runtime for small models.
5. **Best overall:** structured pruning + int8 in ONNX Runtime (0.9265
   accuracy, 0.49 MB, 0.106 ms). For a microcontroller: the distilled
   student in int8 (0.11 MB).
6. **The project baseline is committed**: macro F1 0.897 and 16.8 ms meet
   the targets. Its 6.23 MB does not meet the size target yet, which is
   what the planned quantization is for.

## Reproducing

From the repository root, with `P=lab06/.venv/bin/python`. The Lab 7
models must exist in `lab07/checkpoints/`.

```bash
$P -m pytest lab08/tests -q
$P -m pytest project/tests -q
$P lab08/src/manual_quant.py
$P lab08/src/quantize.py
$P lab08/src/export_onnx.py
$P lab08/src/variants.py
$P project/src/pipeline.py
$P project/src/train_baseline.py
```

## Outputs

| File | Content |
|---|---|
| `results/manual_quant.csv`, `manual_quant.png` | Task 1 |
| `results/ptq_comparison.csv` | Tasks 2 and 3 |
| `results/calibration_study.csv` | Task 3, calibration data study |
| `results/onnx_validation.csv` | Task 4 |
| `results/variant_comparison.csv`, `variants.png` | Task 5 |
| `project/results/metrics.json` | Task 6, baseline metrics |
| `project/models/baseline.pt` | Task 6, trained baseline (6.2 MB) |
| `project/results/validation_report.md`, `split_manifest.csv`, `data_config.yaml` | Task 6, data pipeline |
| `project/results/history.csv`, `confusion_matrix.png` | Task 6, training curve and errors |
