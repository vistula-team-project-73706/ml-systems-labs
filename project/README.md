# Individual project — Offline waste classification

**Student:** Aron Palamoottil Biju (73706)
**Proposal:** [`lab06/proposal.md`](../lab06/proposal.md)

The project classifies the type of waste (cardboard, glass, metal, paper,
plastic, trash) from one phone photo, offline, within 50 ms and 5 MB.

## Status: baseline milestone (Lab 8, Task 6)

| Metric (test split, 379 images) | Value | Target | Met? |
|---|---:|---:|---|
| Macro F1 | 0.8973 | ≥ 0.85 | yes |
| Accuracy | 0.9050 | — | — |
| Latency, batch 1, 1 CPU thread (M1 Pro) | 16.8 ms | ≤ 50 ms | yes |
| Model size | 6.23 MB | ≤ 5 MB | **not yet** |

All numbers are in [`results/metrics.json`](results/metrics.json). The
next step is int8 quantization to get under 5 MB (proposal, section 5).

## Layout

| Path | Content |
|---|---|
| `configs/baseline.yaml` | The single run config (data, model, training, targets) |
| `src/pipeline.py` | Data pipeline: download, SHA256 check, safe extract, validate, de-duplicate, stratified split |
| `src/data.py` | Dataset and transforms from the split manifest |
| `src/train_baseline.py` | Fine-tune MobileNetV3-Small, evaluate, measure, write `metrics.json`, log to MLflow |
| `src/config.py` | Config loading with `--set key=value` overrides |
| `tests/test_project.py` | 9 tests |
| `models/baseline.pt` | Trained baseline weights (state_dict) |
| `results/` | `metrics.json`, `history.csv`, `confusion_matrix.png`, `validation_report.md`, `split_manifest.csv`, `data_config.yaml` |

## Data

- **TrashNet**, `dataset-resized` (Thung & Yang, 2016), MIT licence:
  2,527 RGB photos, 512 × 384, 6 classes. Downloaded by the pipeline to
  `data/trashnet/`, which is git-ignored, and checked against a pinned
  SHA256.
- Validation found 3 photos stored in two classes with identical bytes:
  glass115 = metal91, glass176 = plastic152, glass389 = plastic332. All 6
  files are removed before the split, because their label is unknown.
- Split: 70 / 15 / 15, stratified by class, seed 42 (1,764 / 378 / 379
  images). Every image's split and SHA256 are in
  `results/split_manifest.csv`.

## Reproducing

From the repository root:

```bash
P=lab06/.venv/bin/python
$P project/src/pipeline.py
$P project/src/train_baseline.py
$P -m pytest project/tests -q
```

`pipeline.py` takes about 20 seconds. `train_baseline.py` takes about 38
minutes on the M1 Pro CPU (15 epochs, about 150 s each).
