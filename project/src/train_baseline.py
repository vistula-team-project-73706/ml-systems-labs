"""
Project baseline: MobileNetV3-Small fine-tuned on TrashNet

    python project/src/train_baseline.py
    python project/src/train_baseline.py --set train.epochs=20 train.lr=0.001

Needs project/results/split_manifest.csv from pipeline.py.

What it does:
    - starts from torchvision's ImageNet weights (IMAGENET1K_V1) and
      replaces the last layer with a 6-class layer
    - fine-tunes the whole network with AdamW and a cosine schedule
    - keeps the epoch with the best validation macro F1
    - evaluates that model once on the test split
    - measures size and CPU latency against the proposal's targets
    - logs params, metrics and artifacts to MLflow (project/mlruns, git-ignored)

Outputs:
    project/models/baseline.pt           the trained weights (state_dict)
    project/results/metrics.json         all test and systems metrics
    project/results/history.csv          one row per epoch
    project/results/confusion_matrix.png
"""

import argparse
import copy
import csv
import io
import json
import random
import statistics
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DEFAULT_CONFIG, MANIFEST, MODELS_DIR, RESULTS_DIR, flatten, load_config, resolve
from data import make_loaders
from pipeline import read_manifest, sha256_file


# ============================================================
# 1. MODEL
# ============================================================

def build_model(cfg, pretrained=True):
    if cfg["model"]["name"] != "mobilenet_v3_small":
        raise ValueError(f"unknown model {cfg['model']['name']!r}")
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights, dropout=cfg["model"]["dropout"])
    last = model.classifier[-1]
    model.classifier[-1] = nn.Linear(last.in_features, len(cfg["data"]["classes"]))
    return model


# ============================================================
# 2. TRAINING AND EVALUATION
# ============================================================

def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(model, loader, optimizer, label_smoothing):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        optimizer.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits, y, label_smoothing=label_smoothing)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
    return total_loss / total, correct / total


@torch.no_grad()
def predict(model, loader):
    model.eval()
    labels, preds, loss, n = [], [], 0.0, 0
    for x, y in loader:
        logits = model(x)
        loss += F.cross_entropy(logits, y, reduction="sum").item()
        n += len(y)
        labels += y.tolist()
        preds += logits.argmax(1).tolist()
    return labels, preds, loss / n


def classification_metrics(labels, preds, classes):
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, labels=list(range(len(classes))), zero_division=0)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        "per_class": {c: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
                      for c, p, r, f, s in zip(classes, precision, recall, f1, support)},
        "confusion_matrix": confusion_matrix(labels, preds, labels=list(range(len(classes)))).tolist(),
    }


# ============================================================
# 3. SYSTEMS METRICS
# ============================================================

def size_mb(model):
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.getbuffer().nbytes / 1e6


def latency_ms(model, image_size, threads, warmup, runs):
    """Median and p90 latency for one image (batch 1)."""

    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        model.eval()
        x = torch.randn(1, 3, image_size, image_size)
        with torch.inference_mode():
            for _ in range(warmup):
                model(x)
            times = []
            for _ in range(runs):
                start = time.perf_counter()
                model(x)
                times.append((time.perf_counter() - start) * 1000)
    finally:
        torch.set_num_threads(previous)
    times.sort()
    return statistics.median(times), times[int(0.9 * (len(times) - 1))]


def plot_confusion(matrix, classes, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, value, ha="center", va="center",
                    color="white" if value > max(map(max, matrix)) / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Baseline, test split")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ============================================================
# 4. MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    classes = cfg["data"]["classes"]
    set_seeds(cfg["experiment"]["seed"])
    train_loader, val_loader, test_loader = make_loaders(cfg, read_manifest(MANIFEST))

    model = build_model(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"],
                                  weight_decay=cfg["train"]["weight_decay"])
    epochs = cfg["train"]["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    mlflow.set_tracking_uri(resolve(cfg["experiment"]["tracking_uri"]).as_uri())
    mlflow.set_experiment(cfg["experiment"]["mlflow_experiment"])
    with mlflow.start_run(run_name=cfg["experiment"]["name"]):
        mlflow.log_params(flatten(cfg))
        mlflow.log_param("manifest_sha256", sha256_file(MANIFEST))

        history, best_f1, best_state, best_epoch = [], -1.0, None, 0
        start = time.perf_counter()
        for epoch in range(1, epochs + 1):
            epoch_start = time.perf_counter()
            train_loss, train_acc = train_one_epoch(model, train_loader, optimizer,
                                                    cfg["train"]["label_smoothing"])
            labels, preds, val_loss = predict(model, val_loader)
            val = classification_metrics(labels, preds, classes)
            row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "train_loss": train_loss,
                   "train_accuracy": train_acc, "val_loss": val_loss, "val_accuracy": val["accuracy"],
                   "val_macro_f1": val["macro_f1"], "epoch_seconds": time.perf_counter() - epoch_start}
            scheduler.step()
            history.append(row)
            mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
            print(f"epoch {epoch:2d}/{epochs}  loss {train_loss:.4f}  train_acc {train_acc:.4f}  "
                  f"val_acc {val['accuracy']:.4f}  val_F1 {val['macro_f1']:.4f}  "
                  f"{row['epoch_seconds']:.0f}s", flush=True)
            if val["macro_f1"] > best_f1:
                best_f1, best_epoch, best_state = val["macro_f1"], epoch, copy.deepcopy(model.state_dict())
        train_seconds = time.perf_counter() - start

        model.load_state_dict(best_state)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODELS_DIR / "baseline.pt"
        torch.save(model.state_dict(), model_path)

        labels, preds, test_loss = predict(model, test_loader)
        test = classification_metrics(labels, preds, classes)
        ev = cfg["evaluation"]
        lat_1, lat_1_p90 = latency_ms(model, cfg["data"]["image_size"], ev["latency_threads"],
                                      ev["latency_warmup"], ev["latency_runs"])
        lat_all, _ = latency_ms(model, cfg["data"]["image_size"], torch.get_num_threads(),
                                ev["latency_warmup"], ev["latency_runs"])
        model_mb = model_path.stat().st_size / 1e6
        targets = cfg["targets"]

        metrics = {
            "model": "mobilenet_v3_small, ImageNet weights, fine-tuned",
            "dataset": "TrashNet dataset-resized, test split",
            "manifest_sha256": sha256_file(MANIFEST),
            "test_images": len(labels),
            "best_epoch": best_epoch,
            "epochs": epochs,
            "train_seconds": train_seconds,
            "best_val_macro_f1": best_f1,
            "test_accuracy": test["accuracy"],
            "test_macro_f1": test["macro_f1"],
            "test_loss": test_loss,
            "per_class": test["per_class"],
            "confusion_matrix": {"labels": classes, "rows_true_cols_predicted": test["confusion_matrix"]},
            "parameters": sum(p.numel() for p in model.parameters()),
            "model_file_mb": model_mb,
            "latency_ms_batch1_1thread_median": lat_1,
            "latency_ms_batch1_1thread_p90": lat_1_p90,
            f"latency_ms_batch1_{torch.get_num_threads()}threads_median": lat_all,
            "hardware": "Apple M1 Pro CPU",
            "torch_version": torch.__version__,
            "targets": targets,
            "meets_targets": {
                "macro_f1": test["macro_f1"] >= targets["macro_f1"],
                "latency_ms": lat_1 <= targets["latency_ms"],
                "size_mb": model_mb <= targets["size_mb"],
            },
        }

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
        with open(RESULTS_DIR / "history.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        plot_confusion(test["confusion_matrix"], classes, RESULTS_DIR / "confusion_matrix.png")

        mlflow.log_metrics({"test_accuracy": test["accuracy"], "test_macro_f1": test["macro_f1"],
                            "latency_ms_batch1": lat_1, "model_file_mb": model_mb})
        for name in ["metrics.json", "history.csv", "confusion_matrix.png"]:
            mlflow.log_artifact(str(RESULTS_DIR / name))

    print(json.dumps({k: metrics[k] for k in ["test_accuracy", "test_macro_f1", "model_file_mb",
                                              "latency_ms_batch1_1thread_median", "meets_targets"]},
                     indent=2))


if __name__ == "__main__":
    main()
