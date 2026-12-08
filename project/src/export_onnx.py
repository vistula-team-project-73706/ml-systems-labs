"""
Export the project baseline (MobileNetV3-Small, project/models/baseline.pt) to ONNX
for the deployed prototype (Lab 10 milestone).

    lab06/.venv/bin/python project/src/export_onnx.py

Writes project/models/baseline.onnx (git-ignored: it is rebuilt from the committed
baseline.pt) and project/results/onnx_export.json with the PyTorch-vs-ONNX check
on 32 test images (largest logit difference must be < 1e-4).
"""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import MANIFEST, MODELS_DIR, RESULTS_DIR, load_config
from data import ManifestDataset, build_transforms
from pipeline import read_manifest
from train_baseline import build_model

TOLERANCE = 1e-4


def main():
    cfg = load_config()
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(torch.load(MODELS_DIR / "baseline.pt"))
    model.eval()
    path = MODELS_DIR / "baseline.onnx"
    torch.onnx.export(model, torch.zeros(1, 3, 224, 224), str(path), input_names=["image"],
                      output_names=["logits"], dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17)

    rows = [r for r in read_manifest(MANIFEST) if r["split"] == "test"][:32]
    dataset = ManifestDataset(rows, cfg["data"]["classes"], build_transforms(cfg, train=False))
    x = torch.stack([dataset[i][0] for i in range(len(dataset))])
    with torch.no_grad():
        expected = model(x).numpy()
    got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(["logits"], {"image": x.numpy()})[0]
    diff = float(np.abs(expected - got).max())
    result = {"onnx_file_mb": path.stat().st_size / 1e6, "opset": 17, "images_checked": len(rows),
              "max_abs_logit_diff": diff, "within_1e-4": diff < TOLERANCE,
              "same_predictions": bool((expected.argmax(1) == got.argmax(1)).all())}
    (RESULTS_DIR / "onnx_export.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
