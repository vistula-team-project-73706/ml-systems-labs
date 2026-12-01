"""Project tests: config, data pipeline (ingest, validate, split), model and metrics."""

import sys
import zipfile
from collections import Counter
from pathlib import Path

import pytest
import torch
from PIL import Image

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import pipeline
from config import MANIFEST, apply_override, load_config
from train_baseline import build_model, classification_metrics

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


# ---------- config ----------

def test_config_override_and_unknown_key():
    cfg = load_config(overrides=["train.epochs=3", "train.lr=0.01"])
    assert cfg["train"]["epochs"] == 3
    assert cfg["train"]["lr"] == 0.01
    with pytest.raises(KeyError):
        apply_override(cfg, "train.epoch=3")


def test_config_has_proposal_targets():
    targets = load_config()["targets"]
    assert targets == {"macro_f1": 0.85, "latency_ms": 50, "size_mb": 5}


# ---------- ingest ----------

def test_safe_members_rejects_unsafe_and_unrelated_files(tmp_path):
    path = tmp_path / "data.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("dataset-resized/glass/glass1.jpg", b"x")
        z.writestr("dataset-resized/../evil/glass2.jpg", b"x")
        z.writestr("__MACOSX/dataset-resized/glass/._glass1.jpg", b"x")
        z.writestr("dataset-resized/glass/notes.txt", b"x")
        z.writestr("dataset-resized/dog/dog1.jpg", b"x")
    with zipfile.ZipFile(path) as z:
        names = [(label, name) for _, label, name in pipeline.safe_members(z, CLASSES)]
    assert names == [("glass", "glass1.jpg")]


# ---------- validate and split ----------

def make_images(root, spec):
    """spec: {label: [(name, colour), ...]}. Same colour -> identical bytes."""

    for label, items in spec.items():
        (root / label).mkdir(parents=True, exist_ok=True)
        for name, colour in items:
            Image.new("RGB", (8, 8), colour).save(root / label / name, format="JPEG", quality=95)


def records_for(tmp_path, spec, monkeypatch):
    monkeypatch.setattr(pipeline, "REPO_ROOT", tmp_path)
    make_images(tmp_path / "images", spec)
    return pipeline.scan(tmp_path / "images", CLASSES)


def test_validate_finds_cross_class_duplicates_and_bad_images(tmp_path, monkeypatch):
    spec = {c: [(f"{c}{i}.jpg", (i * 40, 10 * j, 5)) for i in range(3)] for j, c in enumerate(CLASSES)}
    spec["glass"].append(("glass_dup.jpg", (0, 20, 5)))  # same colour, so same bytes, as metal0
    records_for(tmp_path, spec, monkeypatch)
    (tmp_path / "images" / "paper" / "broken.jpg").write_bytes(b"not an image")
    records = pipeline.scan(tmp_path / "images", CLASSES)

    report = pipeline.validate(records, CLASSES)
    assert not report["checks"]["all_images_decode"]
    assert not report["warnings"]["no_cross_class_duplicates"]
    assert report["removed_conflicting_labels"] == 2


def test_deduplicate_drops_conflicts_and_keeps_one_same_class_copy():
    records = [
        {"path": "a/1", "label": "glass", "sha256": "h1", "decodes": True, "known_class": True},
        {"path": "a/2", "label": "glass", "sha256": "h1", "decodes": True, "known_class": True},
        {"path": "b/1", "label": "glass", "sha256": "h2", "decodes": True, "known_class": True},
        {"path": "b/2", "label": "metal", "sha256": "h2", "decodes": True, "known_class": True},
        {"path": "c/1", "label": "paper", "sha256": "h3", "decodes": False, "known_class": True},
        {"path": "d/1", "label": "paper", "sha256": "h4", "decodes": True, "known_class": True},
    ]
    kept = pipeline.deduplicate(records)
    assert [r["path"] for r in kept] == ["a/1", "d/1"]


def fake_records(n_per_class):
    return [{"path": f"{c}/{i}", "label": c, "sha256": f"{c}{i}"}
            for c, n in zip(CLASSES, n_per_class) for i in range(n)]


def test_split_is_stratified_disjoint_and_deterministic():
    records = fake_records([400, 500, 410, 590, 480, 140])
    ratios = {"train": 0.7, "val": 0.15, "test": 0.15}
    rows = pipeline.split(records, ratios, seed=42)
    assert rows == pipeline.split(records, ratios, seed=42)
    assert len(rows) == len(records)
    assert len({r["path"] for r in rows}) == len(records)

    counts = Counter(r["split"] for r in rows)
    assert counts["train"] == pytest.approx(0.7 * len(records), abs=3)
    for label, n in zip(CLASSES, [400, 500, 410, 590, 480, 140]):
        train_n = sum(1 for r in rows if r["label"] == label and r["split"] == "train")
        assert train_n == pytest.approx(0.7 * n, abs=2)


@pytest.mark.skipif(not MANIFEST.exists(), reason="run project/src/pipeline.py first")
def test_real_manifest_has_no_leakage():
    rows = pipeline.read_manifest()
    splits_per_hash = {}
    for r in rows:
        splits_per_hash.setdefault(r["sha256"], set()).add(r["split"])
    assert all(len(s) == 1 for s in splits_per_hash.values())
    assert len({r["sha256"] for r in rows}) == len(rows)
    assert {r["label"] for r in rows} == set(CLASSES)


# ---------- model and metrics ----------

def test_model_has_six_outputs():
    model = build_model(load_config(), pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.zeros(2, 3, 224, 224)).shape == (2, 6)


def test_classification_metrics():
    labels = [0, 0, 1, 1, 2, 2, 3, 4, 5, 5]
    preds = [0, 1, 1, 1, 2, 2, 3, 4, 5, 0]
    m = classification_metrics(labels, preds, CLASSES)
    assert m["accuracy"] == pytest.approx(0.8)
    assert m["per_class"]["glass"]["recall"] == 1.0
    assert m["per_class"]["cardboard"]["precision"] == pytest.approx(0.5)  # 1 of 2 predicted cardboard
    assert sum(map(sum, m["confusion_matrix"])) == 10
    assert 0 < m["macro_f1"] < 1
