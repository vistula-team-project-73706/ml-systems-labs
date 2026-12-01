"""
Project data pipeline: TrashNet (Lab 4 style)

One command goes from download to a validated, split dataset:
    python project/src/pipeline.py

Steps:
    1. Ingest: download dataset-resized.zip once, check its SHA256, and
       extract only the class folders of JPEG images (no other files, no
       paths outside the target folder). The raw images are never changed.
    2. Validate: expected classes present, every image decodes, image
       sizes and colour modes, class balance, exact duplicate images
       (same bytes) within and across classes.
    3. Split 70 / 15 / 15, stratified by class, with a fixed seed. Exact
       duplicates are removed *before* splitting, so the same photo cannot
       end up in both train and test (leakage).
    4. Write the split manifest (one row per image: path, label, split,
       SHA256) and data_config.yaml with the zip hash and the manifest
       hash, so anyone can check they have the same data and split.

Inputs:  data/trashnet/ (git-ignored, created here)
Outputs (project/results):
    validation_report.json, validation_report.md,
    split_manifest.csv, data_config.yaml, pipeline.log
"""

import argparse
import csv
import hashlib
import json
import logging
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import yaml
from PIL import Image
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import MANIFEST, REPO_ROOT, RESULTS_DIR, load_config, resolve

log = logging.getLogger("project.pipeline")

ZIP_NAME = "dataset-resized.zip"


# ============================================================
# 1. INGEST
# ============================================================

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest):
    """Download once. A partial download never replaces a good file."""

    if dest.exists():
        log.info("zip already downloaded: %s", dest.relative_to(REPO_ROOT))
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    log.info("downloading %s", url)
    with urllib.request.urlopen(url, timeout=120) as response, open(tmp, "wb") as f:
        while chunk := response.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def safe_members(archive, classes):
    """Only <anything>/<class>/<file>.jpg, with no absolute paths or '..'."""

    for info in archive.infolist():
        path = PurePosixPath(info.filename)
        if info.is_dir() or path.is_absolute() or ".." in path.parts or "__MACOSX" in path.parts:
            continue
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        if len(path.parts) < 2 or path.parts[-2] not in classes:
            continue
        yield info, path.parts[-2], path.name


def extract(zip_path, out_dir, classes):
    """Extract class images to out_dir/<class>/<file>. Returns the number written."""

    count = 0
    with zipfile.ZipFile(zip_path) as archive:
        for info, label, name in safe_members(archive, classes):
            target = out_dir / label / name
            if target.exists():
                count += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as src, open(target, "wb") as dst:
                dst.write(src.read())
            count += 1
    return count


def ingest(cfg):
    raw_dir = resolve(cfg["data"]["raw_dir"])
    zip_path = raw_dir / ZIP_NAME
    download(cfg["data"]["url"], zip_path)

    digest = sha256_file(zip_path)
    expected = cfg["data"]["sha256"]
    if expected and digest != expected:
        raise ValueError(f"{zip_path.name} SHA256 {digest} does not match the config ({expected})")
    log.info("zip SHA256 %s%s", digest, " (matches config)" if expected else " (no expected hash set)")

    images_dir = raw_dir / "images"
    n = extract(zip_path, images_dir, cfg["data"]["classes"])
    log.info("%d images in %s", n, images_dir.relative_to(REPO_ROOT))
    return images_dir, digest


# ============================================================
# 2. VALIDATE
# ============================================================

def scan(images_dir, classes):
    """One record per image file, with its hash and whether it decodes."""

    records = []
    for label in sorted(p.name for p in images_dir.iterdir() if p.is_dir()):
        for path in sorted((images_dir / label).iterdir()):
            if path.name.startswith("."):
                continue
            record = {"path": path.relative_to(REPO_ROOT).as_posix(), "label": label,
                      "sha256": sha256_file(path), "decodes": True, "width": None,
                      "height": None, "mode": None, "known_class": label in classes}
            try:
                with Image.open(path) as img:
                    img.verify()
                with Image.open(path) as img:
                    img.load()
                    record.update(width=img.width, height=img.height, mode=img.mode)
            except Exception as error:  # noqa: BLE001 - any decode failure is a data problem
                record["decodes"] = False
                record["error"] = str(error)
            records.append(record)
    return records


def validate(records, classes):
    counts = Counter(r["label"] for r in records)
    by_hash = defaultdict(list)
    for r in records:
        by_hash[r["sha256"]].append(r)
    duplicate_groups = [group for group in by_hash.values() if len(group) > 1]
    cross_class = [group for group in duplicate_groups if len({r["label"] for r in group}) > 1]
    sizes = Counter(f"{r['width']}x{r['height']}" for r in records if r["decodes"])
    modes = Counter(r["mode"] for r in records if r["decodes"])

    # Blocking checks stop the pipeline. Warnings are data problems the
    # pipeline fixes itself (duplicates are removed before splitting).
    checks = {
        "all_expected_classes_present": all(counts.get(c, 0) > 0 for c in classes),
        "no_unknown_class_folders": all(r["known_class"] for r in records),
        "all_images_decode": all(r["decodes"] for r in records),
    }
    warnings = {
        "no_duplicates_within_a_class": not [g for g in duplicate_groups if g not in cross_class],
        "no_cross_class_duplicates": not cross_class,
    }
    removed_same_class = sum(len(g) - 1 for g in duplicate_groups if g not in cross_class)
    removed_cross_class = sum(len(g) for g in cross_class)
    report = {
        "images": len(records),
        "images_per_class": dict(sorted(counts.items())),
        "smallest_class_share": min(counts.values()) / len(records),
        "largest_class_share": max(counts.values()) / len(records),
        "undecodable_images": [r["path"] for r in records if not r["decodes"]],
        "image_sizes": dict(sizes.most_common()),
        "colour_modes": dict(modes.most_common()),
        "duplicate_groups": len(duplicate_groups),
        "removed_extra_copies_same_class": removed_same_class,
        "removed_conflicting_labels": removed_cross_class,
        "duplicate_examples": [[r["path"] for r in g] for g in duplicate_groups[:10]],
        "cross_class_duplicate_groups": [[f"{r['label']}:{r['path']}" for r in g] for g in cross_class],
        "checks": checks,
        "warnings": warnings,
        "passed": all(checks.values()),
    }
    return report


def write_validation_md(report, path):
    lines = ["# TrashNet validation report", "",
             f"Images: {report['images']}", "",
             "| Class | Images | Share |", "|---|---:|---:|"]
    for label, n in report["images_per_class"].items():
        lines.append(f"| {label} | {n} | {n / report['images']:.1%} |")
    lines += ["", "| Check | Result |", "|---|---|"]
    lines += [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in report["checks"].items()]
    lines += [f"| {k} (warning) | {'PASS' if v else 'WARN: fixed by removal'} |"
              for k, v in report["warnings"].items()]
    lines += ["", f"Image sizes: {report['image_sizes']}", "",
              f"Colour modes: {report['colour_modes']}", "",
              f"Exact duplicate groups (same file bytes): {report['duplicate_groups']}", "",
              f"- extra copies with the same label, removed: {report['removed_extra_copies_same_class']}",
              f"- images whose identical copy has a different label, all removed: "
              f"{report['removed_conflicting_labels']}", ""]
    if report["cross_class_duplicate_groups"]:
        lines += ["Conflicting labels (same photo in two classes):", ""]
        lines += [f"- {' = '.join(group)}" for group in report["cross_class_duplicate_groups"]]
        lines.append("")
    path.write_text("\n".join(lines))


# ============================================================
# 3. SPLIT
# ============================================================

def deduplicate(records):
    """Keep the first copy of each exact duplicate; drop cross-class duplicates entirely."""

    by_hash = defaultdict(list)
    for r in records:
        if r["decodes"] and r["known_class"]:
            by_hash[r["sha256"]].append(r)
    kept = []
    for group in by_hash.values():
        if len({r["label"] for r in group}) > 1:
            continue  # the same photo with two labels: no trustworthy label
        kept.append(group[0])
    return sorted(kept, key=lambda r: r["path"])


def split(records, ratios, seed):
    """Stratified train / val / test split. Returns records with a 'split' field."""

    labels = [r["label"] for r in records]
    train, rest = train_test_split(records, train_size=ratios["train"], stratify=labels, random_state=seed)
    rest_labels = [r["label"] for r in rest]
    val_share = ratios["val"] / (ratios["val"] + ratios["test"])
    val, test = train_test_split(rest, train_size=val_share, stratify=rest_labels, random_state=seed)
    out = []
    for name, part in [("train", train), ("val", val), ("test", test)]:
        out += [{**r, "split": name} for r in part]
    return sorted(out, key=lambda r: (r["split"], r["path"]))


def write_manifest(rows, path):
    fields = ["path", "label", "split", "sha256"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fields})


def read_manifest(path=MANIFEST):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ============================================================
# 4. MAIN
# ============================================================

def setup_logging(results_dir):
    results_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(results_dir / "pipeline.log", mode="w")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = parser.parse_args()

    setup_logging(RESULTS_DIR)
    cfg = load_config(args.config, args.overrides) if args.config else load_config(overrides=args.overrides)
    classes = cfg["data"]["classes"]

    images_dir, zip_hash = ingest(cfg)

    records = scan(images_dir, classes)
    report = validate(records, classes)
    (RESULTS_DIR / "validation_report.json").write_text(json.dumps(report, indent=2))
    write_validation_md(report, RESULTS_DIR / "validation_report.md")
    log.info("validation %s: %s, warnings %s", "PASSED" if report["passed"] else "FAILED",
             report["checks"], report["warnings"])
    if not report["passed"]:
        raise SystemExit("validation failed: see project/results/validation_report.md")

    clean = deduplicate(records)
    rows = split(clean, cfg["data"]["split"], cfg["experiment"]["seed"])
    write_manifest(rows, MANIFEST)
    counts = Counter((r["split"], r["label"]) for r in rows)
    for name in ["train", "val", "test"]:
        log.info("%s: %d images %s", name, sum(v for (s, _), v in counts.items() if s == name),
                 {c: counts[(name, c)] for c in classes})

    data_config = {
        "dataset": "TrashNet (dataset-resized), Thung & Yang 2016, MIT licence",
        "source_url": cfg["data"]["url"],
        "zip_sha256": zip_hash,
        "images_found": len(records),
        "images_after_deduplication": len(clean),
        "split_ratios": cfg["data"]["split"],
        "split_counts": {name: sum(1 for r in rows if r["split"] == name) for name in ["train", "val", "test"]},
        "seed": cfg["experiment"]["seed"],
        "manifest_sha256": sha256_file(MANIFEST),
    }
    with open(RESULTS_DIR / "data_config.yaml", "w") as f:
        f.write("# Generated by project/src/pipeline.py. Do not edit by hand.\n")
        yaml.safe_dump(data_config, f, sort_keys=False)
    log.info("manifest SHA256 %s", data_config["manifest_sha256"])


if __name__ == "__main__":
    main()
