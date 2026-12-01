"""
Project configuration: paths and the YAML config with --set overrides.

The same idea as Lab 6: one YAML object describes a run, and
`--set section.key=value` changes single values from the command line.
"""

import copy
from pathlib import Path

import yaml

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parent
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "baseline.yaml"
RESULTS_DIR = PROJECT_DIR / "results"
MODELS_DIR = PROJECT_DIR / "models"
MANIFEST = RESULTS_DIR / "split_manifest.csv"


def resolve(path):
    """Paths in the config are relative to the repository root."""

    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def apply_override(cfg, item):
    key, _, raw = item.partition("=")
    if not _:
        raise ValueError(f"override must look like section.key=value, got {item!r}")
    *parents, leaf = key.split(".")
    node = cfg
    for part in parents:
        if part not in node:
            raise KeyError(f"unknown config section {part!r}")
        node = node[part]
    if leaf not in node:
        raise KeyError(f"unknown config key {key!r}")
    node[leaf] = yaml.safe_load(raw)


def load_config(path=DEFAULT_CONFIG, overrides=()):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        apply_override(cfg, item)
    return cfg


def flatten(cfg, prefix=""):
    out = {}
    for key, value in cfg.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, name + "."))
        else:
            out[name] = value
    return out
