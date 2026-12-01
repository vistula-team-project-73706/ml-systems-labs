"""
Lab 08: Shared code

Lab 8 quantizes and exports the models trained in Lab 7, so it reuses the
Lab 7 data, models and measurement functions instead of copying them. The
trained models are read from lab07/checkpoints/ (git-ignored). If they are
missing, run the Lab 7 scripts first (baseline.py, prune.py, distill.py).

Quantized kernels: torch.backends.quantized.engine is set to "qnnpack",
the backend for ARM CPUs such as Apple Silicon. fbgemm is the x86 backend
and is not available in this PyTorch build for macOS ARM.
"""

import copy
import platform
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

LAB_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = LAB_DIR.parent
LAB07_SRC = PROJECT_ROOT / "lab07" / "src"
LAB07_CHECKPOINTS = PROJECT_ROOT / "lab07" / "checkpoints"
RESULTS = LAB_DIR / "results"
ONNX_DIR = LAB_DIR / "onnx"

def _load_lab07_common():
    """Import lab07/src/common.py under another name (this file is also common.py)."""

    import importlib.util

    spec = importlib.util.spec_from_file_location("lab07_common", LAB07_SRC / "common.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lab07 = _load_lab07_common()
sys.path.append(str(LAB07_SRC))
from models import StudentCNN, build_teacher_from_state  # noqa: E402,F401

CALIBRATION_SIZE = 500


# ============================================================
# 1. BACKEND
# ============================================================

def choose_backend():
    """qnnpack on ARM (Apple Silicon), fbgemm on x86 (Intel/AMD)."""

    machine = platform.machine().lower()
    wanted = "qnnpack" if machine in ("arm64", "aarch64") else "fbgemm"
    if wanted not in torch.backends.quantized.supported_engines:
        raise RuntimeError(f"{wanted} not in {torch.backends.quantized.supported_engines}")
    torch.backends.quantized.engine = wanted
    return wanted


# ============================================================
# 2. MODELS FROM LAB 7
# ============================================================

MODEL_FILES = {
    "baseline": "teacher.pt",
    "pruned_structured_50": "pruned/structured_0.5.pt",
    "pruned_global_90": "pruned/unstructured_global_0.9.pt",
    "student_plain": "student_plain.pt",
    "student_distilled": "student_distilled.pt",
}


def load_model(name, checkpoints=LAB07_CHECKPOINTS):
    path = checkpoints / MODEL_FILES[name]
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run the Lab 7 scripts first")
    if name.startswith("student"):
        model = StudentCNN()
        model.load_state_dict(torch.load(path))
    else:
        model = build_teacher_from_state(torch.load(path))
    return model.eval()


# ============================================================
# 3. DATA
# ============================================================

def make_args(fake=False):
    """The small namespace lab07.make_loaders expects."""

    class Args:
        pass

    args = Args()
    args.fake = fake
    args.max_train_samples = None
    return args


def loaders(fake=False):
    """(train_set, test_loader). The train set is used only for calibration."""

    train_set, _, test_set = lab07.make_datasets(fake=fake)
    return train_set, DataLoader(test_set, batch_size=lab07.EVAL_BATCH_SIZE)


def calibration_loader(train_set, size=CALIBRATION_SIZE, seed=lab07.SEED):
    """`size` training images chosen at random with a fixed seed."""

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(train_set), generator=generator)[:size].tolist()
    return DataLoader(Subset(train_set, indices), batch_size=100)


# ============================================================
# 4. QUANTIZATION
# ============================================================

def dynamic_quantize(model):
    """Post-training dynamic quantization of every nn.Linear.

    Weights are stored as int8. Activations are quantized on the fly for
    each batch, using that batch's own range, so no calibration is needed.
    PyTorch has no dynamic quantization for Conv2d, so conv layers stay
    float32.
    """

    return torch.ao.quantization.quantize_dynamic(copy.deepcopy(model).eval(), {nn.Linear},
                                                  dtype=torch.qint8)


def static_quantize(model, calibration_batches, backend):
    """Post-training static quantization (FX graph mode).

    1. prepare_fx fuses conv + relu and inserts observers that record the
       range of every activation.
    2. Calibration: run representative data through the model so the
       observers see realistic ranges.
    3. convert_fx replaces float ops by int8 ops, with a fixed scale and
       zero-point for every activation taken from those ranges.
    """

    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

    example = (torch.zeros(1, 1, 28, 28),)
    prepared = prepare_fx(copy.deepcopy(model).eval(), get_default_qconfig_mapping(backend), example)
    with torch.no_grad():
        for x in calibration_batches:
            prepared(x)
    return convert_fx(prepared)


def images(loader):
    """Yield only the images of a (x, y) loader."""

    for x, _ in loader:
        yield x


# ============================================================
# 5. MEASUREMENT
# ============================================================

def describe(name, model, test_loader, extra=None):
    """Accuracy, size and speed of one model, as one CSV row."""

    test = lab07.evaluate(model, test_loader)
    latency_1, latency_1_p90 = lab07.measure_latency(model, batch_size=1)
    latency_128, _ = lab07.measure_latency(model, batch_size=128, runs=30)
    row = {
        "variant": name,
        "test_accuracy": test["accuracy"],
        "size_mb": lab07.dense_size_bytes(model) / 1e6,
        "gzip_size_mb": lab07.gzip_size_bytes(model) / 1e6,
        "latency_ms_batch1": latency_1,
        "latency_ms_batch1_p90": latency_1_p90,
        "throughput_samples_per_s_batch128": 128 / (latency_128 / 1000),
    }
    if extra:
        row.update(extra)
    print(f"  {name:32s} acc {row['test_accuracy']:.4f}  {row['size_mb']:.3f} MB  "
          f"{latency_1:.3f} ms", flush=True)
    return row


def single_thread():
    """Use 1 CPU thread for the whole process, before any model runs.

    torch.set_num_threads(1) does not shrink a thread pool that already
    exists. Measured on this machine: after one 8-thread forward pass, a
    "1-thread" batch-128 run used 2.25 CPU cores (cpu/wall time) and was
    43% faster. Batch-1 latency was not affected. Calling this first makes
    every pool start with 1 thread, so all speed numbers really are
    single-threaded.
    """

    torch.set_num_threads(1)


def warm_up(model):
    """Discarded measurement: the first model timed in a process runs slow (Lab 7)."""

    lab07.measure_latency(model, batch_size=1)
    lab07.measure_latency(model, batch_size=128, runs=30)
