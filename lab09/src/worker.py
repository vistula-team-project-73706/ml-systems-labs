"""
Lab 09: one measurement in one fresh process

Every configuration runs in its own Python process, started by common.run_worker,
so the thread count is set before any thread pool exists (protocol section 5).
The thread count reaches this process through OMP_NUM_THREADS and
VECLIB_MAXIMUM_THREADS (set by the parent) and torch.set_num_threads below.

Input: one JSON object on the command line. Output: one JSON object on stdout.

Modes:
    inference   PyTorch or ONNX Runtime, timing of model load, first call,
                warm-up calls and measured calls
    matmul      square float32 matrix multiplication, n x n
    add         element-wise add of two float32 vectors of length N
"""

import json
import sys
import time

START = time.perf_counter()


def timed_calls(fn, count):
    times = []
    for _ in range(count):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return times


def inference(cfg, torch, import_seconds):
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import MODELS, test_images

    x = test_images(cfg["batch"])  # data preparation is not timed

    checkpoint, onnx_path = MODELS[cfg.get("model", "baseline")]
    t0 = time.perf_counter()
    if cfg["runtime"] == "pytorch":
        from models import StudentCNN, build_teacher_from_state

        if cfg.get("model", "baseline") == "baseline":
            model = build_teacher_from_state(torch.load(checkpoint)).eval()
        else:
            model = StudentCNN()
            model.load_state_dict(torch.load(checkpoint))
            model.eval()

        def call():
            with torch.inference_mode():
                return model(x)
    elif cfg["runtime"] == "onnxruntime":
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = cfg["threads"]
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
        x_np = x.numpy()

        def call():
            return session.run(["logits"], {"image": x_np})
    else:
        raise ValueError(cfg["runtime"])
    load_seconds = time.perf_counter() - t0

    first = timed_calls(call, 1)[0]
    warmup = timed_calls(call, cfg["warmup"] - 1) if cfg["warmup"] > 1 else []
    measured = timed_calls(call, cfg["reps"])
    return {
        "import_seconds": import_seconds,
        "load_seconds": load_seconds,
        "first_call_seconds": first,
        "warmup_seconds": [first] + warmup,
        "measured_seconds": measured,
    }


def matmul(cfg, torch):
    n = cfg["n"]
    generator = torch.Generator().manual_seed(cfg.get("seed", 42))
    a = torch.randn(n, n, generator=generator)
    b = torch.randn(n, n, generator=generator)
    out = torch.empty(n, n)
    fn = lambda: torch.mm(a, b, out=out)  # noqa: E731
    timed_calls(fn, cfg["warmup"])
    return {"measured_seconds": timed_calls(fn, cfg["reps"])}


def add(cfg, torch):
    n = cfg["n"]
    generator = torch.Generator().manual_seed(cfg.get("seed", 42))
    a = torch.randn(n, generator=generator)
    b = torch.randn(n, generator=generator)
    out = torch.empty(n)
    fn = lambda: torch.add(a, b, out=out)  # noqa: E731
    timed_calls(fn, cfg["warmup"])
    return {"measured_seconds": timed_calls(fn, cfg["reps"])}


def main():
    cfg = json.loads(sys.argv[1])
    t0 = time.perf_counter()
    import torch
    import_seconds = time.perf_counter() - t0

    torch.set_num_threads(cfg["threads"])  # before any operation creates a pool
    torch.manual_seed(cfg.get("seed", 42))

    if cfg["mode"] == "inference":
        result = inference(cfg, torch, import_seconds)
    elif cfg["mode"] == "matmul":
        result = matmul(cfg, torch)
    elif cfg["mode"] == "add":
        result = add(cfg, torch)
    else:
        raise ValueError(cfg["mode"])

    result["process_seconds"] = time.perf_counter() - START
    result["torch_threads"] = torch.get_num_threads()
    print(json.dumps(result))


if __name__ == "__main__":
    main()
