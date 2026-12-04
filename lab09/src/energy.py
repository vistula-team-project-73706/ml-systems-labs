"""
Lab 09 Task 6: energy and carbon of one training run and one inference run

CodeCarbon 2.4.2, offline mode (no network lookups), country Poland (POL).

    training run   the Fashion-MNIST CNN of Labs 7-8 (TeacherCNN), trained
                   from scratch for 3 epochs on the 55,000 training images,
                   default threads (8)
    inference run  all 10,000 test images, one at a time (batch 1),
                   1 thread, as in the protocol

Each part runs in its own fresh process. CodeCarbon samples power every
second. The script also reports energy per image and the break-even point:
how many single-image predictions use as much energy as the training run.

How CodeCarbon gets the power on macOS (recorded in the power_method column):
    - if `sudo powermetrics` works (admin password entered, or allowed in
      sudoers), it reads Apple's on-chip power counters for CPU and GPU;
    - otherwise it falls back to a constant: chip TDP x 50%.
RAM power is always modelled (3/8 W per GB of installed RAM), the grid
factor is an annual national average, and only CPU, GPU and RAM are counted.

Usage:
    python lab09/src/energy.py

Outputs:
    lab09/results/energy.csv
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LAB07, SEED, base_parser, check_conditions, write_csv

EPOCHS = 3


def load_lab07():
    import importlib.util

    spec = importlib.util.spec_from_file_location("lab07_common", LAB07 / "common.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tracker():
    import logging

    from codecarbon import OfflineEmissionsTracker

    logging.getLogger("codecarbon").setLevel(logging.WARNING)
    return OfflineEmissionsTracker(country_iso_code="POL", measure_power_secs=1, save_to_file=False,
                                   log_level="warning")


def power_method(t):
    """Which CodeCarbon backend produced the numbers, e.g. 'AppleSiliconChip(CPU), RAM'.

    With `sudo powermetrics` available CodeCarbon reads Apple's power
    counters (AppleSiliconChip). Without it, it falls back to CPU(constant):
    TDP x 50%, not a measurement.
    """

    parts = []
    for hw in t._hardware:
        name = type(hw).__name__
        detail = getattr(hw, "_mode", None) or getattr(hw, "chip_part", None)
        parts.append(f"{name}({detail})" if detail else name)
    return ", ".join(parts)


def part_train(epochs, max_samples):
    import torch

    lab07 = load_lab07()
    from models import TeacherCNN

    class Args:
        fake = False
        max_train_samples = max_samples

    lab07.set_seeds(SEED)
    train_loader, val_loader, _ = lab07.make_loaders(Args())
    model = TeacherCNN()
    t = tracker()
    t.start()
    start = time.perf_counter()
    lab07.fit(model, train_loader, val_loader, epochs)
    seconds = time.perf_counter() - start
    emissions = t.stop()
    d = t.final_emissions_data
    return {"run": f"training, {epochs} epochs", "samples": epochs * len(train_loader.dataset),
            "threads": torch.get_num_threads(), "seconds": seconds, "codecarbon_duration_s": d.duration, "energy_kwh": d.energy_consumed,
            "cpu_energy_kwh": d.cpu_energy, "ram_energy_kwh": d.ram_energy, "cpu_power_w": d.cpu_power,
            "ram_power_w": d.ram_power, "emissions_kg_co2eq": emissions, "country": d.country_name,
            "cpu_model": d.cpu_model,
            "power_method": power_method(t)}


def part_infer(max_images):
    import torch

    torch.set_num_threads(1)
    lab07 = load_lab07()
    from models import build_teacher_from_state
    from common import TEACHER

    _, _, test_set = lab07.make_datasets()
    n = len(test_set) if max_images is None else min(max_images, len(test_set))
    images = [test_set[i][0].unsqueeze(0) for i in range(n)]  # decoded before tracking starts
    model = build_teacher_from_state(torch.load(TEACHER)).eval()
    with torch.inference_mode():
        for x in images[:10]:
            model(x)  # warm-up, as in the protocol
        t = tracker()
        t.start()
        start = time.perf_counter()
        for x in images:
            model(x)
        seconds = time.perf_counter() - start
    emissions = t.stop()
    d = t.final_emissions_data
    return {"run": f"inference, {n} images one at a time", "samples": n, "threads": torch.get_num_threads(),
            "seconds": seconds, "codecarbon_duration_s": d.duration, "energy_kwh": d.energy_consumed, "cpu_energy_kwh": d.cpu_energy,
            "ram_energy_kwh": d.ram_energy, "cpu_power_w": d.cpu_power, "ram_power_w": d.ram_power,
            "emissions_kg_co2eq": emissions, "country": d.country_name, "cpu_model": d.cpu_model,
            "power_method": power_method(t)}


def run_part(part, args, threads):
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "VECLIB_MAXIMUM_THREADS": str(threads)}
    cmd = [sys.executable, __file__, "--part", part, "--epochs", str(args.epochs)]
    if args.quick:
        cmd.append("--quick")
    done = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(done.stderr[-2000:])
    return json.loads(done.stdout.strip().splitlines()[-1])


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--part", choices=["train", "infer"])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    if args.part == "train":
        print(json.dumps(part_train(args.epochs, 2000 if args.quick else None)))
        return
    if args.part == "infer":
        print(json.dumps(part_infer(200 if args.quick else None)))
        return

    check_conditions("energy.py", args.results, args.allow_battery)
    train = run_part("train", args, os.cpu_count())
    infer = run_part("infer", args, 1)
    rows = []
    for r in [train, infer]:
        r["energy_j"] = r["energy_kwh"] * 3.6e6
        r["energy_j_per_sample"] = r["energy_j"] / r["samples"]
        r["grid_g_co2_per_kwh"] = r["emissions_kg_co2eq"] * 1000 / r["energy_kwh"]
        r["emissions_g_co2eq"] = r["emissions_kg_co2eq"] * 1000
        rows.append(r)
        print(f"{r['run']}: {r['seconds']:.1f} s, {r['energy_j']:.1f} J, {r['emissions_g_co2eq']:.4f} g CO2eq, "
              f"CPU power used by CodeCarbon {r['cpu_power_w']:.1f} W")
    break_even = train["energy_j"] / infer["energy_j_per_sample"]
    for r in rows:
        r["inferences_to_match_training_energy"] = break_even
    write_csv(args.results / "energy.csv", rows)
    print(f"{break_even:,.0f} single-image predictions use as much energy as the training run")


if __name__ == "__main__":
    main()
