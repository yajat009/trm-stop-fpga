"""CPU and GPU baselines for one TRM round (closes report gap 3, in part).

Experiment code written by Claude on 2026-11-30. It runs the float model
(the same structure as the accelerator: D = 256, 2 mlp_t layers, T = 3,
n = 6, so one round = 21 network passes) in PyTorch and measures the wall
time per round. Speed does not depend on the weight values, so random
weights are fine; pass --weights to use trained ones.

On an NVIDIA GPU it also reads the board energy counter (NVML), so the
result has measured joules per round. CPUs here give no power counter
without root, so CPU energy is left out.

    python bench_platforms.py --device cuda --batches 1 8 64 512
    python bench_platforms.py --device cpu  --batches 1 8 64 --threads 8
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "delta_feasibility"))
from train_proxy import TRM  # noqa: E402


def nvml_energy():
    """Return a function that gives GPU energy in joules, or None."""
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
        return lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(h) / 1000.0
    except Exception:  # noqa: BLE001
        return None


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 64])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--min_seconds", type=float, default=10.0)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--label", default="")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    dt = getattr(torch, a.dtype)
    model = TRM().to(dev).to(dt).eval()
    energy = nvml_energy() if dev.type == "cuda" else None
    name = (torch.cuda.get_device_name(0) if dev.type == "cuda" else
            "Apple GPU (MPS)" if dev.type == "mps" else platform.processor() or platform.machine())
    rows = []
    for B in a.batches:
        tok = torch.randint(1, 11, (B, 81), device=dev)
        with torch.inference_mode():
            x = model.embed_x(tok)
            y, z = model.init_yz(B)
            y, z = model.round(x, y, z, grad=False)  # warm-up
            sync(dev)
            n, t0 = 0, time.perf_counter()
            e0 = energy() if energy else None
            while True:
                y, z = model.round(x, y, z, grad=False)
                n += 1
                if n % 4 == 0:
                    sync(dev)
                    if time.perf_counter() - t0 > a.min_seconds:
                        break
            t = time.perf_counter() - t0
            e = (energy() - e0) if energy else None
        row = {"platform": name, "label": a.label, "device": a.device, "dtype": a.dtype,
               "threads": torch.get_num_threads(), "batch": B, "rounds": n,
               "ms_per_round": 1e3 * t / n, "ms_per_puzzle_round": 1e3 * t / n / B,
               "avg_power_w": (e / t) if e is not None else None,
               "j_per_puzzle_round": (e / n / B) if e is not None else None}
        rows.append(row)
        print(json.dumps(row), flush=True)
    if a.json:
        with open(a.json, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
