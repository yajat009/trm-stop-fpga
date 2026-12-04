"""A100 batch-1 latency without kernel-launch overhead: one TRM round (21
network passes) captured as a CUDA Graph and replayed, plus torch.compile
(mode "max-autotune-no-cudagraphs" and "reduce-overhead") if it works.
Same model and dtype as bench_platforms.py. Energy from NVML. Claude, 2026-12-04.

    python experiments/baselines/bench_cuda_graph.py --dtype bfloat16 --json results/baselines_gpu.jsonl
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "delta_feasibility"))
sys.path.insert(0, HERE)
from bench_platforms import nvml_energy  # noqa: E402
from train_proxy import TRM  # noqa: E402


def timeit(fn, secs, energy):
    fn(); torch.cuda.synchronize()
    n, t0 = 0, time.perf_counter()
    e0 = energy() if energy else None
    while True:
        fn(); n += 1
        if n % 8 == 0:
            torch.cuda.synchronize()
            if time.perf_counter() - t0 > secs:
                break
    t = time.perf_counter() - t0
    e = (energy() - e0) if energy else None
    return 1e3 * t / n, (e / n if e is not None else None), (e / t if e is not None else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--secs", type=float, default=10)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    dt = getattr(torch, a.dtype)
    dev = torch.device("cuda")
    model = TRM().to(dev).to(dt).eval()
    energy = nvml_energy()
    rows = []
    name = torch.cuda.get_device_name(0)
    with torch.inference_mode():
        tok = torch.randint(1, 11, (1, 81), device=dev)
        x = model.embed_x(tok)
        y, z = model.init_yz(1)
        # 1) eager
        st = {"y": y.clone(), "z": z.clone()}

        def eager():
            st["y"], st["z"] = model.round(x, st["y"], st["z"], grad=False)
        rows.append(("eager",) + timeit(eager, a.secs, energy))
        # 2) CUDA Graph of one round
        sy, sz = y.clone(), z.clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                oy, oz = model.round(x, sy, sz, grad=False)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            oy, oz = model.round(x, sy, sz, grad=False)

        def graph():
            g.replay()
            sy.copy_(oy); sz.copy_(oz)
        rows.append(("cuda_graph",) + timeit(graph, a.secs, energy))
    # 3) torch.compile with CUDA graphs (reduce-overhead), if it works
    try:
        cm = torch.compile(lambda xx, yy, zz: model.round(xx, yy, zz, grad=False), mode="reduce-overhead", fullgraph=False)
        with torch.inference_mode():
            st2 = {"y": y.clone(), "z": z.clone()}

            def comp():
                yy, zz = cm(x, st2["y"], st2["z"])
                st2["y"], st2["z"] = yy.clone(), zz.clone()
            for _ in range(3):
                comp()
            rows.append(("torch_compile_reduce_overhead",) + timeit(comp, a.secs, energy))
    except Exception as ex:  # noqa: BLE001
        print("torch.compile failed:", repr(ex)[:300], flush=True)
    out = []
    for impl, ms, j, w in rows:
        r = {"platform": name, "impl": impl, "dtype": a.dtype, "batch": 1, "ms_per_round": ms,
             "j_per_round": j, "avg_power_w": w}
        print(json.dumps(r), flush=True)
        out.append(r)
    if a.json:
        with open(a.json, "a") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
