"""M4 / Xeon CPU batch-1 baselines in PyTorch: fp32 with tuned threads, and
int8 with PyTorch dynamic quantization (qnnpack on ARM, fbgemm/x86 on Xeon).
Same model structure as bench_platforms.py (21 network passes per round),
random weights (speed does not depend on values). Claude, 2026-12-04.

    python experiments/baselines/bench_torch_cpu.py --threads 1 4 0 --json results/baselines_cpu.jsonl
"""
import argparse
import json
import os
import platform
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "delta_feasibility"))
from train_proxy import TRM, rms  # noqa: E402


class LinTRM(torch.nn.Module):
    """The same network with nn.Linear layers, so quantize_dynamic applies."""

    def __init__(self, m: TRM):
        super().__init__()
        self.m = m
        self.lay = torch.nn.ModuleList()
        for lm in m.layers:
            mm = torch.nn.Module()
            for k in ("tok_g", "tok_u", "tok_d", "ch_g", "ch_u", "ch_d"):
                w = getattr(lm, k)
                lin = torch.nn.Linear(w.shape[1], w.shape[0], bias=False)
                lin.weight.data.copy_(w.data)
                setattr(mm, k, lin)
            self.lay.append(mm)

    def net(self, h, inj):
        h = h + inj
        for m in self.lay:
            x = h.transpose(1, 2)
            t = m.tok_d(F.silu(m.tok_g(x)) * m.tok_u(x)).transpose(1, 2)
            h = rms(h + t, dim=1)
            h = rms(h + m.ch_d(F.silu(m.ch_g(h)) * m.ch_u(h)), dim=2)
        return h

    def round(self, x, y, z):
        for _ in range(3):
            for _ in range(6):
                z = self.net(z, y + x)
            y = self.net(y, z)
        return y, z


def bench(model, secs):
    tok = torch.randint(1, 11, (1, 81))
    with torch.inference_mode():
        x = model.m.embed_x(tok)
        y, z = model.m.init_yz(1)
        y, z = model.round(x, y, z)
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < secs:
            y, z = model.round(x, y, z)
            n += 1
    return 1e3 * (time.perf_counter() - t0) / n, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4, 0])
    ap.add_argument("--secs", type=float, default=8)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    torch.manual_seed(0)
    base = LinTRM(TRM().eval()).eval()
    eng = "qnnpack" if platform.machine() in ("arm64", "aarch64") else "x86"
    if eng in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = eng
    q8 = torch.ao.quantization.quantize_dynamic(base, {torch.nn.Linear}, dtype=torch.qint8)
    rows = []
    for th in a.threads:
        torch.set_num_threads(th if th > 0 else os.cpu_count())
        for name, mdl in (("torch_fp32", base), (f"torch_int8_dynamic_{torch.backends.quantized.engine}", q8)):
            ms, n = bench(mdl, a.secs)
            r = {"platform": platform.processor() or platform.machine(), "impl": name, "threads": torch.get_num_threads(),
                 "batch": 1, "ms_per_round": ms, "rounds": n}
            print(json.dumps(r), flush=True)
            rows.append(r)
    if a.json:
        with open(a.json, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
