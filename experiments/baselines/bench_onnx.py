"""ONNX Runtime CPU baselines, batch 1: the TRM round (21 network passes) as
one ONNX graph, run in fp32 and in int8 (dynamic quantization, QOperator
MatMulInteger; and static QDQ with random calibration). Claude, 2026-12-04.

    python experiments/baselines/bench_onnx.py --threads 1 4 0 --json results/baselines_m4.jsonl
"""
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
sys.path.insert(0, HERE)
from bench_torch_cpu import LinTRM  # noqa: E402
from train_proxy import TRM  # noqa: E402


class Round(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, y, z):
        return self.m.round(x, y, z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4, 0])
    ap.add_argument("--secs", type=float, default=8)
    ap.add_argument("--dir", default="build/onnx")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    import onnxruntime as ort
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType, quantize_dynamic,
                                          quantize_static)
    os.makedirs(a.dir, exist_ok=True)
    torch.manual_seed(0)
    m = LinTRM(TRM().eval()).eval()
    tok = torch.randint(1, 11, (1, 81))
    with torch.inference_mode():
        x = m.m.embed_x(tok)
        y, z = m.m.init_yz(1)
    f32 = os.path.join(a.dir, "round_fp32.onnx")
    if not os.path.exists(f32):
        torch.onnx.export(Round(m), (x, y, z), f32, input_names=["x", "y", "z"], output_names=["y2", "z2"],
                          opset_version=17, dynamo=False)
    dyn = os.path.join(a.dir, "round_int8_dynamic.onnx")
    if not os.path.exists(dyn):
        quantize_dynamic(f32, dyn, weight_type=QuantType.QInt8)
    feeds = {"x": x.numpy(), "y": y.numpy(), "z": z.numpy()}

    class Calib(CalibrationDataReader):
        def __init__(self):
            self.it = iter([feeds] * 4)

        def get_next(self):
            return next(self.it, None)
    qdq = os.path.join(a.dir, "round_int8_qdq.onnx")
    if not os.path.exists(qdq):
        quantize_static(f32, qdq, Calib(), quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8,
                        weight_type=QuantType.QInt8)
    rows = []
    for th in a.threads:
        for name, path in (("ort_fp32", f32), ("ort_int8_dynamic", dyn), ("ort_int8_qdq_static", qdq)):
            so = ort.SessionOptions()
            so.intra_op_num_threads = th
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
            s.run(None, feeds)
            n, t0 = 0, time.perf_counter()
            while time.perf_counter() - t0 < a.secs:
                s.run(None, feeds); n += 1
            r = {"platform": platform.processor() or platform.machine(), "impl": name, "threads": th or "all",
                 "batch": 1, "ms_per_round": 1e3 * (time.perf_counter() - t0) / n, "rounds": n}
            print(json.dumps(r), flush=True)
            rows.append(r)
    if a.json:
        with open(a.json, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
