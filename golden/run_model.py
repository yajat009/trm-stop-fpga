"""Build a quantized model, run float vs int8, and export HLS test data.

    python3 golden/run_model.py [--seed 0] [--puzzles 4] [--rounds 2 --t 1 --n 1] [--out build/model]

With no trained checkpoint yet this uses random TRM-shaped weights, which is
enough to test quantization fidelity and the HLS plumbing (not accuracy).
"""
from __future__ import annotations

import argparse
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import trm_int as ti  # noqa: E402
import trm_model as tm  # noqa: E402
from gen_vectors import valid_grid  # noqa: E402


def make_puzzles(n, seed, keep=0.35):
    r = random.Random(seed)
    out = []
    for _ in range(n):
        sol = valid_grid(r)
        out.append(([v if r.random() < keep else 0 for v in sol], sol))
    return out


def export(q, path):
    """Flat text records ("name count v...") in the order hls/tb/model_io.h reads them."""
    with open(path, "w") as f:
        def w(name, v):
            v = np.asarray(v).reshape(-1)
            f.write(f"{name} {v.size} " + " ".join(str(int(t)) for t in v) + "\n")
        for k in ("embed", "puz", "y_init", "z_init", "lm", "q_w"):
            w(k, q[k])
        for k in ("q_b", "m_head", "s_head", "g_tok", "g_ch", "gshift"):
            w(k, [q[k]])
        for i, lq in enumerate(q["layers"]):
            for sub in ("tok", "ch"):
                sp = lq[sub]
                for k in ("Wg", "Wu", "Wd", "lut", "mg", "mu", "md"):
                    w(f"l{i}.{sub}.{k}", sp[k])
                for k in ("mh", "sg", "su", "sh", "sd", "m_in", "s_in", "rsh"):
                    w(f"l{i}.{sub}.{k}", [sp[k]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--puzzles", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--t", type=int, default=1)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "model"))
    a = ap.parse_args()
    cfg = tm.LoopCfg(a.rounds, a.t, a.n)
    os.makedirs(a.out, exist_ok=True)

    fp = tm.init_float_params(a.seed)
    puzzles = make_puzzles(a.puzzles + 2, a.seed + 1)
    calib = tm.calibrate(fp, [p for p, _ in puzzles[:2]], cfg)
    q = tm.quantize(fp, calib)
    export(q, os.path.join(a.out, "params.txt"))

    fm, im = tm.FloatTRM(fp), tm.IntTRM(q)
    agree, qerr = [], []
    stop_cfg = {"rule": ti.RULE_FIXED, "k": a.rounds, "thresh": 0, "stable_n": 1}
    with open(os.path.join(a.out, "trace.txt"), "w") as f:
        f.write(f"cfg 3 {a.rounds} {a.t} {a.n}\n")
        f.write(f"n 1 {a.puzzles}\n")
        for i, (pz, _) in enumerate(puzzles[2:]):
            ft = fm.solve(tm.digits_to_tokens(pz), cfg)
            it = im.solve(pz, cfg, stop_cfg)
            f.write(f"puzzle_{i} 81 " + " ".join(map(str, pz)) + "\n")
            for (r, ans, qv, same, chk, st), (fans, fq) in zip(it, ft):
                agree.append(float(np.mean(ans == fans)))
                qerr.append(abs(qv * q["q_scale"] - fq))
                f.write(f"r{r}_{i} 85 " + " ".join(map(str, ans)) + f" {qv} {int(same)} {int(chk)} {int(st)}\n")
    print(f"rounds={a.rounds} T={a.t} n={a.n}, {a.puzzles} puzzles")
    print(f"int8 vs float: cell argmax agreement {np.mean(agree):.4f}, mean |q_halt err| {np.mean(qerr):.4f}")
    print(f"wrote {a.out}/params.txt and trace.txt")


if __name__ == "__main__":
    main()
