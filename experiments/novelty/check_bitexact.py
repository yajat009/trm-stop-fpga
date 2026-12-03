"""Check the GPU int8 path against the numpy golden model, state by state.

    python check_bitexact.py --weights W --data test.csv --n 20 --rounds 16

For each puzzle and round it compares y and z (all 97 x 256 int16 values),
the answer, the halting logit q and the checker flag. Any difference fails.
Puzzles are the first n test puzzles of the common split.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
import trm_gpu as tg  # noqa: E402
import trm_int as ti  # noqa: E402
import trm_model as tm  # noqa: E402

CFG = None


def golden(job):
    q, pz, rounds = job
    m = tm.IntTRM(q)
    x, y, z = m.init_state(pz)
    out = []
    for _ in range(rounds):
        y, z = m.round(x, y, z, tm.LoopCfg(rounds, 3, 6))
        ans, qh = m.heads(y)
        out.append((y.copy(), z.copy(), np.asarray(ans), qh, ti.sudoku_check(ans, pz)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--qcache", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--wbits", type=int, default=8)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    q = common.load_q(a.weights, a.data, a.qcache, wqmax=(1 << (a.wbits - 1)) - 1)
    _, test = common.split(a.data)
    pzs = [p for p, _ in test[:a.n]]
    t0 = time.time()
    with mp.Pool(min(a.workers, a.n)) as pool:
        gold = pool.map(golden, [(q, p, a.rounds) for p in pzs])
    t_gold = time.time() - t0

    model = tg.GpuIntTRM(q, dev)
    units_t = torch.as_tensor(tg.UNITS, device=dev)
    dg = torch.as_tensor(np.stack(pzs), dtype=torch.int64, device=dev)
    t0 = time.time()
    with torch.no_grad():
        x, y, z = model.init_state(dg)
        mism = 0
        for r in range(a.rounds):
            for _ in range(3):
                inj = tg.sat16(y + x)
                for _ in range(6):
                    z = model.net(z, inj)
                y = model.net(y, z)
            ans, qh = model.heads(y)
            ok, _, _ = tg.check_batch(ans, dg, units_t)
            yn, zn, an, qn, okn = y.cpu().numpy(), z.cpu().numpy(), ans.cpu().numpy(), qh.cpu().numpy(), ok.cpu().numpy()
            for i in range(a.n):
                gy, gz, ga, gq, gok = gold[i][r]
                same = (np.array_equal(gy, yn[i]) and np.array_equal(gz, zn[i]) and np.array_equal(ga, an[i])
                        and gq == qn[i] and gok == okn[i])
                if not same:
                    mism += 1
                    print(f"MISMATCH puzzle {i} round {r + 1}: y {np.sum(gy != yn[i])} z {np.sum(gz != zn[i])} "
                          f"ans {np.sum(ga != an[i])} q {gq} vs {qn[i]}")
    t_gpu = time.time() - t0
    res = {"wbits": a.wbits, "puzzles": a.n, "rounds": a.rounds, "compared_states": a.n * a.rounds, "mismatches": mism,
           "device": str(torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"),
           "golden_seconds": round(t_gold, 1), "gpu_seconds": round(t_gpu, 1)}
    print(json.dumps(res))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    sys.exit(1 if mism else 0)


if __name__ == "__main__":
    main()
