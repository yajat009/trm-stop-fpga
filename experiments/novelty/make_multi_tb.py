"""Test data for hls/tb/tb_multi.cpp (Claude, 2026-12-02).

    python make_multi_tb.py --case fast --ns 2 --out build/multi_fast
    python make_multi_tb.py --case real --ns 2 --weights W --data test.csv --qcache Q --out build/multi_real

fast: random-weight model, T = 1, n = 1, fixed budget 2, no race, 5 jobs
      with random symmetries. Checks every slot bit for bit (answer, q).
real: trained model, T = 3, n = 6, checker rule with budget 2, race mode,
      groups of 2 copies and a single job. Checks certify, kill, skip and
      the mapped-back answer.
Expected records come from ref_controller.py driven by the numpy golden model.
"""
from __future__ import annotations

import argparse
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
import ref_controller as rc  # noqa: E402
import trm_gpu as tg  # noqa: E402
import trm_int as ti  # noqa: E402
import trm_model as tm  # noqa: E402
from run_model import export, make_puzzles  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=("fast", "real"), required=True)
    ap.add_argument("--ns", type=int, default=2)
    ap.add_argument("--weights"); ap.add_argument("--data"); ap.add_argument("--qcache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--wbits", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(5)
    if a.case == "fast":
        cfg = tm.LoopCfg(2, 1, 1)
        fp = tm.init_float_params(0)
        pz = make_puzzles(4, 1)
        q = tm.quantize(fp, tm.calibrate(fp, [p for p, _ in pz[:2]], cfg), (1 << (a.wbits - 1)) - 1)
        base = [np.array(make_puzzles(5, 7)[i][0]) for i in range(5)]
        jobs = []
        for i, p in enumerate(base):
            tf = tg.identity_transform() if i == 0 else tg.random_transform(rng)
            jobs.append({"group": i, "perm": tf[0], "src": tf[1], "puz": tg.apply_transform(p, tf)})
        stop = {"rule": ti.RULE_FIXED, "k": 2, "thresh": 0, "stable_n": 1}
        race = False
    else:
        cfg = tm.LoopCfg(2, 3, 6)
        q = common.load_q(a.weights, a.data, a.qcache)
        _, test = common.split(a.data)
        # Pick a puzzle where copy 1 certifies after round 1 but copy 0 does not, so with
        # NS = 2 copy 0 is killed and queued copy 2 is skipped. Search with the torch path.
        import torch
        gm = tg.GpuIntTRM(q, torch.device("cpu"))
        units = torch.as_tensor(tg.UNITS)
        found = None
        for idx in range(40):
            r2 = np.random.default_rng([99, idx])
            tfs = [tg.identity_transform()] + [tg.random_transform(r2) for _ in range(2)]
            pz = np.stack([tg.apply_transform(test[idx][0], t) for t in tfs])
            sl = np.stack([tg.apply_transform(test[idx][1], t) for t in tfs])
            tr = tg.run_traces(gm, pz, sl, 1)
            ok = tr["chk"][:, -1]
            if not ok[0] and ok[1]:
                found = (idx, tfs); break
        assert found, "no suitable puzzle in the first 40"
        idx, tfs = found
        jobs = [{"group": 0, "perm": t[0], "src": t[1], "puz": tg.apply_transform(test[idx][0], t)} for t in tfs]
        for g, i in ((1, idx + 1), (2, idx + 2)):     # two more single-copy groups
            tf = tg.random_transform(rng)
            jobs.append({"group": g, "perm": tf[0], "src": tf[1], "puz": tg.apply_transform(test[i][0], tf)})
        print("race puzzle: test index", idx)
        stop = {"rule": ti.RULE_CHECK, "k": 2, "thresh": 0, "stable_n": 1}
        race = True
    model = tm.IntTRM(q)
    cache = {}

    def round_fn(j, r):
        if j not in cache:
            x, y, z = model.init_state(jobs[j]["puz"])
            cache[j] = [(x, y, z)]
        while len(cache[j]) <= r:
            x, y, z = cache[j][-1][:3]
            y, z = model.round(x, y, z, cfg)
            ans, qh = model.heads(y)
            cache[j].append((x, y, z, np.asarray(ans), qh, ti.sudoku_check(ans, jobs[j]["puz"])))
        return cache[j][r][3], cache[j][r][4], cache[j][r][5]

    recs, steps, sr = rc.reference_controller(round_fn, jobs, a.ns, cfg.n_sup, stop, race)
    if a.case == "real":   # a certified answer, mapped back, must be the true solution
        sols = {0: test[idx][1], 1: test[idx + 1][1], 2: test[idx + 2][1]}
        for j, reason, _, _, back in recs:
            if reason == rc.R_CERT:
                assert np.array_equal(back, sols[jobs[j]["group"]]), "mapped-back answer is wrong"
    export(q, os.path.join(a.out, "params.txt"))
    with open(os.path.join(a.out, "jobs.txt"), "w") as f:
        f.write(f"{cfg.n_sup} {cfg.t_rec} {cfg.n_lat} {stop['rule']} {stop['k']} {stop['thresh']} "
                f"{stop['stable_n']} {int(race)} {len(jobs)}\n")
        for jb in jobs:
            f.write(" ".join(map(str, [jb["group"], *jb["puz"], *jb["perm"], *jb["src"]])) + "\n")
    with open(os.path.join(a.out, "expected.txt"), "w") as f:
        f.write(f"{len(recs)} {steps} {sr}\n")
        for j, reason, r, qv, back in recs:
            f.write(" ".join(map(str, [j, reason, r, qv, *back])) + "\n")
    print(f"{a.case}: {len(jobs)} jobs, NS={a.ns}: {len(recs)} records, {steps} steps, {sr} slot-rounds;",
          "reasons", [r[1] for r in recs], "rounds", [r[2] for r in recs])


if __name__ == "__main__":
    main()
