"""Bit-exact check of experiments/baselines/cpu_int8.cpp against the golden
int8 model (golden/trm_model.py IntTRM) on extA: answers and halting logits
after every round. Claude, 2026-12-04.

    python experiments/baselines/check_cpu_int8.py --binary build/cpu_int8 --puzzles 5 --rounds 4
"""
import argparse
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "golden"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "novelty"))
import common  # noqa: E402
import trm_model as tm  # noqa: E402
from run_model import export  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--weights", default=os.path.join(ROOT, "build/extA/weights.npz"))
    ap.add_argument("--data", default=os.path.join(ROOT, "build/data/test.csv"))
    ap.add_argument("--puzzles", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "build/cpu_int8_check"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    q = common.load_q(a.weights, a.data, os.path.join(ROOT, "build/q_extA_local.pkl"))
    export(q, os.path.join(a.out, "params.txt"))
    _, test = common.split(a.data)
    pz = [p for p, _ in test[:a.puzzles]]
    with open(os.path.join(a.out, "puzzles.txt"), "w") as f:
        for p in pz:
            f.write("".join(str(int(v)) for v in p) + "\n")
    out = subprocess.run([a.binary, os.path.join(a.out, "params.txt"), os.path.join(a.out, "puzzles.txt"),
                          str(a.rounds), str(a.threads)], capture_output=True, text=True, check=True).stdout.split("\n")
    got = [l.split() for l in out if l.strip()]
    model = tm.IntTRM(q)
    k, mism = 0, 0
    for p in pz:
        tr = model.solve(p, tm.LoopCfg(a.rounds, 3, 6))
        for (r, ans, qh, *_ ) in tr:
            g = got[k]; k += 1
            ok = int(g[0]) == r and int(g[1]) == int(qh) and g[2] == "".join(str(int(v)) for v in ans)
            mism += not ok
    print(f"compared {k} (puzzle, round) states: {mism} mismatches -> {'BIT-EXACT' if mism == 0 else 'MISMATCH'}")
    sys.exit(1 if mism else 0)


if __name__ == "__main__":
    main()
