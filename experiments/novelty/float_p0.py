"""Float (fp32 numpy) accuracy of extA on the same 1,000-puzzle test split as
the int8 results (common.split, seed 31337), for P0. Claude, 2026-12-03.
Replaces the CPU stop-rule job that hit its 6 h limit. The 93.7% float number
quoted before came from the training-time eval (2,000 puzzles, seed 123, bf16).

    python experiments/novelty/float_p0.py --weights build/extA/weights.npz --data build/data/test.csv
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "golden"))
sys.path.insert(0, HERE)
import common  # noqa: E402
import stop_rules as sr  # noqa: E402
import trm_int as ti  # noqa: E402
import trm_model as tm  # noqa: E402

FP = None


def _init(w):
    global FP
    FP = sr.load_float(w)
    np.seterr(all="ignore")


def _run(job):
    pz, sol = job
    out = tm.FloatTRM(FP).solve(tm.digits_to_tokens(pz), tm.LoopCfg(16, 3, 6))
    cor = [bool(np.array_equal(np.asarray(t[0]), sol)) for t in out]
    chk = [bool(ti.sudoku_check(np.asarray(t[0]), pz)) for t in out]
    q = [float(t[1]) for t in out]
    return cor, chk, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/novelty/float_p0.json")
    a = ap.parse_args()
    _, test = common.split(a.data)
    with Pool(a.workers, initializer=_init, initargs=(a.weights,)) as p:
        res = p.map(_run, test, chunksize=8)
    cor = np.array([r[0] for r in res]); chk = np.array([r[1] for r in res]); q = np.array([r[2] for r in res])
    first_q = [int(np.argmax(qq > 0)) if (qq > 0).any() else -1 for qq in q]
    out = {"n_test": len(test), "acc_by_round": cor.mean(0).round(4).tolist(),
           "checker_wrong": int((chk & ~cor).sum()),
           "checker_stop_acc": float(chk.any(1).mean()),
           "checker_stop_mean_rounds": float(np.where(chk.any(1), chk.argmax(1) + 1, 16).mean()),
           "halt_first_q_gt0_wrong": int(sum(1 for i, r in enumerate(first_q) if r >= 0 and not cor[i, r]))}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
