"""N3: checker gate against halting-head gate, and D4 symmetry racing, on
16 x 16 N-Queens completion (Claude, 2026-12-03).

Input: results/nqueens/traces_nq16_k8_seed{0,1,2}.npz from train_nq.py trace
(copy 0 = the plain puzzle; copies 1..7 = random D4 symmetries; per round:
correct, chk (exact checker), q (halting logit)). The first 200 puzzles are
validation and are left out. Uses the same harness as analyze_gar.py:
  halt gate  : a block of d rounds; commit if q >= 0 at its end (GAR-style),
               else restart with the next copy; fallback = highest q.
  check gate : the exact checker after every round; first certificate wins.
  race k     : k copies in parallel; first certificate wins (budget 16).

    python experiments/nqueens/analyze_nq.py
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "novelty"))
from analyze_gar import paired, race, seq_restarts, summ  # noqa: E402


def load(p):
    d = np.load(p)
    nv = int(d["n_val"])
    return {"chk": d["chk"][nv:], "cor": d["correct"][nv:], "q": d["q"][nv:], "seed": int(d["seed"])}


def main():
    files = sorted(glob.glob("results/nqueens/traces_nq16_k8_seed*.npz"))
    rng = np.random.default_rng(0)
    res, raw = {"per_seed": {}}, {}
    for f in files:
        t = load(f)
        s = t["seed"]
        K = t["chk"].shape[1]
        assert not (t["chk"] & ~t["cor"]).any()
        out = {}
        for gate in ("halt", "haltearly", "check"):
            for d in (2, 4, 8, 16):
                for R in sorted({0, 1, 3, K - 1}):
                    o = seq_restarts(t, d, R, gate)
                    out[f"{gate}|d{d}|R{R}"] = summ(o); raw[(s, gate, d, R)] = o
        for k in (1, 2, 4, K):
            o = race(t, k); out[f"race|k{k}"] = summ(o); raw[(s, "race", k)] = o
        out["n_test"] = int(t["chk"].shape[0])
        res["per_seed"][s] = out
    seeds = sorted(res["per_seed"])
    keys = [k for k in res["per_seed"][seeds[0]] if k != "n_test"]
    res["summary"] = {k: {m: float(np.mean([res["per_seed"][s][k][m] for s in seeds]))
                          for m in res["per_seed"][seeds[0]][k]} for k in keys}
    pool = lambda key, fld: np.concatenate([raw[(s,) + key][fld] for s in seeds])  # noqa: E731
    K = max(int(k.split("R")[1]) for k in keys if "|R" in k)
    res["paired"] = {
        f"check d16 R{K} - halt d16 R{K} (with fallback)": paired(pool(("check", 16, K), "with_fallback"),
                                                                  pool(("halt", 16, K), "with_fallback"), rng),
        f"race k{K + 1} - race k1": paired(pool(("race", K + 1), "gated_correct"), pool(("race", 1), "gated_correct"), rng),
    }
    res["seeds"] = seeds
    os.makedirs("results/nqueens", exist_ok=True)
    json.dump(res, open("results/nqueens/nq16_analysis.json", "w"), indent=1)
    S = res["summary"]
    print(f"seeds {seeds}; test puzzles per seed {res['per_seed'][seeds[0]]['n_test']}")
    print("| Method | Accuracy (gated) | With fallback | Wrong accepts (per seed) | Work (copy-rounds) |")
    print("|---|---|---|---|---|")
    for k in keys:
        v = S[k]
        print(f"| {k} | {v['acc_gated']:.1%} | {v['acc_with_fallback']:.1%} | {v['wrong_accepts']:.1f} | {v['work_mean']:.2f} |")
    for n, v in res["paired"].items():
        print(f"{n}: {v[0]:+.2%} [{v[1]:+.2%}, {v[2]:+.2%}]")


if __name__ == "__main__":
    main()
