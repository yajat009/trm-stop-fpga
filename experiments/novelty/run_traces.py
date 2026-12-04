"""Record per-y-update traces for k symmetry copies of each puzzle (P0, P1, P3).

    python run_traces.py --weights W --data test.csv --seed 0 --copies 16 --rounds 16 --out results/novelty/traces_seed0.npz

Copy 0 is always the identity (the plain puzzle) with the standard y_init.
--source y: copies 1..k-1 are the plain puzzle with the blank cells of y
resampled as in GAR (arXiv 2610.16427); --source sym+y: a symmetry copy and
a resampled y. Copies 1..k-1 are random
Sudoku symmetries drawn from numpy default_rng([seed, puzzle index]), so a
seed fixes the transforms. All 1,200 puzzles of the common split are run
(the first 200 are validation). Arrays have shape [puzzles, copies, updates]
with 3 updates (y updates) per round. Correctness is judged in the copy's own
frame; the transform is a bijection, so this equals correctness after
mapping the answer back.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
import trm_gpu as tg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--copies", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=None, help="only the first n puzzles (smoke test)")
    ap.add_argument("--qcache", default=None)
    ap.add_argument("--wbits", type=int, default=8, help="SwiGLU weight bits: 8, 4 (P5) or 2 (= ternary, absmean scale)")
    ap.add_argument("--source", default="sym", choices=("sym", "y", "sym+y"),
                    help="restart source for copies 1..k-1: symmetry copy (sym), GAR answer "
                         "resampling on the plain puzzle (y), or both (sym+y)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pow2", action="store_true", help="shift-only requant (multipliers rounded to powers of two)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    q = common.load_q(a.weights, a.data, a.qcache, wqmax=(1 << (a.wbits - 1)) - 1)
    if a.pow2:
        q = common.pow2_requant(q)
    val, test = common.split(a.data)
    allp = (val + test)[:a.limit]
    N, K = len(allp), a.copies
    puz = np.zeros((N, K, 81), np.int64); sol = np.zeros((N, K, 81), np.int64)
    perms = np.zeros((N, K, 10), np.int64); srcs = np.zeros((N, K, 81), np.int64)
    for i, (p, s) in enumerate(allp):
        rng = np.random.default_rng([a.seed, i])
        for c in range(K):
            tf = tg.identity_transform() if (c == 0 or a.source == "y") else tg.random_transform(rng)
            puz[i, c], sol[i, c] = tg.apply_transform(p, tf), tg.apply_transform(s, tf)
            assert np.array_equal(tg.invert_transform(sol[i, c], tf), s)
            perms[i, c], srcs[i, c] = tf
    model = tg.GpuIntTRM(q, dev)
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:7.0f}s] {m}", flush=True)  # noqa: E731
    eps_fn = None
    if a.source in ("y", "sym+y"):
        D = int(model.y_init.shape[-1])

        def eps_fn(lo, hi):
            # Row r = puzzle i, copy c. Draws depend only on (seed, i, c), not on the batch.
            e = np.zeros((hi - lo, 81, D)); keep = np.zeros(hi - lo, bool)
            for j, r in enumerate(range(lo, hi)):
                i, c = divmod(r, K)
                if c == 0:
                    keep[j] = True
                else:
                    e[j] = np.random.default_rng([a.seed, i, c, 4242]).standard_normal((81, D))
            return e, keep
    tr = tg.run_traces(model, puz.reshape(N * K, 81), sol.reshape(N * K, 81), a.rounds, batch=a.batch, log=log,
                       keep_answers=True, eps_fn=eps_fn)
    el = time.time() - t0
    ans = tr.pop("ans").reshape(N, K, a.rounds, 81)
    out = {k: v.reshape(N, K, -1) for k, v in tr.items()}
    # answers mapped back to the original frame: orig[src[i]] = inv_perm[copy[i]]
    back = np.zeros_like(ans)
    for i in range(N):
        for c in range(K):
            inv = np.argsort(perms[i, c])
            back[i, c][:, srcs[i, c]] = inv[ans[i, c]]
    out["ans"] = back
    orig = np.stack([s for _, s in allp])
    hit = out["correct"][:, :, 2::3]                       # correct after each round
    same = (back == orig[:, None, None, :]).all(-1)
    assert np.array_equal(hit, same), "mapped-back answers disagree with the correct flags"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **out, perms=perms.astype(np.int8), srcs=srcs.astype(np.int8),
                        n_val=common.N_VAL, seed=a.seed, source=a.source, wbits=a.wbits, rounds=a.rounds, seconds=el,
                        device=str(torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"))
    c0 = out["correct"][:, 0]
    print(f"done in {el:.0f} s ({N * K * a.rounds / el:.1f} puzzle-rounds/s). identity copy accuracy by round:",
          " ".join(f"{v:.3f}" for v in c0[:, 2::3].mean(0)))


if __name__ == "__main__":
    main()
