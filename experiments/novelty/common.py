"""Shared setup for the novelty experiments (Claude, 2026-12-02).

The quantized model and the data split are the same as in
golden/stop_rules.py with --data: calibration on 8 test puzzles (seed 777),
then 1,200 puzzles (seed 31337): the first 200 are validation, the rest test.
"""
from __future__ import annotations

import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "golden"))
import stop_rules as sr  # noqa: E402
import trm_model as tm  # noqa: E402

N_VAL, N_TEST = 200, 1000


def load_q(weights, data, cache=None, wqmax=127):
    """Quantized params, built exactly as golden/stop_rules.py builds them
    (wqmax = 7 gives int4 SwiGLU weights, P5)."""
    if cache and os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)
    fp = sr.load_float(weights)
    cal = sr.extreme_puzzles(data, 8, 777)
    q = tm.quantize(fp, tm.calibrate(fp, [p for p, _ in cal], tm.LoopCfg(4, 3, 6)), wqmax)
    if cache:
        with open(cache, "wb") as f:
            pickle.dump(q, f)
    return q


def split(data):
    """(val, test): lists of (puzzle, solution) digit arrays."""
    allp = sr.extreme_puzzles(data, N_VAL + N_TEST, 31337)
    return allp[:N_VAL], allp[N_VAL:]


def pow2_requant(q):
    """Shift-only requantization (branch larger): every requant multiplier m is
    replaced by the nearest power of two in the log domain, so requant(acc) =
    sat((acc << k + rnd) >> s) needs no multiplier. Shifts and all weights stay.
    Returns a new dict; the RMSNorm gain and the heads' multiplier are included."""
    import copy
    import numpy as np
    q = copy.deepcopy(q)

    def p2(m):
        m = np.asarray(m, dtype=np.int64)
        e = np.round(np.log2(np.maximum(m, 1))).astype(np.int64)
        return (np.int64(1) << e) if m.ndim else int(1 << int(e))
    for lq in q["layers"]:
        for blk in ("tok", "ch"):
            sp = lq[blk]
            for k in ("mg", "mu", "md", "mh", "m_in"):
                sp[k] = p2(sp[k])
    q["m_head"] = p2(q["m_head"])
    return q

