"""How many int8 matmul inputs change between consecutive calls of the same kind?

For every matmul input site in the int8 golden model (token-mix gate/up input,
token-mix down input h, channel-mix gate/up input, channel-mix down input h),
compare the int8 values with the previous call of the same kind (z-update vs
y-update) and count elements with |change| > thr. Weighted by the MACs each
input drives, this is the share of work a delta engine would still do.

    python3 experiments/delta_feasibility/change_rate.py [--rounds 4] [--puzzles 3]

WARNING: with no trained checkpoint this runs on random TRM-shaped weights,
so the numbers say nothing about a real model. It is the measuring tool for
the week-1 kill test, ready for real weights.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "golden"))
import trm_int as ti  # noqa: E402
import trm_model as tm  # noqa: E402
from run_model import make_puzzles  # noqa: E402

THRS = (0, 1, 2, 4, 8)


class Probe(tm.IntTRM):
    def __init__(self, q):
        super().__init__(q)
        self.kind = "z"
        self.prev = {}
        self.log = []      # (pass_idx, kind, site, macs_per_input, {thr: changed_fraction})
        self.pass_idx = 0

    def _site(self, site, arr, macs_per_input):
        key = (self.kind, site)
        if key in self.prev:
            d = np.abs(arr - self.prev[key])
            self.log.append((self.pass_idx, self.kind, site, macs_per_input,
                             {t: float(np.mean(d > t)) for t in THRS}, arr.size))
        self.prev[key] = arr.copy()

    def _swiglu_logged(self, a, sp, site, out_dim):
        hid = sp["Wg"].shape[0]
        self._site(site + ".in", a, 2 * hid)
        gate = ti.requant_v(a @ sp["Wg"].T, sp["mg"], sp["sg"], 8)
        up = ti.requant_v(a @ sp["Wu"].T, sp["mu"], sp["su"], 8)
        h = ti.requant_v(np.asarray(sp["lut"])[gate + 128] * up, sp["mh"], sp["sh"], 8)
        self._site(site + ".h", h, out_dim)
        return ti.requant_v(h @ sp["Wd"].T, sp["md"], sp["sd"], 16)

    def sub_tok(self, h, sp):
        a = np.pad(ti.requant_v(h.T, sp["m_in"], sp["s_in"], 8), ((0, 0), (0, tm.L_PAD - tm.L)))
        t = self._swiglu_logged(a, sp, f"l{self.layer}.tok", tm.L)
        r = ti.sat_v(ti.rshift_round_v(h.T, sp["rsh"]) + t, 16)
        return ti.rmsnorm_v(r, self.q["g_tok"], self.q["gshift"]).T

    def sub_ch(self, h, sp):
        a = ti.requant_v(h, sp["m_in"], sp["s_in"], 8)
        c = self._swiglu_logged(a, sp, f"l{self.layer}.ch", tm.D)
        r = ti.sat_v(ti.rshift_round_v(h, sp["rsh"]) + c, 16)
        return ti.rmsnorm_v(r, self.q["g_ch"], self.q["gshift"])

    def net(self, h, inj):
        h = ti.sat_v(h + inj, 16)
        for self.layer, lq in enumerate(self.q["layers"]):
            h = self.sub_tok(h, lq["tok"])
            h = self.sub_ch(h, lq["ch"])
        self.pass_idx += 1
        return h

    def round(self, x, y, z, cfg):
        for _ in range(cfg.t_rec):
            inj = ti.sat_v(y + x, 16)
            for _ in range(cfg.n_lat):
                self.kind = "z"
                z = self.net(z, inj)
            self.kind = "y"
            y = self.net(y, z)
        return y, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--puzzles", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = tm.LoopCfg(a.rounds, 3, 6)
    fp = tm.init_float_params(a.seed)
    pz = make_puzzles(a.puzzles + 2, a.seed + 1)
    q = tm.quantize(fp, tm.calibrate(fp, [p for p, _ in pz[:2]], tm.LoopCfg(2, 1, 1)))
    rows = []
    for p, _ in pz[2:]:
        m = Probe(q)
        m.solve(p, cfg)
        rows += m.log
    # MAC-weighted share of work still needed, per threshold; by pass bucket
    passes = max(r[0] for r in rows) + 1
    print(f"random-weight model, {a.puzzles} puzzles, {a.rounds} rounds x 21 passes = {passes} passes")
    print("share of multiply-adds a delta engine must still do (lower is better):")
    buckets = [(1, 21), (21, 42), (42, passes)]
    print("  passes      " + "  ".join(f"thr>{t:<3}" for t in THRS))
    for lo, hi in buckets:
        sel = [r for r in rows if lo <= r[0] < hi]
        if not sel:
            continue
        w = np.array([r[3] * r[5] for r in sel], dtype=float)
        cells = [np.sum(w * np.array([r[4][t] for r in sel])) / np.sum(w) for t in THRS]
        print(f"  {lo:>3}-{hi - 1:<4}    " + "  ".join(f"{c:7.1%}" for c in cells))
    print("by site (all passes, thr>0):")
    for site in sorted({r[2] for r in rows}):
        sel = [r for r in rows if r[2] == site]
        for kind in ("z", "y"):
            k = [r[4][0] for r in sel if r[1] == kind]
            if k:
                print(f"  {site:<10} {kind}-update: {np.mean(k):6.1%} of inputs change")


if __name__ == "__main__":
    main()
