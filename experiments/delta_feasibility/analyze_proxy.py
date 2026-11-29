"""Kill-test proxy on the trained stand-in model (build/proxy/weights.npz).

For thresholds thr in {0, 1, 2, 4, 8} (int8 steps), runs the int8 golden
model with a delta engine in front of every matmul: an input is re-sent only
when it moved more than thr from the value last sent for that site and call
kind (z-update or y-update); the matmul uses the last-sent values. thr = 0 is
exactly the dense int8 model. Reports, per threshold:
  * exact-puzzle accuracy after each round (vs dense int8 and float),
  * share of multiply-adds still done (MAC-weighted sent fraction),
  * the same share counted only up to the first round the checker accepts,
  * the round where "nothing above thr changed" fires (the free stop signal).

    python3 experiments/delta_feasibility/analyze_proxy.py [--puzzles 40] [--rounds 8]
"""
from __future__ import annotations

import argparse
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "golden"))
import trm_int as ti  # noqa: E402
import trm_model as tm  # noqa: E402
from gen_vectors import valid_grid  # noqa: E402


def load_float(path):
    w = np.load(path)
    p = {k: w[k] for k in ("embed", "puz", "y_init", "z_init", "lm", "q_w")}
    p["q_b"] = np.float32(w["q_b"])
    p["layers"] = [{k: w[f"l{i}.{k}"] for k in ("tok_g", "tok_u", "tok_d", "ch_g", "ch_u", "ch_d")}
                   for i in range(tm.N_LAYERS)]
    return p


def puzzles(n, seed, keep=(0.45, 0.55)):
    r = random.Random(seed)
    out = []
    for _ in range(n):
        sol = valid_grid(r)
        k = r.uniform(*keep)
        out.append((np.array([v if r.random() < k else 0 for v in sol]), np.array(sol)))
    return out


class DeltaTRM(tm.IntTRM):
    """Int8 golden model with a thresholded delta encoder before every matmul."""

    def __init__(self, q, thr):
        super().__init__(q)
        self.thr = thr
        self.kind = "z"
        self.last = {}
        self.sent = 0
        self.total = 0
        self.pass_sent = 0
        self.pass_total = 0

    def _send(self, site, a, macs_per_input):
        key = (self.kind, site)
        if key not in self.last:            # first call: everything is sent
            self.last[key] = a.copy()
            n = a.size
        else:
            last = self.last[key]
            move = np.abs(a - last) > self.thr
            last[move] = a[move]
            n = int(move.sum())
        self.pass_sent += n * macs_per_input
        self.pass_total += a.size * macs_per_input
        return self.last[key]

    def _swiglu(self, a, sp, site, out_dim):
        hid = sp["Wg"].shape[0]
        a = self._send(site + ".in", a, 2 * hid)
        gate = ti.requant_v(a @ sp["Wg"].T, sp["mg"], sp["sg"], 8)
        up = ti.requant_v(a @ sp["Wu"].T, sp["mu"], sp["su"], 8)
        h = ti.requant_v(np.asarray(sp["lut"])[gate + 128] * up, sp["mh"], sp["sh"], 8)
        h = self._send(site + ".h", h, out_dim)
        return ti.requant_v(h @ sp["Wd"].T, sp["md"], sp["sd"], 16)

    def sub_tok(self, h, sp):
        a = np.pad(ti.requant_v(h.T, sp["m_in"], sp["s_in"], 8), ((0, 0), (0, tm.L_PAD - tm.L)))
        t = self._swiglu(a, sp, f"l{self.layer}.tok", tm.L)
        r = ti.sat_v(ti.rshift_round_v(h.T, sp["rsh"]) + t, 16)
        return ti.rmsnorm_v(r, self.q["g_tok"], self.q["gshift"]).T

    def sub_ch(self, h, sp):
        a = ti.requant_v(h, sp["m_in"], sp["s_in"], 8)
        c = self._swiglu(a, sp, f"l{self.layer}.ch", tm.D)
        r = ti.sat_v(ti.rshift_round_v(h, sp["rsh"]) + c, 16)
        return ti.rmsnorm_v(r, self.q["g_ch"], self.q["gshift"])

    def net(self, h, inj):
        h = ti.sat_v(h + inj, 16)
        for self.layer, lq in enumerate(self.q["layers"]):
            h = self.sub_tok(h, lq["tok"])
            h = self.sub_ch(h, lq["ch"])
        return h

    def run(self, digits, cfg):
        """Per round: (answer, work_share_this_round, nothing_changed)."""
        x, y, z = self.init_state(np.asarray(digits))
        out = []
        for _ in range(cfg.n_sup):
            self.pass_sent = self.pass_total = 0
            for _ in range(cfg.t_rec):
                inj = ti.sat_v(y + x, 16)
                for _ in range(cfg.n_lat):
                    self.kind = "z"
                    z = self.net(z, inj)
                self.kind = "y"
                y = self.net(y, z)
            ans, _ = self.heads(y)
            out.append((ans, self.pass_sent, self.pass_total))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(ROOT, "build", "proxy", "weights.npz"))
    ap.add_argument("--puzzles", type=int, default=40)
    ap.add_argument("--rounds", type=int, default=8)
    a = ap.parse_args()
    fp = load_float(a.weights)
    cfg = tm.LoopCfg(a.rounds, 3, 6)
    calib_set = puzzles(8, 777)
    q = tm.quantize(fp, tm.calibrate(fp, [p for p, _ in calib_set], tm.LoopCfg(4, 3, 6)))
    test = puzzles(a.puzzles, 2024)

    fm = tm.FloatTRM(fp)
    facc = np.zeros(a.rounds)
    for pz, sol in test:
        tr = fm.solve(tm.digits_to_tokens(pz), cfg)
        facc += np.array([np.array_equal(t[0], sol) for t in tr])
    print(f"proxy model, {a.puzzles} easy test puzzles, {a.rounds} rounds of T=3, n=6")
    print("float exact-puzzle accuracy by round: " + " ".join(f"{v:.2f}" for v in facc / a.puzzles))

    for thr in (0, 1, 2, 4, 8):
        acc = np.zeros(a.rounds)
        sent = tot = sent_pre = tot_pre = 0
        quiet_rounds = []
        for pz, sol in test:
            m = DeltaTRM(q, thr)
            res = m.run(pz, cfg)
            solved_at = next((i for i, (ans, _, _) in enumerate(res) if np.array_equal(ans, sol)), None)
            for i, (ans, s, t) in enumerate(res):
                acc[i] += np.array_equal(ans, sol)
                sent += s; tot += t
                if solved_at is None or i <= solved_at:
                    sent_pre += s; tot_pre += t
            # round after which the answer never changes again (stop signal proxy)
            last_change = max([i for i in range(1, len(res)) if not np.array_equal(res[i][0], res[i - 1][0])], default=0)
            quiet_rounds.append(last_change + 1)
        tag = "exact (thr 0)" if thr == 0 else f"delta thr>{thr}"
        print(f"{tag:>13}: acc by round " + " ".join(f"{v:.2f}" for v in acc / a.puzzles)
              + f" | work done {sent / tot:5.1%} (until solved: {sent_pre / tot_pre:5.1%})"
              + f" | answer settles by round {np.mean(quiet_rounds):.1f} on average")


if __name__ == "__main__":
    main()
