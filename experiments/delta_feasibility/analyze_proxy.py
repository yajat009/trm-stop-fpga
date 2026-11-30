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
        self.site_stats = {}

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
        st = self.site_stats.setdefault((self.kind, site), [0, 0])
        st[0] += n * macs_per_input
        st[1] += a.size * macs_per_input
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


def _one_puzzle(job):
    """Worker: float trace plus every threshold for one puzzle."""
    q, fp, pz, sol, rounds, thrs = job
    cfg = tm.LoopCfg(rounds, 3, 6)
    ft = tm.FloatTRM(fp).solve(tm.digits_to_tokens(pz), cfg)
    out = {"float": [bool(np.array_equal(t[0], sol)) for t in ft]}
    for thr in thrs:
        m = DeltaTRM(q, thr)
        res = m.run(pz, cfg)
        out[thr] = {"correct": [bool(np.array_equal(a, sol)) for a, _, _ in res],
                    "answers": [a for a, _, _ in res],
                    "sent": [s for _, s, _ in res], "total": [t for _, _, t in res],
                    "sites": m.site_stats}
    return out


def main():
    import multiprocessing as mp
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(ROOT, "build", "proxy", "weights.npz"))
    ap.add_argument("--puzzles", type=int, default=60)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--thr", default="0,1,2,3")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    thrs = [int(t) for t in a.thr.split(",")]
    fp = load_float(a.weights)
    q = tm.quantize(fp, tm.calibrate(fp, [p for p, _ in puzzles(8, 777)], tm.LoopCfg(4, 3, 6)))
    test = puzzles(a.puzzles, 2024)
    with mp.Pool(a.workers) as pool:
        res = pool.map(_one_puzzle, [(q, fp, p, s, a.rounds, thrs) for p, s in test])
    n, R = len(res), a.rounds
    print(f"proxy model, {n} easy test puzzles, {R} rounds of T=3, n=6 (21 passes per round)")
    acc = lambda key: np.mean([[r[key][i] if key == "float" else r[key]["correct"][i] for i in range(R)] for r in res], axis=0)  # noqa: E731
    print("accuracy by round (exact puzzle):")
    print("  float         " + " ".join(f"{v:.2f}" for v in acc("float")))
    for thr in thrs:
        print(f"  thr {thr:<2}        " + " ".join(f"{v:.2f}" for v in acc(thr)))
    print("share of multiply-adds still done, by round (round 1 includes the first, dense pass):")
    for thr in thrs:
        per = [sum(r[thr]["sent"][i] for r in res) / sum(r[thr]["total"][i] for r in res) for i in range(R)]
        tot = sum(sum(r[thr]["sent"]) for r in res) / sum(sum(r[thr]["total"]) for r in res)
        # work only up to (and including) the first round whose answer is correct
        s_pre = t_pre = 0
        for r in res:
            c = r[thr]["correct"]
            k = c.index(True) if True in c else R - 1
            s_pre += sum(r[thr]["sent"][:k + 1]); t_pre += sum(r[thr]["total"][:k + 1])
        print(f"  thr {thr:<2} total {tot:5.1%} | until first correct {s_pre / t_pre:5.1%} | by round "
              + " ".join(f"{v:4.0%}" for v in per))
    print("share still done per site at thr 0 (z = latent update, y = answer update):")
    agg = {}
    for r in res:
        for k, (sv, tv) in r[thrs[0]]["sites"].items():
            e = agg.setdefault(k, [0, 0]); e[0] += sv; e[1] += tv
    for (kind, site), (sv, tv) in sorted(agg.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        print(f"  {site:<12} {kind}: {sv / tv:5.1%}")
    # free stop signal: first round where the answer equals the previous round's answer
    for thr in thrs:
        stops, ok = [], 0
        for r in res:
            ans = r[thr]["answers"]
            k = next((i for i in range(1, R) if np.array_equal(ans[i], ans[i - 1])), R - 1)
            stops.append(k + 1); ok += r[thr]["correct"][k]
        print(f"  thr {thr}: 'answer unchanged' stop fires at round {np.mean(stops):.1f} on average, "
              f"accuracy at that stop {ok / n:.2f} (vs {acc(thr)[-1]:.2f} after {R} rounds)")


if __name__ == "__main__":
    main()
