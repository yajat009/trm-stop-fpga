"""LS2 data: token sequences for TRM. Claude, 2026-12-04.

Cells (81, as in the Sudoku engine: L = 16 prefix + 81):
  [0, 2^k)                 truth-table bits (given)
  [2^k, 2^k + 2G)          gate j: literal a (cell 2j), literal b (cell 2j+1)
  2^k + 2G                 output literal
  rest                     padding
Input tokens:  0 pad, 1 blank (netlist cells), 2 bit 0, 3 bit 1.
Output tokens: 0 pad, 1 bit 0, 2 bit 1, 3 + lit, lit = 2 * node + complement.
Reference netlists come from ls.synth (heuristic, not optimal); unused gate
slots are filled with AND(const0, const0). Functions with more than G gates in
the reference are left out (counted).
Splits are by NPN class: test functions come from classes absent from training.
k = 4: exact NPN classes (222). k = 5: a necessary NPN invariant (onset size and
cofactor sizes) - a training function is rejected if its invariant equals that
of any test function, so no test class can appear in training.

    python experiments/logicsyn/data_ls.py --k 4 --G 16 --out results/logicsyn/data_k4
    python experiments/logicsyn/data_ls.py --k 5 --G 24 --train 400000 --out results/logicsyn/data_k5
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ls  # noqa: E402

CELLS = 81


def encode(tt, net, k, G):
    R = 1 << k
    x = np.zeros(CELLS, np.uint8)
    y = np.zeros(CELLS, np.uint8)
    for r in range(R):
        b = (tt >> r) & 1
        x[r] = 2 + b
        y[r] = 1 + b
    gates, (o, co) = net
    gates = list(gates) + [(0, 0, 0, 0)] * (G - len(gates))
    for j, (a, ca, b, cb) in enumerate(gates):
        x[R + 2 * j] = x[R + 2 * j + 1] = 1
        y[R + 2 * j] = 3 + 2 * a + ca
        y[R + 2 * j + 1] = 3 + 2 * b + cb
    x[R + 2 * G] = 1
    y[R + 2 * G] = 3 + 2 * o + co
    return x, y


def decode(yrow, k, G):
    """Model output tokens -> netlist (invalid tokens give an invalid netlist)."""
    R = 1 << k

    def lit(t):
        t = int(t) - 3
        return (t // 2, t % 2) if t >= 0 else (10 ** 6, 0)
    gates = []
    for j in range(G):
        a, ca = lit(yrow[R + 2 * j]); b, cb = lit(yrow[R + 2 * j + 1])
        gates.append((a, ca, b, cb))
    return gates, lit(yrow[R + 2 * G])


def invariant(tt, k):
    R, M = 1 << k, ls.mask(k)
    best = None
    for o in (0, 1):
        g = tt ^ (M if o else 0)
        cof = []
        for i in range(k):
            f0, f1 = ls.cofactors(g, i, k)
            c0 = bin(f0).count("1") // 2; c1 = bin(f1).count("1") // 2
            cof.append(tuple(sorted((c0, c1))))
        v = (bin(g).count("1"), tuple(sorted(cof)))
        best = v if best is None or v < best else best
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--G", type=int, required=True)
    ap.add_argument("--train", type=int, default=400000)
    ap.add_argument("--test", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    k, G = a.k, a.G
    assert (1 << k) + 2 * G + 1 <= CELLS
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    if k == 4:
        d = np.load("results/logicsyn/k4.npz")
        cls_id, ncls = d["cls_id"], len(d["classes"])
        test_cls = set(rng.choice(ncls, size=ncls // 5, replace=False).tolist())
        is_test = np.array([c in test_cls for c in cls_id])
        tr_f = np.nonzero(~is_test)[0]; te_f = np.nonzero(is_test)[0]
        te_f = rng.choice(te_f, size=min(a.test, len(te_f)), replace=False)
        info = {"test_classes": len(test_cls), "train_classes": ncls - len(test_cls)}
    else:
        te_f = rng.integers(0, 1 << (1 << k), size=a.test, dtype=np.uint64).tolist()
        te_inv = {invariant(int(t), k) for t in te_f}
        tr_f, rej = [], 0
        while len(tr_f) < a.train:
            t = int(rng.integers(0, 1 << (1 << k), dtype=np.uint64))
            if invariant(t, k) in te_inv:
                rej += 1
                continue
            tr_f.append(t)
        info = {"rejected_by_invariant": rej}
    for name, fs in (("train", tr_f), ("test", te_f)):
        X, Y, S, T, skipped = [], [], [], [], 0
        for t in fs:
            t = int(t)
            net = ls.synth(t, k)
            if len(net[0]) > G:
                skipped += 1
                continue
            x, y = encode(t, net, k, G)
            X.append(x); Y.append(y); S.append(len(net[0])); T.append(t)
        np.savez_compressed(os.path.join(a.out, f"{name}.npz"), x=np.array(X), y=np.array(Y), size=np.array(S),
                            tt=np.array(T, dtype=np.uint64), k=k, G=G)
        print(f"{name}: {len(X)} functions, {skipped} skipped (reference > {G} gates), mean ref size {np.mean(S):.2f}", info)


if __name__ == "__main__":
    main()
