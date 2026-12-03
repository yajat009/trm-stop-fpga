"""Compare GAR (Gated Answer Resampling, Illouz, arXiv 2610.16427) with
certified symmetry restarts and races, at matched work (Claude, 2026-12-02).

Inputs: results/novelty/traces_{y,sym,sympy}_k17_seed{0,1,2}.npz from
run_traces.py --copies 17 --source {y,sym,sym+y}. Copy 0 is the standard pass
(plain puzzle, standard y_init) in every file; copies 1..16 are restart draws:
  y     the plain puzzle, blank cells of y resampled (GAR, Alg. 1 line 6)
  sym   a random Sudoku symmetry of the puzzle, standard y_init
  sympy a symmetry copy and a resampled y
A restart is an independent draw from the initial state, so the first d
rounds of copy c are exactly a retry of depth d (no state crosses blocks).
All numbers are on the 1,000 test puzzles; work is in copy-rounds (one copy,
one round = 21 network passes), mean per puzzle.

Methods (one slot, blocks run one after another):
  halt gate  (GAR as published): the block runs d rounds; its grid is
             committed if the halting logit q >= 0 at the end of the block;
             else the next block runs, at most R retries. If no block is
             accepted, the grid with the highest q is returned (fallback).
  haltearly  the halting head checked after every round (ACT-style early
             stop) with the same restarts; q >= 0 commits at once.
  check gate (ours): the exact checker runs after every round; the first
             certified grid is returned at once (also inside a block). If no
             block certifies, "no answer" (certified accuracy), or the
             highest-q grid (accuracy with fallback).
Parallel race: k copies run together and stop at the first certificate
(budget 16 rounds), as in P1.

    python analyze_gar.py --out results/novelty/gar.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

SOURCES = ("y", "sym", "sympy")
DEPTHS = (2, 3, 4, 6, 8, 16)
RS = (0, 1, 2, 4, 8, 16)


def load(path):
    d = np.load(path)
    nv = int(d["n_val"])
    sl = slice(nv, None)
    st = int(d["stride"]) if "stride" in d else 3  # run_traces.py: 3 entries per round; gar_ckpt_eval.py: 1
    return {"chk": d["chk"][sl, :, st - 1::st], "cor": d["correct"][sl, :, st - 1::st], "q": d["q"][sl, :, st - 1::st],
            "seed": int(d["seed"])}


def seq_restarts(t, d, R, gate):
    """Blocks 0..R (copy b, rounds 1..d). Returns per-puzzle work, committed
    correct, committed-by-gate flag, wrong accept flag, fallback-correct."""
    chk, cor, q = t["chk"], t["cor"], t["q"]
    N = chk.shape[0]
    work = np.zeros(N); acc = np.zeros(N, bool); gated = np.zeros(N, bool); wrong = np.zeros(N, bool)
    fb_q = np.full(N, -np.inf); fb_ok = np.zeros(N, bool)
    done = np.zeros(N, bool)
    for b in range(R + 1):
        act = ~done
        if gate in ("check", "haltearly"):
            c = chk[:, b, :d] if gate == "check" else (q[:, b, :d] >= 0)
            hit = c.any(-1)
            r = np.where(hit, c.argmax(-1) + 1, d)
            ok_now = act & hit
            work[act] += r[act]
            acc[ok_now] = cor[ok_now, b, r[ok_now] - 1]
        else:  # halt gate: q at the end of the block
            hit = q[:, b, d - 1] >= 0
            ok_now = act & hit
            work[act] += d
            acc[ok_now] = cor[ok_now, b, d - 1]
        wrong[ok_now] = ~acc[ok_now]
        gated |= ok_now
        # fallback candidate: end-of-block grid with the highest q
        qe = q[:, b, d - 1].astype(float)
        better = act & ~ok_now & (qe > fb_q)
        fb_q[better] = qe[better]; fb_ok[better] = cor[better, b, d - 1]
        done |= ok_now
    with_fb = np.where(gated, acc, fb_ok)
    return {"work": work, "gated_correct": acc & gated, "wrong_accept": wrong, "with_fallback": with_fb}


def race(t, k, budget=16):
    c = t["chk"][:, :k, :budget].any(1)
    hit = c.any(-1)
    r = np.where(hit, c.argmax(-1) + 1, budget)
    return {"work": r * k, "gated_correct": hit, "wrong_accept": np.zeros(len(r), bool),
            "with_fallback": hit | t["cor"][:, 0, budget - 1]}


def summ(o):
    return {"acc_gated": float(o["gated_correct"].mean()), "acc_with_fallback": float(o["with_fallback"].mean()),
            "wrong_accepts": int(o["wrong_accept"].sum()), "work_mean": float(o["work"].mean()),
            "work_p99": float(np.percentile(o["work"], 99))}


def paired(a, b, rng, B=10000):
    """Mean of a - b (per-puzzle 0/1) with a 95% bootstrap interval over puzzles."""
    d = a.astype(float) - b.astype(float)
    idx = rng.integers(0, len(d), (B, len(d)))
    bs = d[idx].mean(1)
    return [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="results/novelty")
    ap.add_argument("--out", default="results/novelty/gar.json")
    ap.add_argument("--k", type=int, default=17, help="draws per file (file tag k<K>); retries up to K - 1")
    a = ap.parse_args()
    global RS
    RS = tuple(r for r in (0, 1, 2, 4, 8, 16, 32, 64) if r < a.k)
    RMAX = RS[-1]
    KS = tuple(k for k in (1, 2, 4, 8, 16, 32, 64) if k <= a.k)
    res = {"per_seed": {}, "paired": {}}
    rng = np.random.default_rng(0)
    seeds = sorted({int(f.split("seed")[-1].split(".")[0])
                    for f in glob.glob(os.path.join(a.traces, f"traces_y_k{a.k}_seed*.npz"))})
    raw = {}
    for s in seeds:
        T = {src: load(os.path.join(a.traces, f"traces_{src}_k{a.k}_seed{s}.npz")) for src in SOURCES
             if os.path.exists(os.path.join(a.traces, f"traces_{src}_k{a.k}_seed{s}.npz"))}
        # copy 0 is the same standard pass in every file
        base = next(iter(T.values()))
        for t in T.values():
            assert np.array_equal(t["cor"][:, 0], base["cor"][:, 0])
        out = {}
        for src, t in T.items():
            assert not (t["chk"] & ~t["cor"]).any(), "checker accepted a wrong grid"
            for gate in ("halt", "haltearly", "check"):
                for d in DEPTHS:
                    for R in RS:
                        o = seq_restarts(t, d, R, gate)
                        out[f"{src}|{gate}|d{d}|R{R}"] = summ(o)
                        raw[(s, src, gate, d, R)] = o
            for k in KS:
                o = race(t, k)
                out[f"{src}|race|k{k}"] = summ(o)
                raw[(s, src, "race", k)] = o
        res["per_seed"][s] = out
    # mean and std over seeds
    keys = res["per_seed"][seeds[0]].keys()
    res["summary"] = {k: {m: [float(np.mean([res["per_seed"][s][k][m] for s in seeds])),
                              float(np.std([res["per_seed"][s][k][m] for s in seeds]))]
                          for m in res["per_seed"][seeds[0]][k]} for k in keys}
    # paired differences, pooled over seeds (puzzle x seed)
    def pool(key, field="gated_correct"):
        return np.concatenate([raw[(s,) + key][field] for s in seeds])
    comps = {
        "check d16 R16: sym - y": (("sym", "check", 16, 16), ("y", "check", 16, 16)),
        "check d4 R16: sym - y": (("sym", "check", 4, 16), ("y", "check", 4, 16)),
        "check d4 R16: sympy - y": (("sympy", "check", 4, 16), ("y", "check", 4, 16)),
        "check d4 R16: sympy - sym": (("sympy", "check", 4, 16), ("sym", "check", 4, 16)),
        "halt d16 R16: sym - y (with fallback)": (("sym", "halt", 16, 16), ("y", "halt", 16, 16)),
        "check d16 R16 (ours) - halt d16 R16 (GAR), y source, with fallback":
            (("y", "check", 16, 16), ("y", "halt", 16, 16)),
        "race k16: sym - y": (("sym", "race", 16), ("y", "race", 16)),
        "race k4: sym - y": (("sym", "race", 4), ("y", "race", 4)),
    }
    if RMAX > 16:
        comps.update({
            f"check d16 R{RMAX}: sym - y": (("sym", "check", 16, RMAX), ("y", "check", 16, RMAX)),
            f"check d4 R{RMAX}: sym - y": (("sym", "check", 4, RMAX), ("y", "check", 4, RMAX)),
            f"check d16 R{RMAX} (ours) - halt d16 R{RMAX} (GAR), y source, with fallback":
                (("y", "check", 16, RMAX), ("y", "halt", 16, RMAX)),
            f"halt d16 R{RMAX}: sym - y (with fallback)": (("sym", "halt", 16, RMAX), ("y", "halt", 16, RMAX)),
        })
    comps = {n: v for n, v in comps.items() if all(x[0] in {k[1] for k in raw} for x in v)}
    for name, (ka, kb) in comps.items():
        field = "with_fallback" if "fallback" in name else "gated_correct"
        res["paired"][name] = {"diff_ci95": paired(pool(ka, field), pool(kb, field), rng),
                               "work_a": float(pool(ka, "work").mean()), "work_b": float(pool(kb, "work").mean())}
    res["seeds"] = seeds
    json.dump(res, open(a.out, "w"), indent=1)
    S = res["summary"]
    print(f"seeds {seeds}; test puzzles 1,000")
    print("| Source | Gate | Depth | Retries R | Accuracy (gated) | With fallback | Wrong accepts | Work (copy-rounds) |")
    print("|---|---|---|---|---|---|---|---|")
    for src in SOURCES:
        for gate in ("halt", "haltearly", "check"):
            for d in (4, 16):
                for R in RS:
                    k = f"{src}|{gate}|d{d}|R{R}"
                    if k not in S:
                        continue
                    v = S[k]
                    print(f"| {src} | {gate} | {d} | {R} | {v['acc_gated'][0]:.1%} | {v['acc_with_fallback'][0]:.1%} | "
                          f"{v['wrong_accepts'][0]:.1f} | {v['work_mean'][0]:.2f} |")
    for src in SOURCES:
        for k in KS:
            v = S.get(f"{src}|race|k{k}")
            if v:
                print(f"| {src} | race k={k} | 16 | - | {v['acc_gated'][0]:.1%} | {v['acc_with_fallback'][0]:.1%} | 0 | "
                      f"{v['work_mean'][0]:.2f} |")
    print("\nPaired differences in accuracy (mean, 95% bootstrap CI over puzzle x seed):")
    for n, v in res["paired"].items():
        dd = v["diff_ci95"]
        print(f"  {n}: {dd[0]:+.2%} [{dd[1]:+.2%}, {dd[2]:+.2%}]  work {v['work_a']:.2f} vs {v['work_b']:.2f}")


if __name__ == "__main__":
    main()
