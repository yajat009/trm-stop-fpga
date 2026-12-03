"""P1: certified racing over Sudoku symmetry copies (replays the GPU traces).

Claude, 2026-12-02. Reads results/novelty/traces_k16_seed{0,1,2}.npz
(run_traces.py) and compares, for k = 1, 2, 4, 8, 16 copies:

* Certified race: all k copies run in lockstep; stop all of them at the
  first round in which any copy's exact checker passes; output that copy's
  answer mapped back. With a give-up limit G, stop at round G if no copy
  has certified (then output a majority vote of the k answers, or report
  the puzzle as unsolved for the certified-only accuracy).
* Vote at 16 (TRM-style test-time augmentation): run all k copies for 16
  rounds and take the most common answer (ties: lowest copy index).
* Halting-head race (as in "Speed is Confidence"): stop at the first round
  in which any copy has q > threshold and output that copy's answer
  (highest q). The threshold is tuned on the 200 validation puzzles per k
  (best accuracy, then fewest rounds).
* Adaptive: run copy 0 alone; if it has not certified by round r, start
  the other k - 1 copies (from round 0) and race all of them.

Work is counted in copy-rounds (one copy running one round = 21 network
passes). Accuracy, rounds and work are reported on the 1,000 test puzzles.

    python analyze_racing.py --traces results/novelty --out results/novelty/p1_racing.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

KS = (1, 2, 4, 8, 16)
INF = 10**6


def load(path):
    d = np.load(path)
    t = {k: d[k] for k in d.files}
    t["n_val"] = int(d["n_val"])
    return t


def round_view(t):
    """Round-granularity arrays [N, K, R] (the value after the last y update of a round)."""
    return {k: t[k][:, :, 2::3] for k in ("correct", "chk", "q", "viol")}


def first_true(a, axis=-1):
    """1-based index of the first True along axis, INF if none."""
    any_ = a.any(axis=axis)
    idx = np.argmax(a, axis=axis) + 1
    return np.where(any_, idx, INF)


def vote(ans, k):
    """ans [N, K, 81] -> index of the copy whose answer is the most common among the first k."""
    N = ans.shape[0]
    pick = np.zeros(N, dtype=int)
    for i in range(N):
        a = ans[i, :k]
        keys = [x.tobytes() for x in a]
        cnt = {}
        for c, key in enumerate(keys):
            cnt.setdefault(key, [0, c])[0] += 1
        best = max(cnt.values(), key=lambda v: (v[0], -v[1]))
        pick[i] = best[1]
    return pick


def certified_race(rv, k, G):
    cert = first_true(rv["chk"][:, :k, :G])                # [N, k]
    R = cert.min(axis=1)                                   # first certificate
    ok = R <= G
    stop = np.where(ok, R, G)
    return ok, stop, k * stop


def halting_race(rv, k, G, th):
    fire = rv["q"][:, :k, :G] > th                          # [N, k, G]
    any_r = fire.any(axis=1)                                # [N, G]
    R = first_true(any_r)
    stop = np.minimum(R, G)
    N = len(R)
    acc = np.zeros(N, bool)
    wrong_accept = np.zeros(N, bool)
    for i in range(N):
        r = stop[i] - 1
        if R[i] <= G:
            qs = np.where(fire[i, :, r], rv["q"][i, :k, r], np.iinfo(np.int64).min)
            c = int(np.argmax(qs))
        else:                                               # never fired: copy with highest q at G
            c = int(np.argmax(rv["q"][i, :k, r]))
        acc[i] = rv["correct"][i, c, r]
        wrong_accept[i] = R[i] <= G and not acc[i]
    return acc, stop, k * stop, wrong_accept


def tune_halt(rv_val, k, G):
    qs = np.unique(rv_val["q"][:, :k, :G])
    cands = np.unique(np.quantile(qs, np.linspace(0, 1, 200)).astype(np.int64))
    best = None
    for th in cands:
        acc, stop, _, _ = halting_race(rv_val, k, G, th)
        key = (round(acc.mean(), 4), -stop.mean())
        if best is None or key > best[0]:
            best = (key, int(th))
    return best[1]


def adaptive(rv, k, r_spawn, G):
    """Copy 0 alone until round r_spawn; then copies 1..k-1 start from scratch."""
    c0 = first_true(rv["chk"][:, 0, :G])
    others = first_true(rv["chk"][:, 1:k, :G]) + r_spawn if k > 1 else np.full((len(c0), 1), INF)
    R = np.minimum(c0, others.min(axis=1) if k > 1 else INF)
    ok = R <= G
    T = np.where(ok, R, G)
    work = T + (k - 1) * np.maximum(0, T - r_spawn)
    return ok, T, work


def stats(ok, stop, work):
    return {"acc": float(ok.mean()), "rounds_mean": float(stop.mean()),
            "rounds_p50": float(np.percentile(stop, 50)), "rounds_p99": float(np.percentile(stop, 99)),
            "work_mean": float(work.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="results/novelty")
    ap.add_argument("--out", default="results/novelty/p1_racing.json")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.traces, "traces_k16_seed*.npz")))
    res = {"files": [os.path.basename(f) for f in files], "per_seed": {}}
    for f in files:
        t = load(f)
        seed = int(np.load(f)["seed"])
        nv = t["n_val"]
        rv_all = round_view(t)
        val = {k: v[:nv] for k, v in rv_all.items()}
        test = {k: v[nv:] for k, v in rv_all.items()}
        ans = t["ans"][nv:] if "ans" in t else None          # [N, K, R, 81]
        # Safety of the certificate: any passing checker on a wrong answer?
        wrong_acc = int((t["chk"] & ~t["correct"]).sum())
        out = {"wrong_certificates_all_updates": wrong_acc, "n_test": int(len(test["chk"])), "k": {}}
        for k in KS:
            row = {}
            for G in (16, 8, 4):
                ok, stop, work = certified_race(test, k, G)
                s = stats(ok, stop, work)
                if ans is not None:                          # vote fallback for uncertified puzzles
                    pick = vote(ans[:, :, G - 1], k)
                    vfb = test["correct"][np.arange(len(pick)), pick, G - 1]
                    s["acc_with_vote_fallback"] = float((ok | vfb).mean())
                row[f"race_G{G}"] = s
            if ans is not None:
                pick = vote(ans[:, :, 15], k)
                ok = test["correct"][np.arange(len(pick)), pick, 15]
                row["vote16"] = stats(ok, np.full(len(ok), 16), np.full(len(ok), 16 * k))
            th = tune_halt(val, k, 16)
            acc, stop, work, wa = halting_race(test, k, 16, th)
            row["halt_race"] = {**stats(acc, stop, work), "threshold": th, "wrong_accepts": int(wa.sum())}
            row["oracle_any_copy_any_round"] = float(test["correct"][:, :k].any(axis=(1, 2)).mean())
            out["k"][k] = row
        out["adaptive"] = {}
        for k in (4, 8, 16):
            for r in (1, 2, 3, 4, 6, 8):
                ok, T, work = adaptive(test, k, r, 16)
                out["adaptive"][f"k{k}_r{r}"] = stats(ok, T, work)
        res["per_seed"][seed] = out
    # Mean and spread over seeds
    seeds = list(res["per_seed"].values())
    summ = {}
    for k in KS:
        for pol in seeds[0]["k"][k]:
            if not isinstance(seeds[0]["k"][k][pol], dict):
                continue
            for m in seeds[0]["k"][k][pol]:
                vals = [s["k"][k][pol][m] for s in seeds]
                summ[f"k{k}.{pol}.{m}"] = [float(np.mean(vals)), float(np.std(vals))]
    for key in seeds[0]["adaptive"]:
        for m in seeds[0]["adaptive"][key]:
            vals = [s["adaptive"][key][m] for s in seeds]
            summ[f"adaptive.{key}.{m}"] = [float(np.mean(vals)), float(np.std(vals))]
    res["summary_mean_std"] = summ
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    # Print the main table
    print(f"seeds: {list(res['per_seed'])}; wrong certificates: "
          f"{[s['wrong_certificates_all_updates'] for s in seeds]}")
    print("| k | Race acc (G16) | +vote fallback | Rounds mean | p99 | Copy-rounds | Race acc G8 | G8 copy-rounds | "
          "Vote@16 acc | Vote copy-rounds | Halt-race acc | Halt wrong accepts | Halt rounds |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    g = lambda key: summ.get(key, [float("nan"), 0])  # noqa: E731
    for k in KS:
        print(f"| {k} | {g(f'k{k}.race_G16.acc')[0]:.1%} ± {g(f'k{k}.race_G16.acc')[1]:.1%} | "
              f"{g(f'k{k}.race_G16.acc_with_vote_fallback')[0]:.1%} | {g(f'k{k}.race_G16.rounds_mean')[0]:.2f} | "
              f"{g(f'k{k}.race_G16.rounds_p99')[0]:.1f} | {g(f'k{k}.race_G16.work_mean')[0]:.1f} | "
              f"{g(f'k{k}.race_G8.acc')[0]:.1%} | {g(f'k{k}.race_G8.work_mean')[0]:.1f} | "
              f"{g(f'k{k}.vote16.acc')[0]:.1%} | {16 * k} | {g(f'k{k}.halt_race.acc')[0]:.1%} | "
              f"{g(f'k{k}.halt_race.wrong_accepts')[0]:.1f} | {g(f'k{k}.halt_race.rounds_mean')[0]:.2f} |")
    print("\nAdaptive (copy 0 alone, spawn k-1 copies at round r if not certified):")
    for key in seeds[0]["adaptive"]:
        print(f"  {key}: acc {g(f'adaptive.{key}.acc')[0]:.1%}, rounds {g(f'adaptive.{key}.rounds_mean')[0]:.2f} "
              f"(p99 {g(f'adaptive.{key}.rounds_p99')[0]:.0f}), copy-rounds {g(f'adaptive.{key}.work_mean')[0]:.2f}")


if __name__ == "__main__":
    main()
