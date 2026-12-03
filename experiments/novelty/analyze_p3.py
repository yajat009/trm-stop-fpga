"""P3: stop granularity, violation-based give-up and certified restarts.

Claude, 2026-12-02. Replays results/novelty/traces_k16_seed*.npz.

(a) Granularity. y changes 3 times per round. Checking after every y update
    instead of once per round stops earlier. Work is counted in network
    passes: one y update costs 7 passes (6 z updates + 1 y update).
(b) Give-up. A fixed limit G stops a copy after G rounds. The violation
    rule watches v(r), the number of violated row/column/box constraints
    (0..27) after round r, and gives up when v has not reached a new minimum
    for m rounds (after a minimum of r0 rounds). Parameters are tuned on the
    200 validation puzzles and reported on the 1,000 test puzzles.
(c) Certified restarts (one slot). With the checker, the solver is a Las
    Vegas algorithm: every accepted answer is correct. A stuck copy can be
    abandoned and a new symmetry copy started from scratch. Policies: fixed
    cutoff c (restart every c rounds) and violation-triggered restarts.
    Total budget B rounds per puzzle (16 and 32).

    python analyze_p3.py --traces results/novelty --out results/novelty/p3.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

INF = 10**6
PASSES_PER_UPDATE = 7


def first_true(a, axis=-1):
    return np.where(a.any(axis=axis), np.argmax(a, axis=axis) + 1, INF)


# ---------------------------------------------------------------- (a)
def granularity(chk, k, U):
    """chk [N, K, U] per y update. Returns mean passes (update-level and
    round-level checking) for a race of k copies (k passes per step)."""
    cu = first_true(chk[:, :k, :U]).min(axis=1)                       # first certified update
    ok = cu <= U
    upd = np.where(ok, cu, U)
    rnd = np.where(ok, ((cu + 2) // 3) * 3, U)                        # round-level: next round end
    # Round-level checking only sees the check at round ends (u = 3r).
    cr = first_true(chk[:, :k, 2:U:3]).min(axis=1)
    okr = cr <= U // 3
    rnd_true = np.where(okr, cr * 3, U)
    return {"acc_update_level": float(ok.mean()), "acc_round_level": float(okr.mean()),
            "passes_update_level": float(k * PASSES_PER_UPDATE * upd.mean()),
            "passes_round_level": float(k * PASSES_PER_UPDATE * rnd_true.mean()),
            "passes_round_level_if_cert_kept": float(k * PASSES_PER_UPDATE * rnd.mean()),
            "saving": float(1 - upd.mean() / rnd_true.mean()),
            "puzzles_certified_mid_round_only": int((ok & ~okr).sum())}


# ---------------------------------------------------------------- (b)
def stop_violation(v, chk, m, r0, G=16):
    """Per copy: round where the copy stops (certified, gave up, or G) and
    whether it certified. v, chk: [N, R] at round granularity."""
    N, R = v.shape
    stop = np.full(N, G); cert = np.zeros(N, bool)
    for i in range(N):
        best, since = 99, 0
        for r in range(min(R, G)):
            if chk[i, r]:
                stop[i], cert[i] = r + 1, True
                break
            if v[i, r] < best:
                best, since = v[i, r], 0
            else:
                since += 1
            if r + 1 >= r0 and since >= m:
                stop[i] = r + 1
                break
    return stop, cert


def stop_fixed(chk, G):
    c = first_true(chk[:, :G])
    return np.where(c <= G, c, G), c <= G


# ---------------------------------------------------------------- (c)
def restarts(v, chk, budget, cutoff=None, m=None, r0=1):
    """One slot. Copies 0, 1, 2, ... in order; each runs until it certifies,
    hits the cutoff (fixed) or the violation rule, or the budget runs out.
    v, chk: [N, K, R]. Returns (certified, rounds used)."""
    N, K, R = chk.shape
    ok = np.zeros(N, bool); used = np.zeros(N, int)
    for i in range(N):
        t = 0
        for c in range(K):
            best, since = 99, 0
            for r in range(R):
                if t >= budget:
                    break
                t += 1
                if chk[i, c, r]:
                    ok[i] = True
                    break
                if m is not None:
                    if v[i, c, r] < best:
                        best, since = v[i, c, r], 0
                    else:
                        since += 1
                    if r + 1 >= r0 and since >= m:
                        break
                if cutoff is not None and r + 1 >= cutoff:
                    break
            if ok[i] or t >= budget:
                break
        used[i] = t
    return ok, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="results/novelty")
    ap.add_argument("--out", default="results/novelty/p3.json")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.traces, "traces_k16_seed*.npz")))
    res = {"files": [os.path.basename(f) for f in files], "per_seed": {}}
    for f in files:
        d = np.load(f)
        nv, seed = int(d["n_val"]), int(d["seed"])
        chk_u, v_u = d["chk"], d["viol"].astype(int)
        U = chk_u.shape[2]
        chk_r, v_r = chk_u[:, :, 2::3], v_u[:, :, 2::3]
        out = {}
        # (a)
        out["granularity"] = {f"k{k}": granularity(chk_u[nv:], k, U) for k in (1, 4, 16)}
        # (b) single copy (identity), tuned on validation
        vv, cv = v_r[:nv, 0], chk_r[:nv, 0]
        vt, ct = v_r[nv:, 0], chk_r[nv:, 0]
        fixed = {G: stop_fixed(ct, G) for G in range(1, 17)}
        out["giveup_fixed"] = {G: {"acc": float(c.mean()), "rounds": float(s.mean())} for G, (s, c) in fixed.items()}
        grid = [(m, r0) for m in (1, 2, 3, 4, 5, 6, 8) for r0 in (1, 2, 4, 6, 8)]
        vio_val = {g: stop_violation(vv, cv, *g) for g in grid}
        vio_test = {g: stop_violation(vt, ct, *g) for g in grid}
        out["giveup_violation_test"] = {f"m{m}_r{r0}": {"acc": float(c.mean()), "rounds": float(s.mean())}
                                        for (m, r0), (s, c) in vio_test.items()}
        # Tuning: for each tolerance, the rule with the fewest validation rounds whose
        # validation accuracy is within tol of no give-up; same for the fixed limit.
        full_val = float(stop_fixed(cv, 16)[1].mean())
        never = ~ct.any(axis=1)
        tuned = {"no_giveup": {"acc": float(fixed[16][1].mean()), "rounds": float(fixed[16][0].mean()),
                               "rounds_on_unsolved": float(fixed[16][0][never].mean()) if never.any() else None},
                 "unsolved_test_puzzles": int(never.sum())}
        for tol in (0.005, 0.01, 0.02, 0.05):
            okg = [g for g in grid if vio_val[g][1].mean() >= full_val - tol]
            okG = [G for G in range(1, 17) if stop_fixed(cv, G)[1].mean() >= full_val - tol]
            row = {}
            if okg:
                g_best = min(okg, key=lambda g: vio_val[g][0].mean())
                s_, c_ = vio_test[g_best]
                row["violation_rule"] = {"m": g_best[0], "r0": g_best[1], "acc": float(c_.mean()),
                                         "rounds": float(s_.mean()),
                                         "rounds_on_unsolved": float(s_[never].mean()) if never.any() else None}
            G_best = min(okG)
            sG, cG = fixed[G_best]
            row["fixed_limit"] = {"G": G_best, "acc": float(cG.mean()), "rounds": float(sG.mean()),
                                  "rounds_on_unsolved": float(sG[never].mean()) if never.any() else None}
            tuned[f"tol{tol}"] = row
        out["giveup_tuned"] = tuned
        # (c) restarts on one slot
        rs = {}
        for B in (16, 32):
            for cut in (2, 3, 4, 6, 8, 16):
                ok, used = restarts(v_r[nv:], chk_r[nv:], B, cutoff=cut)
                rs[f"B{B}_cut{cut}"] = {"acc": float(ok.mean()), "rounds": float(used.mean()),
                                        "p99": float(np.percentile(used, 99))}
            for m in (1, 2, 3, 4):
                ok, used = restarts(v_r[nv:], chk_r[nv:], B, m=m, r0=2)
                rs[f"B{B}_viol_m{m}"] = {"acc": float(ok.mean()), "rounds": float(used.mean()),
                                         "p99": float(np.percentile(used, 99))}
        out["restarts"] = rs
        res["per_seed"][seed] = out
        print(f"seed {seed}:")
        for k, g in out["granularity"].items():
            print(f"  granularity {k}: passes {g['passes_round_level']:.1f} (round) -> "
                  f"{g['passes_update_level']:.1f} (y update), saving {g['saving']:.1%}, "
                  f"acc {g['acc_round_level']:.1%} -> {g['acc_update_level']:.1%}")
        print("  give-up:", json.dumps(out["giveup_tuned"]))
        for key, r in rs.items():
            print(f"  restarts {key}: acc {r['acc']:.1%}, rounds {r['rounds']:.2f}, p99 {r['p99']:.0f}")
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
