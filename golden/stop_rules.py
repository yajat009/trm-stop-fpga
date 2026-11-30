"""Stop-rule study (the proposal's main software result).

Runs the int8 golden model (bit-exact with the HLS design) and the float
model for all 16 rounds on every puzzle, records the per-round answer,
halting logit, answer-unchanged flag and checker flag, then replays each
stop rule on those traces. Inference is deterministic, so replaying a rule
on a full trace gives the same result as stopping early.

    python3 golden/stop_rules.py --weights build/proxy/weights.npz

Rules: full budget (16), fixed budget k in {2, 4, 8}, halting head (threshold
tuned on a separate validation set: fewest mean rounds with accuracy within
1 point of the full budget), answer stability (n = 1, 2 unchanged rounds),
exact Sudoku checker.

The latency column multiplies rounds by the synthesized speed of trm_top
(0.79 s per round at 200 MHz, MV_PE = 32). It is an estimate, not a board
measurement.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import trm_int as ti  # noqa: E402
import trm_model as tm  # noqa: E402
from gen_vectors import valid_grid  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEC_PER_ROUND = 0.79   # trm_top synthesis estimate, Vitis 2026.1, 200 MHz clock
N_SUP = 16


def count_solutions(grid, limit=2):
    """Backtracking count of Sudoku solutions, stopping at `limit`."""
    g = list(grid)
    rows = [set() for _ in range(9)]; cols = [set() for _ in range(9)]; boxes = [set() for _ in range(9)]
    for i, v in enumerate(g):
        if v:
            r, c = divmod(i, 9); rows[r].add(v); cols[c].add(v); boxes[(r // 3) * 3 + c // 3].add(v)
    empty = [i for i, v in enumerate(g) if v == 0]

    def rec(k):
        if k == len(empty):
            return 1
        # pick the empty cell with the fewest candidates
        best, cand = None, None
        for j in range(k, len(empty)):
            i = empty[j]; r, c = divmod(i, 9)
            cs = {1, 2, 3, 4, 5, 6, 7, 8, 9} - rows[r] - cols[c] - boxes[(r // 3) * 3 + c // 3]
            if cand is None or len(cs) < len(cand):
                best, cand = j, cs
                if len(cs) <= 1:
                    break
        empty[k], empty[best] = empty[best], empty[k]
        i = empty[k]; r, c = divmod(i, 9); b = (r // 3) * 3 + c // 3
        total = 0
        for v in cand:
            rows[r].add(v); cols[c].add(v); boxes[b].add(v)
            total += rec(k + 1)
            rows[r].discard(v); cols[c].discard(v); boxes[b].discard(v)
            if total >= limit:
                break
        empty[k], empty[best] = empty[best], empty[k]
        return total

    return rec(0)


def puzzles(n, seed, keep=(0.45, 0.55)):
    """Easy puzzles with exactly one solution (the proposal's week-1 filter)."""
    r = random.Random(seed)
    out = []
    while len(out) < n:
        sol = valid_grid(r)
        k = r.uniform(*keep)
        pz = [v if r.random() < k else 0 for v in sol]
        if count_solutions(pz) == 1:
            out.append((np.array(pz), np.array(sol)))
    return out


def extreme_puzzles(csv_path, n, seed):
    """n puzzles from a Sudoku-Extreme CSV (source,question,answer,rating). The
    data set has one solution per puzzle by construction."""
    with open(csv_path) as f:
        lines = f.read().splitlines()[1:]
    idx = np.random.default_rng(seed).choice(len(lines), n, replace=False)
    out = []
    for i in idx:
        _, q, ans, _ = lines[i].split(",")
        out.append((np.array([0 if c == "." else int(c) for c in q]), np.array([int(c) for c in ans])))
    return out


def load_float(path):
    w = np.load(path)
    p = {k: w[k] for k in ("embed", "puz", "y_init", "z_init", "lm", "q_w")}
    p["q_b"] = np.float32(w["q_b"])
    p["layers"] = [{k: w[f"l{i}.{k}"] for k in ("tok_g", "tok_u", "tok_d", "ch_g", "ch_u", "ch_d")}
                   for i in range(tm.N_LAYERS)]
    return p


def _trace(job):
    q, fp, pz, sol = job
    cfg = tm.LoopCfg(N_SUP, 3, 6)
    it = tm.IntTRM(q).solve(pz, cfg)              # (r, ans, q, same, chk, stop)
    ft = tm.FloatTRM(fp).solve(tm.digits_to_tokens(pz), cfg)
    return {
        "correct": np.array([np.array_equal(t[1], sol) for t in it]),
        "q": np.array([t[2] for t in it], dtype=np.int64),
        "same": np.array([t[3] for t in it]),
        "chk": np.array([t[4] for t in it]),
        "f_correct": np.array([np.array_equal(t[0], sol) for t in ft]),
        "f_q": np.array([t[1] for t in ft]),
    }


def stop_round(tr, rule, arg=None, prefix=""):
    """1-based round where the rule stops (always <= 16)."""
    q, same, chk = tr[prefix + "q"], tr["same"], tr["chk"]
    for r in range(1, N_SUP + 1):
        i = r - 1
        if rule == "full":
            hit = False
        elif rule == "fixed":
            hit = r >= arg
        elif rule == "halt":
            hit = q[i] > arg
        elif rule == "stable":
            hit = i >= arg and all(same[i - j] for j in range(arg))
        elif rule == "check":
            hit = bool(chk[i])
        elif rule == "check_or_stable":     # hybrid: checker, or arg unchanged rounds
            hit = bool(chk[i]) or (i >= arg and all(same[i - j] for j in range(arg)))
        elif rule == "check_cap":           # hybrid: checker, give up after arg rounds
            hit = bool(chk[i]) or r >= arg
        if hit:
            return r
    return N_SUP


def evaluate(traces, rule, arg=None, prefix=""):
    rs = np.array([stop_round(t, rule, arg, prefix) for t in traces])
    ok = np.array([t[prefix + "correct"][r - 1] for t, r in zip(traces, rs)])
    # lost opportunity: stopped wrong although some later round was correct
    lost = np.sum([(not t[prefix + "correct"][r - 1]) and t[prefix + "correct"][r:].any()
                   for t, r in zip(traces, rs)])
    return {"acc": ok.mean(), "mean": rs.mean(), "p99": np.percentile(rs, 99),
            "wrong_stops": int(np.sum(~ok)), "lost": int(lost)}


def tune_halt(traces, full_acc, prefix=""):
    cands = np.unique(np.concatenate([t[prefix + "q"] for t in traces]))
    best = None
    for th in np.concatenate([[cands.min() - 1], cands]):
        e = evaluate(traces, "halt", th, prefix)
        key = (e["acc"] >= full_acc - 0.01, -e["mean"] if e["acc"] >= full_acc - 0.01 else e["acc"])
        if best is None or key > best[0]:
            best = (key, th)
    return best[1]


def auc(scores, labels):
    """Probability that a correct round scores above an incorrect one."""
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(ROOT, "build", "proxy", "weights.npz"))
    ap.add_argument("--val", type=int, default=40)
    ap.add_argument("--test", type=int, default=100)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--data", default=None,
                    help="Sudoku-Extreme test.csv; default: easy generated puzzles")
    ap.add_argument("--tag", default="", help="suffix for the trace files in build/")
    ap.add_argument("--sec_per_round", type=float, default=SEC_PER_ROUND)
    ap.add_argument("--replay", action="store_true",
                    help="reuse build/stop_rule_traces*.npz instead of running the models")
    a = ap.parse_args()
    fp = load_float(a.weights)
    if a.data:   # disjoint seeds; calibration, validation and test sets do not overlap in practice
        cal = extreme_puzzles(a.data, 8, 777)
        allp = extreme_puzzles(a.data, a.val + a.test, 31337)
        val, test = allp[:a.val], allp[a.val:]
    else:
        cal, val, test = puzzles(8, 777), puzzles(a.val, 99), puzzles(a.test, 31337)
    q = tm.quantize(fp, tm.calibrate(fp, [p for p, _ in cal], tm.LoopCfg(4, 3, 6)))
    tpath = os.path.join(ROOT, "build", f"stop_rule_traces{a.tag}.npz")
    vpath = os.path.join(ROOT, "build", f"stop_rule_traces_val{a.tag}.npz")
    keys = ("correct", "q", "same", "chk", "f_correct", "f_q")
    if a.replay:
        load = lambda path, n: [{k: np.load(path)[f"t{i}_{k}"] for k in keys} for i in range(n)]  # noqa: E731
        tv, tt = load(vpath, a.val), load(tpath, a.test)
    else:
        with mp.Pool(a.workers) as pool:
            tv = pool.map(_trace, [(q, fp, p, s) for p, s in val])
            tt = pool.map(_trace, [(q, fp, p, s) for p, s in test])
        np.savez(vpath, **{f"t{i}_{k}": v for i, t in enumerate(tv) for k, v in t.items()})

    full_v = evaluate(tv, "full")["acc"]
    th = tune_halt(tv, full_v)
    rows = [("Full budget (16 rounds)", "full", None), ("Fixed budget k = 2", "fixed", 2),
            ("Fixed budget k = 4", "fixed", 4), ("Fixed budget k = 8", "fixed", 8),
            (f"Halting head (q > {th}, tuned on validation)", "halt", th),
            ("Answer stability (1 unchanged round)", "stable", 1),
            ("Answer stability (2 unchanged rounds)", "stable", 2),
            ("Exact Sudoku checker", "check", None),
            ("Hybrid: checker or 1 unchanged round", "check_or_stable", 1),
            ("Hybrid: checker or 2 unchanged rounds", "check_or_stable", 2),
            ("Hybrid: checker, give up after 4 rounds", "check_cap", 4),
            ("Hybrid: checker, give up after 8 rounds", "check_cap", 8)]
    SPR = a.sec_per_round
    print(f"Data: {'Sudoku-Extreme ' + a.data if a.data else 'easy generated Sudoku'}; int8 golden model "
          f"= HLS design. Test: {a.test} puzzles; validation: {a.val} puzzles.")
    print(f"Latency = rounds x {SPR} s per round (synthesis estimate, not measured).\n")
    print("| Stop rule | Accuracy | Mean rounds | P99 rounds | Est. mean latency | Wrong stops | Lost opportunities |")
    print("|---|---|---|---|---|---|---|")
    for name, rule, arg in rows:
        e = evaluate(tt, rule, arg)
        print(f"| {name} | {e['acc']:.1%} | {e['mean']:.2f} | {e['p99']:.0f} | "
              f"{e['mean'] * SPR:.2f} s | {e['wrong_stops']} | {e['lost']} |")
    ever = np.mean([t["correct"].any() for t in tt])
    print(f"\nCorrect at some round (upper limit for any rule): {ever:.1%}")
    # H1: float vs int8 halting head quality
    qi = np.concatenate([t["q"] for t in tt]); yi = np.concatenate([t["correct"] for t in tt])
    qf = np.concatenate([t["f_q"] for t in tt]); yf = np.concatenate([t["f_correct"] for t in tt])
    print(f"Float model accuracy after 16 rounds: {np.mean([t['f_correct'][-1] for t in tt]):.1%}; "
          f"int8: {np.mean([t['correct'][-1] for t in tt]):.1%}")
    print(f"Halting head AUC (does q rank correct rounds above wrong ones): float {auc(qf, yf):.3f}, "
          f"int8 {auc(qi, yi):.3f}")
    th_f = tune_halt(tv, evaluate(tv, "full", prefix="f_")["acc"], prefix="f_")
    print(f"Tuned halting thresholds: int8 q > {th} (real {th * q['q_scale']:.2f}), "
          f"float q > {th_f:.2f}")
    if not a.replay:
        np.savez(tpath, **{f"t{i}_{k}": v for i, t in enumerate(tt) for k, v in t.items()})
    solved = [int(np.argmax(t["chk"])) + 1 for t in tt if t["chk"].any()]
    print(f"Checker fires on {len(solved)} of {len(tt)} puzzles, at round {np.mean(solved):.2f} on average")


if __name__ == "__main__":
    main()
