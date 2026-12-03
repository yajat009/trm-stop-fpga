"""P2: cycle-level scheduler simulator driven by the per-round traces.

Claude, 2026-12-02. The slot controller is ref_controller.reference_controller,
the same function that hls/src/trm_multi.cpp is tested against, so the
simulated schedule is the hardware schedule. Inputs:

* results/novelty/traces_k16_seed*.npz: for every test puzzle and symmetry
  copy, the round in which the exact checker first passes (int8 model).
  results/novelty/traces_int4_k16_seed*.npz: the same for the int4 model;
  used for the engines built with int4 weights.
* results/novelty/p2_hw.json: per (MV_PE, NS) configuration, cycles per
  lockstep round, cycles to load a job, clock after place and route, and the
  vectorless power estimate (scripts/collect_multi.py writes it).
* results/bench_hpc3.jsonl: measured A100 time and energy per puzzle-round
  at batch 1 to 2048 (bf16).

Workload: the 1,000 test puzzles, all queued at time 0 (closed system).
Policies:
  static   S slots take S puzzles and run until every one has certified or
           reached the budget (the slowest decides); then the next batch.
  refill   per-slot stop unit; a slot that certifies or reaches the budget is
           refilled with the next puzzle at the next round boundary.
  race-k   each puzzle is k symmetry copies (copy 0 = identity) in the queue;
           refill controller in race mode (first certificate stops the group).
A puzzle is correct iff it certified (the checker never accepts a wrong
answer; uncertified answers are counted as wrong).
Outputs throughput (correct puzzles/s), service latency (slot entry to exit
of the puzzle) p50/p99, and energy per correct puzzle. FPGA time and energy
are estimates from synthesis and vectorless power, not measurements.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402,F401  (sets the golden path)
import ref_controller as rc  # noqa: E402
import trm_int as ti  # noqa: E402

BUDGET = 16


def cert_rounds(path):
    d = np.load(path)
    nv = int(d["n_val"])
    chk = d["chk"][nv:, :, 2::3]                                   # [N, K, R]
    c = np.where(chk.any(-1), chk.argmax(-1) + 1, 10**6)
    return c, int(d["seed"])


def simulate(cert, ns, policy, k=1, budget=BUDGET):
    """Returns per-step occupancy and per-puzzle (start step, end step, certified)."""
    N = cert.shape[0]
    if policy == "static":
        steps, recs = 0, []
        for b in range(0, N, ns):
            grp = cert[b:b + ns, 0]
            r = np.minimum(grp, budget)
            T = int(r.max())
            for i, ci in enumerate(grp):
                recs.append((steps, steps + T, ci <= budget))
            steps += T
        return steps, recs, int(np.minimum(cert[:, 0], budget).sum())
    jobs = []
    for i in range(N):
        for c in range(k if policy == "race" else 1):
            jobs.append({"group": i, "perm": np.arange(10), "src": np.arange(81), "copy": c})
    zero = np.zeros(81, dtype=np.int64)
    start = {}
    step_now = [0]

    def round_fn(j, r):
        if r == 1:
            start.setdefault(jobs[j]["group"], step_now[0])
        g, c = jobs[j]["group"], jobs[j]["copy"]
        return zero, 0, bool(cert[g, c] <= r)

    stop_cfg = {"rule": ti.RULE_CHECK, "k": budget, "thresh": 0, "stable_n": 1}
    recs, steps, slot_rounds = _ref_steps(round_fn, jobs, ns, budget, stop_cfg, policy == "race", step_now)
    # Per puzzle: end = step of its first certificate, else the last exit of its copies.
    cert_end, any_end = {}, {}
    for (j, reason, _, _, _), end in recs:
        g = jobs[j]["group"]
        any_end[g] = max(any_end.get(g, 0), end)
        if reason == rc.R_CERT and g not in cert_end:
            cert_end[g] = end
    out = [(start[g], cert_end.get(g, any_end[g]), g in cert_end) for g in range(N)]
    return steps, out, slot_rounds


def _ref_steps(round_fn, jobs, ns, n_sup, stop_cfg, race, step_now):
    """Copy of ref_controller.reference_controller that also returns the end step
    of each record (kept separate so the HLS contract file stays minimal)."""
    from collections import deque
    active = [False] * ns
    job = [0] * ns; rnd = [0] * ns; cnt = [0] * ns
    done = deque(maxlen=ns)
    nxt = 0
    recs, steps, slot_rounds = [], 0, 0

    def load(s):
        nonlocal nxt
        job[s], rnd[s], cnt[s], active[s] = nxt, 0, 0, True
        nxt += 1

    for s in range(ns):
        if nxt < len(jobs):
            load(s)
    while any(active):
        step_now[0] = steps
        steps += 1
        reason = [0] * ns
        for s in range(ns):
            if not active[s]:
                continue
            slot_rounds += 1
            rnd[s] += 1
            _, q, chk = round_fn(job[s], rnd[s])
            stop, cnt[s] = ti.stop_decide(stop_cfg, rnd[s], q, False, chk, cnt[s], n_sup=n_sup)
            reason[s] = rc.R_CERT if chk else (rc.R_STOP if stop else 0)
        if race:
            for s in range(ns):
                if reason[s] != rc.R_CERT:
                    continue
                for t in range(ns):
                    if t != s and active[t] and reason[t] == 0 and jobs[job[t]]["group"] == jobs[job[s]]["group"]:
                        reason[t] = rc.R_KILLED
                done.append(jobs[job[s]]["group"])
        for s in range(ns):
            if reason[s]:
                recs.append(((job[s], reason[s], rnd[s], 0, None), steps))
                active[s] = False
        for s in range(ns):
            if active[s]:
                continue
            while race and nxt < len(jobs) and jobs[nxt]["group"] in done:
                nxt += 1
            if nxt < len(jobs):
                load(s)
    return recs, steps, slot_rounds


def gpu_curve(path):
    rows = [json.loads(x) for x in open(path)]
    g = sorted((r["batch"], r["j_per_puzzle_round"], r["ms_per_round"]) for r in rows
               if r["device"] == "cuda" and r["dtype"] == "bfloat16")
    b = np.array([x[0] for x in g], float)
    j = np.array([x[1] for x in g]); ms = np.array([x[2] for x in g])

    def at(n):
        n = max(1, n)
        lj = np.interp(np.log(n), np.log(b), np.log(j))
        lm = np.interp(np.log(n), np.log(b), np.log(ms))
        return float(np.exp(lj)), float(np.exp(lm))     # J per puzzle-round, ms per round
    return at, g


def gpu_sim(cert, B, policy, at, budget=BUDGET):
    """A100 bf16: static batches without compaction (every slot runs every
    round until the slowest finishes), static with compaction (finished puzzles
    leave, the batch shrinks), or refill (continuous batching at size B)."""
    N = len(cert)
    r = np.minimum(cert[:, 0], budget)
    ok = cert[:, 0] <= budget
    E = T = 0.0
    lat = np.zeros(N)
    if policy in ("static", "static_compact"):
        for b0 in range(0, N, B):
            rr = r[b0:b0 + B]
            n = len(rr)
            for t in range(1, int(rr.max()) + 1):
                act = n if policy == "static" else int((rr >= t).sum())
                j, ms = at(act)
                E += j * act; T += ms / 1000
            lat[b0:b0 + B] = T - 0  # completion time of the batch (from stream start)
    else:  # refill: closed queue, round by round, like the FPGA controller. Each
        # step runs the puzzles in the B slots (fewer in the tail, when the queue is
        # empty); a puzzle leaves after its certificate round (or the budget) and the
        # next queued puzzle takes its slot before the next step. (Fixed 2026-12-03:
        # the earlier version charged ceil(work / B) full steps and ignored the tail.)
        nxt, rem = 0, []
        while nxt < N and len(rem) < B:
            rem.append(int(r[nxt])); nxt += 1
        while rem:
            act = len(rem)
            j, ms = at(act)
            E += j * act; T += ms / 1000
            rem = [x - 1 for x in rem if x > 1]
            while nxt < N and len(rem) < B:
                rem.append(int(r[nxt])); nxt += 1
    return {"energy_per_correct_J": E / ok.sum(), "makespan_s": T, "correct_per_s": ok.sum() / T,
            "acc": float(ok.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="results/novelty")
    ap.add_argument("--hw", default="results/novelty/p2_hw.json")
    ap.add_argument("--gpu", default="results/bench_hpc3.jsonl")
    ap.add_argument("--out", default="results/novelty/p2_sched.json")
    a = ap.parse_args()
    hw = json.load(open(a.hw))
    at, gpu_rows = gpu_curve(a.gpu)
    res = {"hw": hw, "fpga": {}, "gpu": {}}
    # int8 engines use the int8 traces (3 seeds); int4-weight engines use the int4
    # traces (the hardware runs the int4 model, so its certificate rounds differ).
    jobs = [(f, False) for f in sorted(glob.glob(os.path.join(a.traces, "traces_k16_seed*.npz")))]
    jobs += [(f, True) for f in sorted(glob.glob(os.path.join(a.traces, "traces_int4_k16_seed*.npz")))]
    for f, is_w4 in jobs:
        cert, seed = cert_rounds(f)
        N = len(cert)
        for name, h in hw.items():
            if bool(h.get("int4_weights")) != is_w4:
                continue
            ns = h["ns"]
            cyc_step = h["cycles_per_round"]
            f_hz = h["fmax_mhz"] * 1e6
            pols = [("static", 1), ("refill", 1)] + [("race", k) for k in (2, 4, 8, 16) if k <= max(ns, 2) * 2]
            for pol, k in pols:
                steps, recs, sr = simulate(cert, ns, pol, k)
                loads = N * (k if pol == "race" else 1)
                t = (steps * cyc_step + loads * h["cycles_per_load"]) / f_hz
                okn = sum(1 for _, _, c in recs if c)
                lat = np.array([(e - s) * cyc_step / f_hz for s, e, _ in recs])
                key = f"{name}|{pol}|k{k}"
                res["fpga"].setdefault(key, []).append({
                    "seed": seed, "acc": okn / N, "steps": steps, "slot_rounds": sr,
                    "makespan_s": t, "correct_per_s": okn / t,
                    "lat_p50_s": float(np.percentile(lat, 50)), "lat_p99_s": float(np.percentile(lat, 99)),
                    "energy_per_correct_J": h["power_w"] * t / okn,
                    "utilization": (sr / (steps * ns)) if sr else None})
            # Single stream (one puzzle at a time, latency-bound): the engine runs all
            # NS slots in lockstep whether they hold work or not, so time and power per
            # round are the same with 1 copy (other slots idle) or NS racing copies.
            t_round = cyc_step / f_hz
            for k in sorted({1, ns}):
                R = np.minimum(cert[:, :k].min(axis=1), BUDGET)
                ok = cert[:, :k].min(axis=1) <= BUDGET
                t = R * t_round + h["cycles_per_load"] * k / f_hz
                res["fpga"].setdefault(f"{name}|single-stream|k{k}", []).append({
                    "seed": seed, "acc": float(ok.mean()), "steps": int(R.sum()), "slot_rounds": int(R.sum() * k),
                    "makespan_s": float(t.sum()), "correct_per_s": float(ok.sum() / t.sum()),
                    "lat_p50_s": float(np.percentile(t, 50)), "lat_p99_s": float(np.percentile(t, 99)),
                    "energy_per_correct_J": float(h["power_w"] * t.sum() / ok.sum()), "utilization": k / ns})
        if is_w4:
            continue
        for B in (1, 8, 64, 512, 1000):
            for pol in ("static", "static_compact", "refill"):
                res["gpu"].setdefault(f"A100bf16|B{B}|{pol}", []).append({"seed": seed, **gpu_sim(cert, B, pol, at)})
    # mean over seeds
    summ = {}
    for side in ("fpga", "gpu"):
        for key, lst in res[side].items():
            summ[f"{side}|{key}"] = {m: float(np.mean([x[m] for x in lst])) for m in lst[0]
                                     if m != "seed" and lst[0][m] is not None}
    res["summary"] = summ
    json.dump(res, open(a.out, "w"), indent=1)
    print("| Platform / config | Policy | Acc | Correct puzzles/s | Latency p50 (s) | p99 (s) | Energy per correct (J) | Slot use |")
    print("|---|---|---|---|---|---|---|---|")
    for key, s in summ.items():
        side, *rest = key.split("|")
        if side == "fpga":
            name, pol, k = rest
            print(f"| FPGA {name} | {pol} {k} | {s['acc']:.1%} | {s['correct_per_s']:.3f} | {s['lat_p50_s']:.2f} | "
                  f"{s['lat_p99_s']:.2f} | {s['energy_per_correct_J']:.2f} | {s.get('utilization', 0):.0%} |")
    for key, s in summ.items():
        side, *rest = key.split("|")
        if side == "gpu":
            print(f"| {rest[0]} {rest[1]} | {rest[2]} | {s['acc']:.1%} | {s['correct_per_s']:.1f} | - | - | "
                  f"{s['energy_per_correct_J']:.3f} | - |")


if __name__ == "__main__":
    main()
