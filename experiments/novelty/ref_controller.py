"""Python reference of the trm_multi slot controller (bit-exact contract).

Claude, 2026-12-02. hls/src/trm_multi.cpp must write exactly the records
this function returns, in the same order. Slots run rounds in lockstep.
After each round, every occupied slot runs its stop unit; in race mode a
certified slot stops the other slots of its group; slots that stopped
write a record (slot order) and are refilled in slot order, skipping
queued jobs whose group already certified (memory of the last NS groups).
"""
from __future__ import annotations

from collections import deque

import numpy as np

import trm_int as ti

R_CERT, R_STOP, R_KILLED = 1, 2, 3


def reference_controller(round_fn, jobs, ns, n_sup, stop_cfg, race):
    """round_fn(j, r) -> (answer digits in the copy frame, q, check_ok) for job j
    after round r (1-based). jobs: list of dicts with group, perm, src.
    Returns (records, steps, slot_rounds); a record is
    (job, reason, rounds, q, answer mapped back to the original frame)."""
    if race:  # the hardware skips queued copies using the last ns certified groups: needs contiguous groups
        gs = [j["group"] for j in jobs]
        seen = set()
        for i, g in enumerate(gs):
            assert g not in seen or gs[i - 1] == g, "race mode needs the copies of a group queued contiguously"
            seen.add(g)
    active = [False] * ns
    job = [0] * ns; rnd = [0] * ns; cnt = [0] * ns; prev = [None] * ns
    done = deque(maxlen=ns)
    nxt = 0
    recs, steps, slot_rounds = [], 0, 0

    def load(s):
        nonlocal nxt
        job[s], rnd[s], cnt[s], prev[s], active[s] = nxt, 0, 0, None, True
        nxt += 1

    for s in range(ns):
        if nxt < len(jobs):
            load(s)
    while any(active):
        steps += 1
        reason, info = [0] * ns, [None] * ns
        for s in range(ns):
            if not active[s]:
                continue
            slot_rounds += 1
            rnd[s] += 1
            ans, q, chk = round_fn(job[s], rnd[s])
            same = prev[s] is not None and bool(np.array_equal(ans, prev[s]))
            prev[s] = ans
            stop, cnt[s] = ti.stop_decide(stop_cfg, rnd[s], q, same, chk, cnt[s], n_sup=n_sup)
            if chk and (stop_cfg["rule"] == ti.RULE_CHECK or race):
                reason[s] = R_CERT
            elif stop:
                reason[s] = R_STOP
            info[s] = (ans, q)
        if race:
            for s in range(ns):
                if reason[s] != R_CERT:
                    continue
                for t in range(ns):
                    if t != s and active[t] and reason[t] == 0 and jobs[job[t]]["group"] == jobs[job[s]]["group"]:
                        reason[t] = R_KILLED
                done.append(jobs[job[s]]["group"])
        for s in range(ns):
            if reason[s]:
                jb = jobs[job[s]]
                ans, q = info[s]
                back = np.empty(81, dtype=np.int64)
                back[jb["src"]] = np.argsort(jb["perm"])[ans]
                recs.append((job[s], reason[s], rnd[s], int(q), back))
                active[s] = False
        for s in range(ns):
            if active[s]:
                continue
            while race and nxt < len(jobs) and jobs[nxt]["group"] in done:
                nxt += 1
            if nxt < len(jobs):
                load(s)
    return recs, steps, slot_rounds
