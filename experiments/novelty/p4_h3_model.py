"""P4: analytic model of host-decided versus on-chip stopping (hypothesis H3).

Claude, 2026-12-02. No board measurement; every number is an estimate.

A stop decision happens at a decision point: once per round, once per y
update (3 per round) or, with NS lockstep slots, once per round for all
slots. Host-decided stopping stalls the engine at every decision point for

    t_host = t_irq + n_rd * t_axi + t_sw + n_wr * t_axi

(interrupt to the ISR, AXI-Lite reads of status or answer, the software
decision, AXI-Lite writes to restart or refill). On-chip stopping costs the
checker and stop unit only: the checker takes 90 cycles (synthesis report
top_sudoku_check) and the stop unit 0 cycles (combinational), so 90 cycles
per decision point.

Host timing sources:
* Interrupt latency, Zynq UltraScale+ (ZCU102), bare-metal / FreeRTOS:
  Horst, Wiesboeck, Wild, Baumgarten, "Quantifying the Latency and Possible
  Throughput of External Interrupts on Cyber-Physical Systems",
  CPS-IoTBench 2020 (arXiv 2009.00506): 232 ns average for the
  minimal-latency benchmark (B-Lmin); the maximal-latency benchmark
  (B-Lmax, their Fig. 4c) reaches about 8.6 us.
* AXI-Lite register access from the A53: no peer-reviewed number found;
  we assume 0.2 us per access (community reports of 160-240 ns) and sweep it.
* Linux user space (UIO): no verified source found; assumed 20-200 us
  per decision and swept. Treat as an assumption.

Decision counts and compute times come from the synthesis numbers
(results/novelty/p2_hw.json) and the traces (mean rounds per puzzle).

    python p4_h3_model.py --hw results/novelty/p2_hw.json --out results/novelty/p4_h3.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

HOSTS = {   # seconds per decision, excluding AXI accesses
    "bare-metal best (B-Lmin 0.232 us + 1 us software)": 0.232e-6 + 1e-6,
    "bare-metal worst (B-Lmax ~8.6 us + 1 us software)": 8.6e-6 + 1e-6,
    "Linux user space, assumed 20 us": 20e-6,
    "Linux user space, assumed 200 us": 200e-6,
}
T_AXI = 0.2e-6            # assumed per AXI-Lite access
CHECK_CYCLES = 90         # on-chip checker; stop unit is combinational
ANSWER_WORDS = 11         # 81 4-bit digits packed in 32-bit words


def overhead(t_unit, ns, host_s, host_checks):
    """Fraction of extra time per decision point: host stall versus compute time t_unit.
    host_checks: the host reads the answers and runs the checker in software
    (no on-chip checker); else it reads one status word per slot."""
    reads = ns * (ANSWER_WORDS if host_checks else 1)
    writes = 1 + ns  # restart, plus one refill pointer per slot in the worst case
    t = host_s + (reads + writes) * T_AXI + (ns * 1e-6 if host_checks else 0)
    return t / t_unit, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hw", default="results/novelty/p2_hw.json")
    ap.add_argument("--out", default="results/novelty/p4_h3.json")
    a = ap.parse_args()
    hw = json.load(open(a.hw))
    engines = {}
    for name, h in hw.items():
        engines[name] = (h["cycles_per_round"] / (h["fmax_mhz"] * 1e6), h["ns"], h["fmax_mhz"])
    # Projected engines (not built): the proposal's speed target and 10x / 100x beyond it.
    engines["projected 0.0375 s per 16 rounds (proposal target)"] = (0.0375 / 16, 1, 200)
    engines["projected 10x faster than target"] = (0.0375 / 160, 1, 200)
    engines["projected 100x faster than target"] = (0.0375 / 1600, 1, 200)
    res = {"assumptions": {"t_axi_s": T_AXI, "hosts_s": HOSTS, "check_cycles": CHECK_CYCLES}, "rows": []}
    print("| Engine | Time per round | Granularity | On-chip overhead | " + " | ".join(HOSTS) + " |")
    print("|---|---|---|---|" + "---|" * len(HOSTS))
    for ename, (t_round, ns, f_mhz) in engines.items():
        for gran, units in (("round", 1), ("y update", 3)):
            t_unit = t_round / units
            onchip = CHECK_CYCLES / (f_mhz * 1e6) / t_unit
            cells = []
            row = {"engine": ename, "t_round_s": t_round, "ns": ns, "granularity": gran,
                   "onchip_overhead": onchip, "host": {}}
            for hname, hs in HOSTS.items():
                f_on, _ = overhead(t_unit, ns, hs, host_checks=False)
                f_sw, _ = overhead(t_unit, ns, hs, host_checks=True)
                row["host"][hname] = {"status_only": f_on, "host_checks": f_sw}
                cells.append(f"{f_on:.2%} / {f_sw:.2%}")
            res["rows"].append(row)
            print(f"| {ename} | {t_round * 1e3:.2f} ms | {gran} | {onchip:.4%} | " + " | ".join(cells) + " |")
    # Break-even: decision interval at which the host stall is 1% and 10% of compute.
    be = {}
    for hname, hs in HOSTS.items():
        t = hs + 3 * T_AXI
        be[hname] = {"interval_for_1pct_s": t / 0.01, "interval_for_10pct_s": t / 0.10}
    res["break_even"] = be
    print("\nDecision interval at which host-decided stopping costs 1% / 10% extra time (one slot):")
    for k, v in be.items():
        print(f"  {k}: {v['interval_for_1pct_s'] * 1e3:.3f} ms / {v['interval_for_10pct_s'] * 1e3:.3f} ms")
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
