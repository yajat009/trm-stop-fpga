"""Figures 4 and 5 for docs/report.md (added 2026-11-30).

Fig. 4: time and energy per puzzle-round on each platform
        (results/bench_*.jsonl, measured; FPGA rows are synthesis/Vivado estimates).
Fig. 5: accelerator design-space sweep (reports/trm_top*, Vitis 2026.1 + Vivado).
"""
import json
import os

import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a63d2"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False})

# FPGA sweep (cycles per round from csynth; clock from Vivado post-route; power from Vivado, vectorless)
FPGA = [  # (MACs/cycle, cycles/round, clock MHz, power W, LUT, DSP, BRAM18, URAM)
    (32, 158.01e6, 200, 0.71, 23046, 148, 165, 48),
    (64, 90.10e6, 200, 1.22, 36042, 218, 229, 64),
    (128, 50.57e6, 170, 1.36 * 0.85 + 0.30 * 0.15, 61941, 447, 286, 60),  # 1.36 W at 200 MHz, dynamic scaled to 170
]
MACS_PER_ROUND = 4.35e9   # 21 passes, token mixing padded 97 -> 128


def load(name):
    with open(os.path.join(ROOT, "results", name)) as f:
        return [json.loads(l) for l in f]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, name), dpi=200)
    plt.close(fig)


rows = load("bench_mac.jsonl") + load("bench_hpc3.jsonl")
pick = lambda lab, b: next(r for r in rows if r["label"] == lab and r["batch"] == b)  # noqa: E731
bars = []  # (label, ms per puzzle-round, J per puzzle-round or None, kind)
for pe, cyc, mhz, w, *_ in FPGA:
    s = cyc / (mhz * 1e6)
    bars.append((f"FPGA, {pe} MACs/cycle (est.)", 1e3 * s, s * w, "fpga"))
bars += [("Xeon 6148, 16 cores, 1 puzzle", pick("HPC3 CPU 16 cores", 1)["ms_per_puzzle_round"], None, "cpu"),
         ("Apple M4 CPU, 1 puzzle", pick("Mac CPU", 1)["ms_per_puzzle_round"], None, "cpu"),
         ("Apple M4 GPU, 1 puzzle", pick("Mac GPU", 1)["ms_per_puzzle_round"], None, "gpu"),
         ("A100 bf16, 1 puzzle", pick("A100 bf16", 1)["ms_per_puzzle_round"], pick("A100 bf16", 1)["j_per_puzzle_round"], "gpu"),
         ("A100 bf16, 2,048 puzzles (per puzzle)", pick("A100 bf16", 2048)["ms_per_puzzle_round"],
          pick("A100 bf16", 2048)["j_per_puzzle_round"], "gpu")]
col = {"fpga": C[1], "cpu": C[0], "gpu": C[2]}

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
y = range(len(bars))[::-1]
a1.barh(list(y), [b[1] for b in bars], color=[col[b[3]] for b in bars], height=0.6)
for yi, b in zip(y, bars):
    a1.text(b[1] * 1.15, yi, f"{b[1]:,.1f} ms" if b[1] >= 1 else f"{b[1]:.2f} ms", va="center", fontsize=10, color=INK)
a1.set_yticks(list(y)); a1.set_yticklabels([b[0] for b in bars], fontsize=10)
a1.set_xscale("log"); a1.set_xlim(0.1, 8000)
a1.set_xlabel("Time per puzzle-round (ms, log scale)")
a1.axvline(37.5, color=INK2, ls="--", lw=1)
a1.text(37.5 * 1.1, -0.45, "proposal target (0.6 s / 16 rounds)", fontsize=9, color=INK2, va="center")
a1.grid(axis="x", color=GRID)
eb = [b for b in bars if b[2] is not None]
ye = range(len(eb))[::-1]
a2.barh(list(ye), [b[2] for b in eb], color=[col[b[3]] for b in eb], height=0.6)
for yi, b in zip(ye, eb):
    a2.text(b[2] + 0.02, yi, f"{b[2]:.2f} J", va="center", fontsize=10, color=INK)
a2.set_yticks(list(ye)); a2.set_yticklabels([b[0] for b in eb], fontsize=10)
a2.set_xlim(0, 1.15); a2.set_xlabel("Energy per puzzle-round (J)")
a2.grid(axis="x", color=GRID)
fig.suptitle("One TRM round (21 network passes) on each platform. CPU/GPU: measured (A100 energy from NVML, whole board).\n"
             "FPGA: synthesis cycle count x post-route clock; Vivado vectorless power. CPU energy not measured.",
             x=0.01, ha="left", fontsize=11, color=INK)
save(fig, "fig4_platforms.png")

# Figure 5: sweep
fig, ax = plt.subplots(figsize=(8, 4.8))
pes = [f[0] for f in FPGA]
sec = [f[1] / (f[2] * 1e6) for f in FPGA]
floor = [MACS_PER_ROUND / p / 200e6 for p in [32, 64, 128, 256, 512, 1024]]
ax.plot(pes, sec, color=C[1], marker="o", lw=2, ms=8, label="built: synthesis cycles at post-route clock")
ax.plot([32, 64, 128, 256, 512, 1024], floor, color=C[0], ls="--", marker="s", ms=5,
        label="ideal: multiplies only, 200 MHz (no other work)")
for p, s, f, off in zip(pes, sec, FPGA, [(10, 6), (10, 8), (12, 2)]):
    ax.annotate(f"{s:.2f} s at {f[2]} MHz\nLUT {f[4] / 1e3:.0f}k, DSP {f[5]}\nBRAM {f[6] / 288:.0%}, URAM {f[7] / 64:.0%}",
                (p, s), xytext=off, textcoords="offset points", fontsize=9, color=INK, va="bottom")
ax.axhline(0.0375, color=INK2, ls=":", lw=1)
ax.text(34, 0.0335, "proposal target 0.0375 s per round", ha="left", va="top", fontsize=9, color=INK2)
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xticks([32, 64, 128, 256, 512, 1024]); ax.set_xticklabels(["32", "64", "128", "256", "512", "1024"])
ax.set_xlabel("Multiply-accumulates per cycle (MV_PE)")
ax.set_ylabel("Seconds per round (log scale)")
ax.set_ylim(0.015, 2.5)
ax.grid(color=GRID)
ax.legend(frameon=False, fontsize=9, loc="upper right")
ax.set_title("Accelerator sweep, all bit-exact in C-sim and placed and routed on the K26\n"
             "128 MACs/cycle misses 200 MHz (170 MHz) and fills block RAM (99%)", color=INK, fontsize=11, loc="left")
save(fig, "fig5_sweep.png")
print("figures 4 and 5 written to", HERE)
