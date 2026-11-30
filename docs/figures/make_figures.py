"""Slide-ready figures for docs/report.md. Numbers are copied from the
experiment outputs listed next to each figure (build/*.out)."""
import os

import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=200)
    plt.close(fig)


# Figure 1: share of MACs still done per round (analyze_proxy_60.out)
rounds = list(range(1, 9))
work = {"threshold 0 (exact)": [63, 49, 44, 43, 43, 43, 43, 43],
        "threshold 1": [38, 16, 7, 5, 4, 3, 3, 3],
        "threshold 2": [29, 9, 3, 1, 1, 1, 0, 1],
        "threshold 3": [25, 5, 1, 0, 0, 0, 0, 0]}
acc = {"threshold 0 (exact)": 42, "threshold 1": 37, "threshold 2": 40, "threshold 3": 22}
fig, ax = plt.subplots(figsize=(8, 4.5))
label_y = [43, 12, 6.5, 1]   # spread so the labels of the low lines do not overlap
for (k, v), c, ly in zip(work.items(), C, label_y):
    ax.plot(rounds, v, color=c, lw=2, marker="o", ms=6, label=f"{k} (accuracy {acc[k]}%)")
    ax.annotate(f"{k}  (acc. {acc[k]}%)", (8, v[-1]), xytext=(8.25, ly), textcoords="data",
                va="center", color=INK, fontsize=11,
                arrowprops=dict(arrowstyle="-", color=c, lw=1) if abs(ly - v[-1]) > 2 else None)
ax.set_xlim(1, 11.6); ax.set_ylim(0, 70)
ax.set_xticks(rounds)
ax.set_xlabel("Round (21 network passes each)")
ax.set_ylabel("Multiply-adds still done (%)")
ax.grid(axis="y", color=GRID)
ax.set_title("Skip-unchanged engine: work still needed per round\n(stand-in model, 60 easy puzzles; float accuracy 42%)",
             color=INK, fontsize=12, loc="left")
save(fig, "fig1_work_per_round.png")

# Figure 2: one 256 -> 768 layer, same chip area (synthesis + measured change rates)
labels = ["Dense\n64 MACs/cycle", "Skip-unchanged\n32 MACs/cycle\nthreshold 0", "Skip-unchanged\n32 MACs/cycle\nthreshold 2"]
cycles = [3080, round(259 + 24 * 0.465 * 256 + 24), round(259 + 24 * 0.055 * 256 + 24)]
fig, ax = plt.subplots(figsize=(8, 4.5))
bars = ax.bar(labels, cycles, color=[C[0], C[1], C[1]], width=0.55)
for b, v in zip(bars, cycles):
    ax.text(b.get_x() + b.get_width() / 2, v + 60, f"{v:,} cycles", ha="center", color=INK, fontsize=11)
ax.set_ylabel("Cycles per layer call (lower is faster)")
ax.set_ylim(0, 3700)
ax.grid(axis="y", color=GRID)
ax.set_title("Same chip area (about 33 DSP, 3.3k to 3.8k LUT): projected cycles per layer\n"
             "(synthesized cost x measured change rate; not measured end to end)", color=INK, fontsize=12, loc="left")
save(fig, "fig2_same_area.png")
print("figures written to", OUT)
