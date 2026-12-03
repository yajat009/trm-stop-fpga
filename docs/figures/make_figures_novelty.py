"""Figures 6-12 for docs/novelty_experiments.md (Claude, 2026-12-02).

Reads results/novelty/*.json and traces. Run from the repo root:
    python3 docs/figures/make_figures_novelty.py
Colors: the first three slots of the validated categorical palette (blue,
orange, aqua), plus grey for reference lines. One y-axis per panel.
"""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, "results", "novelty")
C1, C2, C3, GREY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
INK, INK2, SURF = "#191919", "#666666", "#ffffff"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "lines.linewidth": 2})
KS = [1, 2, 4, 8, 16]


def J(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, name), dpi=200)
    plt.close(fig)
    print("wrote", name)


def label_end(ax, x, y, text, color, dy=0.0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=10, color=INK)
    ax.plot([x], [y], "o", color=color, ms=6, mec=SURF, mew=1.5)


def fig6_7():
    p1 = J("p1_racing.json")
    if not p1:
        return
    s = p1["summary_mean_std"]
    g = lambda k: s.get(k, [np.nan, 0])  # noqa: E731
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4))
    for key, lab, col in (("race_G16.acc", "Certified race", C1), ("vote16.acc", "Vote over k copies (16 rounds)", C2),
                          ("halt_race.acc", "Halting-head race", C3)):
        m = np.array([g(f"k{k}.{key}")[0] for k in KS]) * 100
        e = np.array([g(f"k{k}.{key}")[1] for k in KS]) * 100
        a.errorbar(KS, m, yerr=e, color=col, marker="o", ms=6, capsize=3)
        label_end(a, KS[-1], m[-1], lab, col, dy={"Certified race": 11, "Halting-head race": -3}.get(lab, -12))
    a.set_xscale("log", base=2); a.set_xticks(KS); a.set_xticklabels(KS); a.set_xlim(0.8, 60)
    a.set_xlabel("Copies per puzzle (k)"); a.set_ylabel("Exact accuracy, 1,000 test puzzles (%)")
    a.set_title("Accuracy (mean of 3 seeds, bars: std)", fontsize=11, loc="left")
    m = [g(f"k{k}.race_G16.rounds_mean")[0] for k in KS]
    p99 = [g(f"k{k}.race_G16.rounds_p99")[0] for k in KS]
    b.plot(KS, m, color=C1, marker="o"); label_end(b, KS[-1], m[-1], "Mean", C1)
    b.plot(KS, p99, color=C1, marker="s", ls="--"); label_end(b, KS[-1], p99[-1], "99th percentile", C1)
    b.set_xscale("log", base=2); b.set_xticks(KS); b.set_xticklabels(KS); b.set_xlim(0.8, 40)
    b.set_xlabel("Copies per puzzle (k)"); b.set_ylabel("Rounds until the first certificate")
    b.set_ylim(0, 17); b.set_title("Latency of the certified race (budget 16)", fontsize=11, loc="left")
    save(fig, "fig6_racing.png")

    fig, a = plt.subplots(figsize=(8.5, 5))
    xs = [g(f"k{k}.race_G16.work_mean")[0] for k in KS]; ys = [g(f"k{k}.race_G16.acc")[0] * 100 for k in KS]
    a.plot(xs, ys, color=C1, marker="o", label="Certified race, k = 1..16")
    for k, x, y in zip(KS, xs, ys):
        a.annotate(f"k={k}", (x, y), xytext=(4, -12), textcoords="offset points", fontsize=9, color=INK2)
    ad = [(g(f"adaptive.k16_r{r}.work_mean")[0], g(f"adaptive.k16_r{r}.acc")[0] * 100, r) for r in (1, 2, 3, 4, 6, 8)]
    a.plot([x for x, _, _ in ad], [y for _, y, _ in ad], color=C3, marker="D", label="Adaptive: 1 copy, add 15 at round r")
    for x, y, r in ad:
        a.annotate(f"r={r}", (x, y), xytext=(4, 5), textcoords="offset points", fontsize=9, color=INK2)
    xs = [16 * k for k in KS]; ys = [g(f"k{k}.vote16.acc")[0] * 100 for k in KS]
    a.plot(xs, ys, color=C2, marker="s", label="Vote over k copies, 16 rounds each")
    a.set_xscale("log"); a.set_xlabel("Work per puzzle (copy-rounds, mean; log scale)")
    a.set_ylabel("Exact accuracy (%)"); a.legend(frameon=False, loc="lower right")
    a.set_title("Accuracy against work (1,000 test puzzles, mean of 3 seeds)", fontsize=11, loc="left")
    save(fig, "fig7_work_accuracy.png")


def fig8_9():
    hw = J("p2_hw_all.json"); sch = J("p2_sched.json")
    if hw:
        names = [n for n in hw if not n.endswith("uram") or True]
        K26 = {"LUT": 117120, "BRAM": 288, "URAM": 64, "DSP": 1248}
        fig, a = plt.subplots(figsize=(10, 4.4))
        x = np.arange(len(names)); w = 0.2
        for i, (res, col) in enumerate((("LUT", C1), ("BRAM", C2), ("URAM", C3), ("DSP", GREY))):
            vals = [100 * (hw[n].get("impl_util") or hw[n]["csynth_util"])[res] / K26[res] for n in names]
            a.bar(x + (i - 1.5) * w, vals, w * 0.9, color=col, label=res)
        a.axhline(100, color=INK, lw=1, ls="--"); a.text(-0.6, 103, "device limit", ha="left", fontsize=9)
        lab = []
        for n in names:
            src = "P&R" if hw[n].get("impl_util") else "HLS est."
            lab.append(n.replace("_", "\n") + f"\n({src})")
        a.set_xticks(x); a.set_xticklabels(lab, fontsize=8.5)
        a.set_ylabel("Share of the K26 device (%)"); a.legend(frameon=False, ncol=4, loc="upper right")
        a.set_title("Multi-slot engine resources (pe = MACs/cycle per slot, ns = slots)", fontsize=11, loc="left")
        save(fig, "fig8_multislot_resources.png")
    if sch:
        s = sch["summary"]
        rows = []
        for key, v in s.items():
            side, *rest = key.split("|")
            if side == "fpga" and (rest[0] in ("pe64_ns2", "pe32_ns4_uram") or (rest[0] == "pe32_ns1" and rest[1] == "static")) and (
                    rest[1] in ("static", "refill") or (rest[1] in ("race", "single-stream") and rest[2] in ("k1", "k2", "k4"))):
                pol = {"single-stream": "one puzzle at a time"}.get(rest[1], rest[1])
                if rest[1] in ("race", "single-stream"):
                    pol += f", {rest[2][1:]} cop{'y' if rest[2] == 'k1' else 'ies'}"
                rows.append((f"FPGA {rest[0]}, {pol}", v["energy_per_correct_J"], v["acc"], C1))
            if side == "gpu" and rest[1] in ("B1", "B64", "B1000") and not (rest[1] == "B1" and rest[2] != "static"):
                rows.append((f"A100 bf16 batch {rest[1][1:]}, {rest[2].replace('_', ' ')}", v["energy_per_correct_J"],
                             v["acc"], C2))
        fig, a = plt.subplots(figsize=(10, 0.32 * len(rows) + 1.2))
        y = np.arange(len(rows))[::-1]
        a.barh(y, [r[1] for r in rows], color=[r[3] for r in rows], height=0.65)
        for yi, r in zip(y, rows):
            a.text(r[1] * 1.08, yi, f"{r[1]:.2f} J  ({r[2]:.1%} correct)", va="center", fontsize=8.5, color=INK)
        a.set_yticks(y); a.set_yticklabels([r[0] for r in rows], fontsize=8.5); a.set_xscale("log")
        a.set_xlabel("Energy per correct puzzle (J, log scale)\nFPGA: vectorless power estimate. A100: measured J/puzzle-round x simulated schedule")
        a.set_title("Energy per correct puzzle, 1,000 test puzzles (blue: FPGA, orange: A100)", fontsize=11, loc="left")
        a.set_xlim(right=a.get_xlim()[1] * 6)
        save(fig, "fig9_energy_per_correct.png")


def fig10():
    p3 = J("p3.json")
    if not p3:
        return
    seeds = list(p3["per_seed"].values())
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4))
    ks = ["k1", "k4", "k16"]
    rl = [np.mean([s["granularity"][k]["passes_round_level"] for s in seeds]) for k in ks]
    ul = [np.mean([s["granularity"][k]["passes_update_level"] for s in seeds]) for k in ks]
    x = np.arange(3)
    a.bar(x - 0.18, rl, 0.34, color=GREY, label="Check once per round")
    a.bar(x + 0.18, ul, 0.34, color=C1, label="Check after every y update")
    for xi, r, u in zip(x, rl, ul):
        a.text(xi + 0.18, u + 5, f"-{1 - u / r:.0%}", ha="center", fontsize=10, color=INK)
    a.set_xticks(x); a.set_xticklabels(["1 copy", "race, 4 copies", "race, 16 copies"])
    a.set_ylabel("Network passes per puzzle (mean, all copies)"); a.legend(frameon=False, loc="upper left")
    a.set_title("(a) Stop granularity", fontsize=11, loc="left")
    s0 = seeds[0]
    fx = sorted((v["rounds"], v["acc"] * 100) for v in s0["giveup_fixed"].values())
    b.plot([p[0] for p in fx], [p[1] for p in fx], color=GREY, marker="o", ms=4, label="Fixed give-up limit G = 1..16")
    vi = [(v["rounds"], v["acc"] * 100) for v in s0["giveup_violation_test"].values()]
    b.scatter([p[0] for p in vi], [p[1] for p in vi], color=C2, s=16, label="Violation rule (m, r0 grid)", zorder=3)
    rs = [(v["rounds"], v["acc"] * 100, k) for k, v in s0["restarts"].items() if k.startswith("B16_cut")]
    b.scatter([p[0] for p in rs], [p[1] for p in rs], color=C1, marker="D", s=30,
              label="Restart with a new copy every c rounds (budget 16)", zorder=4)
    b.set_xlabel("Rounds per puzzle (mean)"); b.set_ylabel("Certified accuracy (%)")
    b.set_ylim(75, 96); b.legend(frameon=False, loc="lower right", fontsize=9)
    b.set_title("(b) Give-up and restarts, one slot (seed 0)", fontsize=11, loc="left")
    save(fig, "fig10_granularity_giveup.png")


def fig11():
    p4 = J("p4_h3.json")
    if not p4:
        return
    hosts = p4["assumptions"]["hosts_s"]
    t_axi = p4["assumptions"]["t_axi_s"]
    iv = np.logspace(-5, 0, 200)
    fig, a = plt.subplots(figsize=(9, 4.6))
    for (name, hs), col, ls in zip(hosts.items(), (C3, C1, C2, C2), ("-", "-", "-", "--")):
        a.plot(iv * 1e3, 100 * (hs + 3 * t_axi) / iv, color=col, ls=ls, label=name)
    eng = {}
    for r in p4["rows"]:
        if r["granularity"] == "round":
            eng[r["engine"]] = r["t_round_s"]
    for name, t in eng.items():
        for tt, gl in ((t, "round"), (t / 3, "y update")):
            a.axvline(tt * 1e3, color="#d0d0d0", lw=1)
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(1e-4, 1e3)
    a.text(400, 3e-4, "built engines\n(P&R estimates)", ha="center", fontsize=9, color=INK2)
    a.text(2.34, 3e-4, "proposal\ntarget", ha="center", fontsize=9, color=INK2)
    a.text(0.0234, 3e-4, "100x\ntarget", ha="center", fontsize=9, color=INK2)
    a.set_xlabel("Time between stop decisions (ms, log scale); grey lines: our engines and projected engines")
    a.set_ylabel("Extra time for host-decided stopping (%)")
    a.legend(frameon=False, fontsize=9, loc="upper right")
    a.set_title("H3: when does on-chip stopping matter? (model, not measured)", fontsize=11, loc="left")
    save(fig, "fig11_h3_model.png")


def fig12():
    f8 = os.path.join(RES, "traces_k16_seed0.npz"); f4 = os.path.join(RES, "traces_int4_k16_seed0.npz")
    if not (os.path.exists(f8) and os.path.exists(f4)):
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4))
    for f, lab, col in ((f8, "int8 weights", C1), (f4, "int4 weights (post-training)", C2)):
        d = np.load(f); nv = int(d["n_val"])
        c = d["correct"][nv:, 0, 2::3].mean(0) * 100
        a.plot(np.arange(1, 17), c, color=col, marker="o", ms=4); label_end(a, 16, c[-1], lab, col)
        chk = d["chk"][nv:, :, 2::3]
        acc = [chk[:, :k].any(axis=(1, 2)).mean() * 100 for k in KS]
        b.plot(KS, acc, color=col, marker="o"); label_end(b, 16, acc[-1], lab, col, dy=8 if col == C1 else -8)
    a.set_xlabel("Round"); a.set_ylabel("Exact accuracy, one copy (%)"); a.set_xlim(0.5, 22); a.set_xticks([1, 4, 8, 12, 16])
    a.set_title("(a) Accuracy by round", fontsize=11, loc="left")
    b.set_xscale("log", base=2); b.set_xticks(KS); b.set_xticklabels(KS); b.set_xlim(0.8, 60)
    b.set_xlabel("Copies per puzzle (k)"); b.set_ylabel("Certified race accuracy, 16 rounds (%)")
    b.set_title("(b) The checker keeps int4 safe; racing recovers accuracy", fontsize=11, loc="left")
    save(fig, "fig12_int4.png")


def fig13():
    g = J("gar.json")
    if not g:
        return
    S = g["summary"]
    RS = [0, 1, 2, 4, 8, 16]
    col = {"y": C2, "sym": C1, "sympy": C3}
    name = {"y": "resampled y (GAR)", "sym": "symmetry copy", "sympy": "symmetry copy + resampled y"}
    fig = plt.figure(figsize=(18, 5.2))
    a = fig.add_subplot(1, 3, 1); b = fig.add_subplot(1, 3, 2, sharey=a); c3 = fig.add_subplot(1, 3, 3)
    # (a) sequential restarts in one slot
    for src in ("y", "sym", "sympy"):
        for gate, d, ls, mk, fld in (("halt", 16, "--", "o", "acc_with_fallback"), ("check", 16, "-", "o", "acc_gated"),
                                     ("check", 4, "-", "s", "acc_gated")):
            if src == "sympy" and gate == "halt":
                continue
            ks = [f"{src}|{gate}|d{d}|R{R}" for R in RS]
            if not all(k in S for k in ks):
                continue
            xs = [S[k]["work_mean"][0] for k in ks]; ys = [100 * S[k][fld][0] for k in ks]
            gl = "halting-head gate, 16-round blocks" if gate == "halt" else f"checker gate, {d}-round blocks"
            a.plot(xs, ys, color=col[src], ls=ls, marker=mk, ms=5, label=f"{name[src]}; {gl}")
    for ax in (a, b):
        ax.set_xscale("log"); ax.set_xticks([2, 4, 8, 16, 32]); ax.set_xticklabels(["2", "4", "8", "16", "32"])
        ax.minorticks_off()
    a.set_xlabel("Work per puzzle (copy-rounds, mean; log scale)")
    a.set_ylabel("Exact accuracy, 1,000 test puzzles (%)")
    a.set_title("(a) Restarts in one slot, R = 0..16 retries", fontsize=11, loc="left")
    a.legend(frameon=False, fontsize=8, loc="lower right")
    # (b) parallel race over k copies (checker gate)
    for src in ("y", "sym", "sympy"):
        ks = [f"{src}|race|k{k}" for k in KS]
        if not all(k in S for k in ks):
            continue
        xs = [S[k]["work_mean"][0] for k in ks]; ys = [100 * S[k]["acc_gated"][0] for k in ks]
        b.plot(xs, ys, color=col[src], marker="D", ms=5, label=name[src])
        for k, x, y in zip(KS, xs, ys):
            if src == "sym":
                b.annotate(f"k={k}", (x, y), xytext=(4, -12), textcoords="offset points", fontsize=8, color=INK2)
    b.set_xlabel("Work per puzzle (copy-rounds, mean; log scale)")
    b.set_title("(b) Parallel race of k copies, checker gate, 16 rounds", fontsize=11, loc="left")
    b.legend(frameon=False, fontsize=9, loc="lower right")
    # (c) wrong grids accepted by the halting-head gate (the checker gate accepts none)
    for src in ("y", "sym", "sympy"):
        ks = [f"{src}|halt|d16|R{R}" for R in RS]
        if all(k in S for k in ks):
            c3.plot(RS, [S[k]["wrong_accepts"][0] for k in ks], color=col[src], marker="o", ms=5, label=name[src])
    c3.text(1.1, 1.6, "symmetry copy and checker gate (any source): 0", fontsize=9, color=INK)
    c3.set_xscale("symlog", linthresh=1); c3.set_xticks(RS); c3.set_xticklabels([str(r) for r in RS]); c3.minorticks_off()
    c3.set_xlabel("Retries R (halting-head gate, 16-round blocks)")
    c3.set_ylabel("Wrong grids accepted per 1,000 puzzles")
    c3.set_title("(c) Wrong accepts of the halting-head gate", fontsize=11, loc="left")
    c3.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "fig13_gar_vs_symmetry.png")


if __name__ == "__main__":
    fig6_7(); fig8_9(); fig10(); fig11(); fig12(); fig13()
