"""Collect trm_multi synthesis, place-and-route and power results (novelty P2).

Claude, 2026-12-02. Reads reports/trm_multi_pe<PE>_ns<NS>[_uram]/ and writes
results/novelty/p2_hw.json and a markdown table.

cycles_per_round = 21 x (latency of one network pass, from csynth; the pass
latency is fixed) + the "finish" loop total (heads of all NS slots, one after
another) + NS x 100 cycles margin for the refill decision. cycles_per_load is
the load_job latency (one job into one slot). The clock is 200 MHz when
post-route timing is met, else 1 / post-route period. Power is the Vivado
vectorless estimate of the routed design (scripts/remote_power.sh).
"""
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def lat(rpt, name):
    for line in open(rpt):
        if re.match(rf"^\|\s*\+*\s*{re.escape(name)}\s*\|", line):
            cols = [c.strip() for c in line.split("|")]
            for c in cols[4:8]:
                if c.isdigit():
                    return int(c)
    return None


def csynth_util(rpt):
    for line in open(rpt):
        if re.match(r"^\|\+ trm_multi\s*\|", line):
            c = [x.strip() for x in line.split("|")]
            g = lambda s: int(s.split()[0]) if s and s != "-" else 0  # noqa: E731
            return {"BRAM": g(c[11]), "DSP": g(c[12]), "FF": g(c[13]), "LUT": g(c[14]), "URAM": g(c[15])}
    return None


def main():
    out, rows = {}, []
    for d in sorted(glob.glob(os.path.join(ROOT, "reports", "trm_multi_pe*"))):
        name = os.path.basename(d).replace("trm_multi_", "")
        m = re.match(r"pe(\d+)_ns(\d+)(?:_pp(\d+))?(_sh)?(_uram)?(_w4)?", name)
        pe, ns, uram, w4 = int(m.group(1)), int(m.group(2)), bool(m.group(5)), bool(m.group(6))
        pp, shared = int(m.group(3) or 1), bool(m.group(4))
        syn = glob.glob(os.path.join(d, "hls_trm_multi/sol1/syn/report/csynth.rpt"))
        if not syn:
            continue
        net = lat(syn[0], "p_anonymous_namespace_net")
        heads = None  # heads are inlined into the "finish" loop (all slots, one after another)
        rows_total = None
        for line in open(syn[0]):
            if re.match(r"^\|\s*o finish\s*\|", line):
                c = [x.strip() for x in line.split("|")]
                heads = int(c[8])
            elif rows_total is None and re.match(r"^\|\s*o rows\s*\|", line):
                c = [x.strip() for x in line.split("|")]
                rows_total = int(c[8])
        # NS = 1: HLS flattens the one-trip "finish" loop, so read the heads() row loop
        # instead (fixed 2026-12-03; it was None, so heads were missing from the round time)
        if heads is None and ns == 1:
            heads = rows_total
        load = lat(syn[0], "p_anonymous_namespace_load_job")
        rec = {"pe": pe, "ns": ns, "pp": pp, "shared": shared, "state_uram": uram, "int4_weights": w4, "net_cycles": net, "heads_cycles": heads,
               "cycles_per_load": load, "finish_cycles": heads, "csynth_util": csynth_util(syn[0])}
        rec["cycles_per_round"] = 21 * net + (heads or 0) + ns * 100
        impl = glob.glob(os.path.join(d, "hls_trm_multi/sol1/impl/report/verilog/export_impl.rpt"))
        if impl:
            t = open(impl[0]).read()
            u = {k: int(re.search(rf"^{k}:\s+(\d+)", t, re.M).group(1)) for k in ("LUT", "FF", "DSP", "BRAM", "URAM")}
            per = float(re.search(r"Post-Route\s*\|\s*([\d.]+)", t).group(1))
            rec.update({"impl_util": u, "post_route_ns": per, "timing_met": "Timing was met" in t})
            rec["fmax_mhz"] = 200.0 if rec["timing_met"] else round(1000 / per, 1)
        else:
            rec["fmax_mhz"] = None
        pw = glob.glob(os.path.join(d, "power", "power.rpt"))
        if pw:
            t = open(pw[0]).read()
            rec["power_w"] = float(re.search(r"Total On-Chip Power \(W\)\s*\|\s*([\d.]+)", t).group(1))
        if rec.get("fmax_mhz") and rec.get("power_w"):
            s = rec["cycles_per_round"] / (rec["fmax_mhz"] * 1e6)
            rec["s_per_round"] = s
            rec["j_per_slot_round"] = rec["power_w"] * s / ns
            out[name] = rec
        rows.append((name, rec))
    os.makedirs(os.path.join(ROOT, "results", "novelty"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "novelty", "p2_hw.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(ROOT, "results", "novelty", "p2_hw_all.json"), "w") as f:
        json.dump(dict(rows), f, indent=1)
    K26 = {"LUT": 117120, "DSP": 1248, "BRAM": 288, "URAM": 64}
    print("| Config | Net pass (cycles) | Cycles/round | Clock | Time/round | Power (est.) | J per slot-round | LUT | DSP | BRAM18 | URAM | Source |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, r in rows:
        u = r.get("impl_util") or r["csynth_util"]
        src = "place and route" if r.get("impl_util") else "HLS estimate"
        f = lambda k: f"{u[k]:,} ({u[k] / K26[k]:.0%})"  # noqa: E731
        clk = f"{r['fmax_mhz']} MHz" if r.get("fmax_mhz") else "-"
        tr = f"{r['s_per_round']:.3f} s" if r.get("s_per_round") else "-"
        pw = f"{r['power_w']:.2f} W" if r.get("power_w") else "-"
        jr = f"{r['j_per_slot_round']:.3f} J" if r.get("j_per_slot_round") else "-"
        print(f"| {name} | {r['net_cycles']:,} | {r['cycles_per_round'] / 1e6:.1f} M | {clk} | {tr} | {pw} | {jr} | "
              f"{f('LUT')} | {f('DSP')} | {f('BRAM')} | {f('URAM')} | {src} |")


if __name__ == "__main__":
    main()
