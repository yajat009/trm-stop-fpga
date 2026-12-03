"""Cycle and DSP model of the multi-slot, multi-position engine (novelty N4).

Claude, 2026-12-03. The engine is hls/src/trm_multi.cpp with -DTRM_PP=PP:
each weight word feeds NL = NS x PP lanes (NS slots, PP positions or
channels per slot). The model adds the loop trip counts of one network pass
and the fixed loop overheads read from the PP = 1 csynth reports
(reports/trm_multi_pe{32,64}_ns{1,2}); it reproduces their net latency to
within 0.1% (checked below). Lanes are unrolled, so a loop takes the same
cycles for any NL; PP only divides the number of loop iterations.

All results are ESTIMATES. They are not synthesis results: HLS may add
pipeline depth at large NL, and the clock may drop.

DSP model (from the same reports): HLS packs two int8 MACs that share a
weight into one DSP48E2, and makes one MAC array per matvec call site (four
sites: token gate/up, token down, channel gate/up, channel down). Other
per-lane arithmetic (requant, SwiGLU product, RMSNorm) costs about 46 DSPs
per lane. "shared" is the planned variant with one MAC array and one set of
element-wise units for all call sites.

    python experiments/novelty/n4_cycle_model.py
"""
import json
import math
import os

D, L, ML_PAD, TOK_HID, CH_HID, PUZ = 256, 97, 128, 512, 768, 16
NETS = 21           # 3 x (6 + 1) network passes per round
HEADS = 301169      # cycles of heads() per slot (finish loop / NS, csynth)
K26_DSP = 1248
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def mv(IN, OUT, PE):
    return OUT * IN // PE + 7


def swiglu(IN, OUT, HID, PE):
    return 2 * mv(IN, HID, PE) + (HID + 9) + mv(HID, OUT, PE) + (OUT + 5) + 9


def rms(N):
    return 2 * (N + 5) + 7


def iter_tok(PE):
    return (ML_PAD + 5) + swiglu(ML_PAD, L, TOK_HID, PE) + (L + 4) + rms(L) + (L + 2) + 10


def iter_ch(PE):
    return (D + 5) + swiglu(D, D, CH_HID, PE) + (D + 4) + rms(D) + (D + 2) + 10


def net(PE, PP, add_pp=False):
    add = (L * D // (PP if add_pp else 1)) + 5
    tok = (D // PP) * iter_tok(PE) + 1
    ch = math.ceil(L / PP) * iter_ch(PE) + 1
    return add + 2 * (tok + ch) + 2


def round_cycles(PE, NS, PP, add_pp=False):
    return NETS * net(PE, PP, add_pp) + NS * HEADS + NS * 100


def dsp(PE, NS, PP, shared=False):
    NL = NS * PP
    return (1 if shared else 4) * NL * PE // 2 + (23 if shared else 46) * NL


def macs_per_round():
    tok = D * (2 * TOK_HID * ML_PAD + L * TOK_HID)
    ch = L * 3 * CH_HID * D
    return NETS * 2 * (tok + ch)


def main():
    # calibration: PP = 1 against csynth net latency
    hw = json.load(open(os.path.join(ROOT, "results/novelty/p2_hw.json")))
    print("Calibration (PP = 1): model net cycles vs csynth")
    for k in ("pe32_ns1", "pe64_ns1", "pe64_ns2"):
        pe = hw[k]["pe"]
        m, r = net(pe, 1), hw[k]["net_cycles"]
        print(f"  {k}: model {m:,} csynth {r:,} ({(m - r) / r:+.2%})")
    print(f"MACs per round (one slot): {macs_per_round() / 1e9:.2f} G")
    rows = []
    for PE, NS, PP in [(32, 1, 1), (64, 1, 1), (32, 1, 4), (32, 1, 8), (64, 1, 4), (64, 1, 8), (64, 1, 16),
                       (32, 2, 8), (64, 2, 8), (64, 1, 32)]:
        for add_pp in (False, True):
            c = round_cycles(PE, NS, PP, add_pp)
            rows.append({"pe": PE, "ns": NS, "pp": PP, "add_vectorized": add_pp, "cycles_per_round": c,
                         "ms_per_round_200mhz": c / 200e3, "ms_per_round_150mhz": c / 150e3,
                         "mac_util": macs_per_round() * NS / (c * NS * PP * PE),
                         "dsp_per_site": dsp(PE, NS, PP), "dsp_shared": dsp(PE, NS, PP, True)})
    print("\n| PE | NS | PP | add loop xPP | cycles/round | ms @200 MHz | ms @150 MHz | MAC use | DSP (as coded) | DSP (shared array) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['pe']} | {r['ns']} | {r['pp']} | {'yes' if r['add_vectorized'] else 'no'} | {r['cycles_per_round'] / 1e6:.2f} M | "
              f"{r['ms_per_round_200mhz']:.0f} | {r['ms_per_round_150mhz']:.0f} | {r['mac_util']:.0%} | "
              f"{r['dsp_per_site']}{' (over)' if r['dsp_per_site'] > K26_DSP else ''} | "
              f"{r['dsp_shared']}{' (over)' if r['dsp_shared'] > K26_DSP else ''} |")
    floor = macs_per_round() / (K26_DSP * 2) / 200e3
    print(f"\nFloor: all {K26_DSP} DSPs as packed MACs (2 per DSP), 100% use, 200 MHz: {floor:.1f} ms per round")
    os.makedirs(os.path.join(ROOT, "results/novelty"), exist_ok=True)
    json.dump({"rows": rows, "macs_per_round": macs_per_round(), "floor_ms": floor},
              open(os.path.join(ROOT, "results/novelty/n4_cycle_model.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
