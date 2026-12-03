"""Cycle model of the weight-stationary engine (branch larger, TRM_WS; L1 + L2
prefetch). Trip counts of hls/src/trm_multi.cpp mix_ws / ws_tile plus a fixed
overhead per pipelined loop (OVH cycles, like the P2 csynth reports: 2-9).
Estimates until csynth reports are in. Claude, 2026-12-03.

    python experiments/novelty/ws_cycle_model.py
"""
import math

L, D, ML_PAD, TH, CH, NETS, HEADS, ADD = 97, 256, 128, 512, 768, 21, 301169, 24837
OVH = 8


def block(T, tok, pf, E=None):
    E = E or T
    N = D if tok else L
    XW, HW = (ML_PAD if tok else D) // T, (TH if tok else CH) // T
    OUT = L if tok else D
    HO, OT = HW, math.ceil(OUT / T)

    def tile(nw):  # one ws_tile call
        return (T + OVH) + nw * (N + OVH) if pf else nw * (T + N + 2 * OVH)
    mm = 2 * HO * tile(XW) + OT * tile(HW)
    epi = HO * (N * (T // E) + OVH) + OT * (N * (T // E) + OVH)
    if tok:
        io = (ML_PAD // T) * (D // T) * 2 * (T + OVH) + (D // T) * math.ceil(L / T) * 2 * (T + OVH)
    else:
        io = L * (D // T + OVH) + L * (D // T + OVH)
    return mm, epi, io


def main():
    print("| T | MACs | prefetch | epilogue lanes | cycles per round | ms @200 MHz | ms @150 MHz | matmul share | x faster than P2 pe64 (0.457 s) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for T, pf, E in ((16, False, 16), (16, True, 16), (32, False, 32), (32, True, 32), (32, True, 8), (32, True, 4)):
        if True:
            parts = [block(T, tok, pf, E) for tok in (True, False)]
            layer = sum(sum(p) for p in parts)
            mm = sum(p[0] for p in parts)
            rnd = NETS * (ADD + 2 * layer) + HEADS
            print(f"| {T} | {T * T} | {'yes' if pf else 'no'} | {E} | {rnd / 1e6:.2f} M | {rnd / 200e3:.0f} | {rnd / 150e3:.0f} | "
                  f"{mm / layer:.0%} | {0.457 / (rnd / 200e6):.1f}x |")


if __name__ == "__main__":
    main()
