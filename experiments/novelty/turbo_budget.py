"""Turbo plan, steps 1 and 3 (Claude, 2026-12-03). All FPGA numbers are estimates.

Step 1: free resources on the K26 for the routed P2 builds (impl reports).
Step 3: on-chip weight memory for larger hidden sizes D (2 layers, token-mix
hidden 512 on 97 positions padded to 128, channel-mix hidden 3D), int8 and
int4 weights, against 64 URAM (288 Kb each) + 144 BRAM-36K.
Packing efficiency is calibrated on the routed D = 256 int8 build (pe64 NS1):
it needs all 64 URAMs plus BRAM for 1.54 MB of weights.

    python experiments/novelty/turbo_budget.py
"""
import json

K26 = {"LUT": 117120, "FF": 234240, "DSP": 1248, "BRAM": 288, "URAM": 64}  # BRAM in 18K blocks
URAM_B, BRAM36_B = 64 * 294912 // 8, 144 * 36864 // 8                  # bytes
TOK = 2 * 512 * 128 + 97 * 512                                          # token-mix weights per layer


def weights_bytes(D, bits):
    return 2 * (TOK + 9 * D * D) * bits / 8


def main():
    hw = json.load(open("results/novelty/p2_hw.json"))
    print("Step 1: routed builds, use of the K26 (estimates)")
    print("| Build | s/round | LUT | FF | DSP | BRAM18 | URAM | runs out first |")
    print("|---|---|---|---|---|---|---|---|")
    for k in ("pe64_ns1", "pe64_ns2", "pe64_ns4_uram_w4", "pe32_ns8_uram_w4"):
        u = hw[k]["impl_util"]
        f = {r: u[r] / K26[r] for r in K26}
        print(f"| {k} | {hw[k]['s_per_round']:.3f} | " + " | ".join(f"{f[r]:.0%}" for r in K26) +
              f" | {max(f, key=f.get)} |")
    print("| pe32_ns1_pp8 (as coded) | ~0.111 (csynth) | 185% (csynth) | - | 68% (csynth) | 102% (csynth) | - | "
          "LUT: placement failed |")
    w256 = weights_bytes(256, 8)
    # routed D=256 int8 build uses 64 URAM + about (167 - 2*NS*state) BRAM18; use URAM+half the BRAM as its footprint
    eff = w256 / (URAM_B + 0.5 * BRAM36_B)
    cap = eff * (URAM_B + BRAM36_B)
    print(f"\nStep 3: raw on-chip memory {(URAM_B + BRAM36_B) / 1e6:.2f} MB (URAM {URAM_B / 1e6:.2f} + BRAM "
          f"{BRAM36_B / 1e6:.2f}); packing efficiency of the D=256 build about {eff:.0%}, "
          f"so usable for weights about {cap / 1e6:.2f} MB (estimate)")
    print("| D | int8 weights | int4 weights | state per slot (y, z int16) | int8 fits? | int4 fits? | train cost vs D=256 |")
    print("|---|---|---|---|---|---|---|")
    for D in (256, 320, 384, 512):
        w8, w4 = weights_bytes(D, 8), weights_bytes(D, 4)
        st = 2 * 97 * D * 2
        fit = lambda w: "yes" if w + st <= 0.9 * cap else ("tight" if w + st <= cap else "no")  # noqa: E731
        cost = (TOK + 9 * D * D) / (TOK + 9 * 256 * 256)
        print(f"| {D} | {w8 / 1e6:.2f} MB | {w4 / 1e6:.2f} MB | {st / 1e3:.0f} KB | {fit(w8)} | {fit(w4)} | "
              f"{cost:.1f}x (~{20 * cost:.0f} A100-hours for the extA recipe) |")


if __name__ == "__main__":
    main()
