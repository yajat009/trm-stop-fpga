"""L3 (TeLLMe FPGA'26 slides p19-22, URAM-aware weight buffer management):
URAM blocks needed for the SwiGLU weights, per array (what HLS does now: one
memory per matrix and layer) against packed (all matrices of the same word
width concatenated in one address space, as TeLLMe's address mapping).
A URAM is 72 bits x 4096 words; a word of W int-b weights is W*b bits.
Claude, 2026-12-03. Estimates (no place and route).

    python experiments/novelty/l3_uram_pack.py
"""
import math

L, ML_PAD, TH = 97, 128, 512


def mats(D):
    CH = 3 * D
    return [(TH, ML_PAD), (TH, ML_PAD), (L, TH), (CH, D), (CH, D), (D, CH)]  # rows, cols per layer


def urams(D, W, bits, layers=2):
    width = math.ceil(W * bits / 72)
    per = sum(width * math.ceil(r * c / W / 4096) for r, c in mats(D)) * layers
    packed = width * math.ceil(sum(r * c / W for r, c in mats(D)) * layers / 4096)
    raw = sum(r * c for r, c in mats(D)) * layers * bits / 294912
    return per, packed, raw


print("| D | word (weights x bits) | URAM per matrix (now) | URAM packed (L3) | ideal | fits 64? |")
print("|---|---|---|---|---|---|")
for D in (256, 320, 384, 512):
    for W, b in ((32, 8), (64, 8), (128, 8), (32, 4), (64, 4), (128, 4), (32, 2), (64, 2)):
        if D % W and 3 * D % W:
            continue
        per, packed, raw = urams(D, W, b)
        print(f"| {D} | {W} x int{b} ({W * b} bits) | {per} | {packed} | {raw:.1f} | {'yes' if packed <= 64 else 'no'} |")
