"""Bit-exact integer reference for the TRM accelerator datapath.

Every function here defines the arithmetic that the HLS kernels in hls/src
must reproduce exactly. Use Python ints (or int64 numpy) only, never floats,
except where a table is *built* (rsqrt LUT, SiLU LUT); the tables themselves
are integer data shared with the hardware.

See docs/numerics.md for the formats.
"""
from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------------------
# Saturation and requantization
# ---------------------------------------------------------------------------

def sat(v: int, bits: int) -> int:
    hi = (1 << (bits - 1)) - 1
    lo = -(1 << (bits - 1))
    return hi if v > hi else lo if v < lo else v


def rshift_round(v: int, s: int) -> int:
    """Round-half-up arithmetic right shift. s >= 1."""
    assert s >= 1
    return (v + (1 << (s - 1))) >> s


def requant(acc: int, m: int, s: int, bits: int) -> int:
    """out = sat((acc * m + 2^(s-1)) >> s). m is a positive int32 multiplier."""
    return sat(rshift_round(int(acc) * int(m), s), bits)


# ---------------------------------------------------------------------------
# Matrix-vector product (int8 x int8 -> int32)
# ---------------------------------------------------------------------------

def matvec(W: np.ndarray, x: np.ndarray) -> np.ndarray:
    """W: [OUT, IN] int8, x: [IN] int8 -> [OUT] int32 (exact)."""
    acc = W.astype(np.int64) @ x.astype(np.int64)
    assert np.all(np.abs(acc) < 2**31)
    return acc


# ---------------------------------------------------------------------------
# RMSNorm with a 768-entry rsqrt LUT
# ---------------------------------------------------------------------------
RSQRT_BITS = 10          # mantissa index width: m in [256, 1024)
RSQRT_ENTRIES = 768
RSQRT_FRAC = 15          # LUT value = round(2^15 / sqrt(m / 256)) at bin centre


def rsqrt_lut() -> list[int]:
    lut = []
    for i in range(RSQRT_ENTRIES):
        m = (i + 256 + 0.5) / 256.0
        lut.append(int(math.floor((1 << RSQRT_FRAC) / math.sqrt(m) + 0.5)))
    return lut


_RSQRT = rsqrt_lut()


def rmsnorm(x: np.ndarray, g: np.ndarray, gshift: int) -> np.ndarray:
    """x: [D] int16 (D a power of two), g: [D] int16 per-channel gain.

    out[j] = sat16(round(x[j] * LUT[idx] * g[j] / 2^(15 + gshift + k/2 - log2(D)/2)))
    where ss = sum(x^2), k = floor(log2(ss)) rounded down to even, and idx
    selects ss / 2^k (in [1, 4)) with 10-bit resolution. Using the full sum
    (not sum >> log2 D) keeps precision for small inputs; log2(D) must be even.
    Real meaning: out = x / rms(x) * (g / 2^gshift).
    """
    D = x.shape[0]
    logd = D.bit_length() - 1
    assert 1 << logd == D and logd % 2 == 0
    mean = int(np.sum(x.astype(np.int64) ** 2))  # sum of squares
    if mean == 0:
        return np.zeros(D, dtype=np.int64)
    e = mean.bit_length() - 1
    k = e & ~1
    m = (mean >> (k - 8)) if k >= 8 else (mean << (8 - k))
    idx = m - 256
    assert 0 <= idx < RSQRT_ENTRIES
    r = _RSQRT[idx]
    sh = RSQRT_FRAC + gshift + (k >> 1) - (logd >> 1)
    return np.array([sat(rshift_round(int(x[j]) * r * int(g[j]), sh), 16)
                     for j in range(D)], dtype=np.int64)


# ---------------------------------------------------------------------------
# SiLU LUT and SwiGLU
# ---------------------------------------------------------------------------

def silu_lut(s_in: float, s_out: float) -> list[int]:
    """256-entry int8 table: LUT[q + 128] = round(silu(q * s_in) / s_out)."""
    out = []
    for q in range(-128, 128):
        v = q * s_in
        y = v / (1.0 + math.exp(-v))
        out.append(sat(int(math.floor(y / s_out + 0.5)), 8))
    return out


def swiglu(x, Wg, Wu, Wd, lut, q):
    """x int8 [IN]; Wg, Wu int8 [HID, IN]; Wd int8 [IN, HID].

    q: dict with mg, sg, mu, su, mh, sh, md, sd (multipliers and shifts).
    gate/up -> int8, h = requant8(silu_lut[gate] * up), out = requant16(Wd h).
    """
    gate = matvec(Wg, x)
    up = matvec(Wu, x)
    gq = [requant(a, q["mg"], q["sg"], 8) for a in gate]
    uq = [requant(a, q["mu"], q["su"], 8) for a in up]
    h = np.array([requant(lut[g + 128] * u, q["mh"], q["sh"], 8)
                  for g, u in zip(gq, uq)], dtype=np.int64)
    down = matvec(Wd, h)
    return np.array([requant(a, q["md"], q["sd"], 16) for a in down], dtype=np.int64)


# ---------------------------------------------------------------------------
# Output heads, Sudoku checker, stop unit
# ---------------------------------------------------------------------------

def argmax_first(v) -> int:
    best, bi = v[0], 0
    for i in range(1, len(v)):
        if v[i] > best:
            best, bi = v[i], i
    return bi


def halt_logit(z0, wq, bias) -> int:
    return int(np.dot(np.asarray(z0, dtype=np.int64), np.asarray(wq, dtype=np.int64))) + int(bias)


def sudoku_check(grid, clues) -> bool:
    """grid, clues: 81 digits (0 = empty). True iff grid is a full valid
    solution that agrees with every clue."""
    rows = [0] * 9
    cols = [0] * 9
    boxes = [0] * 9
    ok = True
    for i in range(81):
        d = int(grid[i])
        r, c = divmod(i, 9)
        b = (r // 3) * 3 + c // 3
        if d < 1 or d > 9:
            ok = False
            continue
        bit = 1 << (d - 1)
        rows[r] |= bit
        cols[c] |= bit
        boxes[b] |= bit
        if clues[i] != 0 and clues[i] != d:
            ok = False
    return ok and all(m == 0x1FF for m in rows + cols + boxes)


RULE_FULL, RULE_FIXED, RULE_HALT, RULE_STABLE, RULE_CHECK = range(5)
N_SUP = 16


def stop_decide(cfg: dict, rnd: int, q_halt: int, same_as_prev: bool,
                check_ok: bool, stable_cnt: int) -> tuple[bool, int]:
    """One stop-unit step after round `rnd` (1-based). Returns (stop, new_cnt)."""
    cnt = min(stable_cnt + 1, 31) if same_as_prev else 0
    rule = cfg["rule"]
    if rule == RULE_FIXED:
        stop = rnd >= cfg["k"]
    elif rule == RULE_HALT:
        stop = q_halt > cfg["thresh"]
    elif rule == RULE_STABLE:
        stop = cnt >= cfg["stable_n"]
    elif rule == RULE_CHECK:
        stop = check_ok
    else:
        stop = False
    return (stop or rnd >= N_SUP), cnt
