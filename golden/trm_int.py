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


RMS_G_BITS = 24          # gain is a signed 24-bit scalar


def rmsnorm(x: np.ndarray, g: int, gshift: int) -> np.ndarray:
    """RMSNorm of one vector x: [N] int16 (any N), scalar gain g.

    ss = sum(x^2); k = floor(log2 ss) rounded down to even; m = ss scaled
    into [256, 1024); r = RSQRT_LUT[m - 256] ~ 2^15 * 2^(k/2) / sqrt(ss).
    out[j] = sat16((x[j] * r * g + rnd) >> (15 + gshift + k/2)).
    Real meaning: g = sqrt(N) / s_out * 2^gshift, so out = x / rms(x) / s_out.
    No epsilon; ss == 0 gives zeros.
    """
    return rmsnorm_v(np.asarray(x, dtype=np.int64)[None, :], g, gshift)[0]


def rmsnorm_v(X: np.ndarray, g: int, gshift: int) -> np.ndarray:
    """Vectorized rmsnorm over the last axis of int X. Bit-identical to rmsnorm."""
    X = np.asarray(X, dtype=np.int64)
    ss = np.sum(X * X, axis=-1)
    assert np.all(ss < 2**53)
    out = np.zeros_like(X)
    nz = ss > 0
    if not np.any(nz):
        return out
    _, ex = np.frexp(ss[nz].astype(np.float64))       # exact: ss < 2^53
    e = ex.astype(np.int64) - 1
    k = e & ~1
    m = np.where(k >= 8, ss[nz] >> np.maximum(k - 8, 0), ss[nz] << np.maximum(8 - k, 0))
    idx = m - 256
    assert np.all((idx >= 0) & (idx < RSQRT_ENTRIES))
    r = np.asarray(_RSQRT, dtype=np.int64)[idx]
    sh = RSQRT_FRAC + gshift + (k >> 1)
    p = X[nz] * (r * int(g))[:, None]
    assert np.all(np.abs(p) < 2**62)
    v = (p + (np.int64(1) << (sh - 1))[:, None]) >> sh[:, None]
    out[nz] = np.clip(v, -32768, 32767)
    return out


def requant_v(acc, m, s: int, bits: int) -> np.ndarray:
    """Vectorized requant; m may be a scalar or broadcast array (per channel)."""
    acc = np.asarray(acc, dtype=np.int64)
    m = np.asarray(m, dtype=np.int64)
    p = acc * m
    assert np.all(np.abs(p) < 2**62)
    v = (p + (np.int64(1) << (s - 1))) >> s
    hi = (1 << (bits - 1)) - 1
    return np.clip(v, -hi - 1, hi)


def rshift_round_v(v, s: int) -> np.ndarray:
    """Round-half-up arithmetic shift; s == 0 is the identity."""
    v = np.asarray(v, dtype=np.int64)
    return v if s == 0 else (v + (np.int64(1) << (s - 1))) >> s


def sat_v(v, bits: int) -> np.ndarray:
    hi = (1 << (bits - 1)) - 1
    return np.clip(np.asarray(v, dtype=np.int64), -hi - 1, hi)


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
    """x int8 [IN]; Wg, Wu int8 [HID, IN]; Wd int8 [OUT, HID].

    q: mg[HID], mu[HID] and md[OUT] per-channel multipliers (or scalars),
    mh scalar, and shifts sg, su, sh, sd.
      gate = requant8(Wg x, mg, sg)   up = requant8(Wu x, mu, su)
      h    = requant8(LUT[gate + 128] * up, mh, sh)
      out  = requant16(Wd h, md, sd)
    Accepts a batch: x may be [B, IN].
    """
    x = np.asarray(x, dtype=np.int64)
    gate = requant_v(x @ np.asarray(Wg, np.int64).T, q["mg"], q["sg"], 8)
    up = requant_v(x @ np.asarray(Wu, np.int64).T, q["mu"], q["su"], 8)
    s = np.asarray(lut, dtype=np.int64)[gate + 128] * up
    h = requant_v(s, q["mh"], q["sh"], 8)
    down = h @ np.asarray(Wd, np.int64).T
    assert np.all(np.abs(down) < 2**31)
    return requant_v(down, q["md"], q["sd"], 16)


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
                check_ok: bool, stable_cnt: int, n_sup: int = N_SUP) -> tuple[bool, int]:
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
    return (stop or rnd >= n_sup), cnt


def sudoku_violations(grid) -> int:
    """Number of the 27 rows, columns and boxes that do not hold all nine digits
    1..9 (blanks count as missing). Novelty study P3: the give-up signal."""
    masks = [0] * 27
    for i in range(81):
        d = int(grid[i])
        r, c = divmod(i, 9)
        if 1 <= d <= 9:
            bit = 1 << (d - 1)
            masks[r] |= bit
            masks[9 + c] |= bit
            masks[18 + (r // 3) * 3 + c // 3] |= bit
    return sum(m != 0x1FF for m in masks)
