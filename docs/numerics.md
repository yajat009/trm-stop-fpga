# Integer datapath spec

The hardware must match `golden/trm_int.py` bit for bit. This file is the
contract between the two; change both together, and regenerate vectors.

## Formats

| Quantity | Type | Notes |
|---|---|---|
| Weights | int8 | per-output-channel scale, folded into the requant multiplier |
| Matmul inputs | int8 | |
| Accumulators | int32 | `W x`, exact (asserted < 2^31 in the golden model) |
| States `z`, `y`, residual | int16 | |
| Requant multiplier `m` | int32, > 0 | |
| Requant shift `s` | 1..63 | |

## Requantization

`requant(acc, m, s, bits) = sat_bits((acc * m + 2^(s-1)) >> s)`
in 64-bit arithmetic, `>>` arithmetic (floor), round half up. Real scale is
`m / 2^s`.

## Matrix-vector engine

`y[o] = sum_i W[o][i] * x[i]`, int8 x int8 into int32. `PE` MACs per cycle
(`MV_PE` in `trm_config.h`, now 32). One flattened pipeline over
(row, chunk), so a 256x768 matvec takes 6144 + 8 cycles.

## RMSNorm (no epsilon)

For `x[D]` int16, with `D` a power of two and `log2 D` even:

1. `ss = sum x[j]^2` (int64)
2. if `ss == 0`, output zeros
3. `e = floor(log2 ss)`, `k = e` rounded down to even
4. `m = ss >> (k-8)` (or `<< (8-k)`), so `m` is in `[256, 1024)`
5. `r = RSQRT_LUT[m - 256]`, where `LUT[i] = floor(2^15 / sqrt((i + 256.5)/256) + 0.5)`
6. `out[j] = sat16((x[j] * r * g[j] + rnd) >> (15 + gshift + k/2 - log2(D)/2))`

Meaning: `out = x / rms(x) * g / 2^gshift`. Max error vs float is about
0.0016 in normalized units (tested across input magnitudes 1 to 32767).
`g` is a per-channel int16 gain (TRM's norm has no learned weight, so in
practice `g` is one constant that sets the output scale).

## SwiGLU

```
gate = requant8(Wg x, mg, sg)        up = requant8(Wu x, mu, su)
h    = requant8(SILU_LUT[gate + 128] * up, mh, sh)
out  = requant16(Wd h, md, sd)
```

`SILU_LUT[q + 128] = sat8(round(silu(q * s_gate) / s_silu))`, built offline
from the calibrated scales and loaded as data. Channel mixing is this block
with `IN = 256, HID = 768`; token mixing is the same block along the
sequence axis with `IN = 97, HID = 512` (not written yet; 97 is not a
multiple of the PE width, so it needs padding to 128 or a different PE).

## Halting head, answer, checker

* `q_halt = bias + sum_j wq[j] * z0[j]` (int32)
* Answer per cell: argmax of the 11 logits, first index wins on ties.
  Token `t` maps to digit `t - 1` (token 1 = blank, digit 0).
* Sudoku checker: every cell 1..9, 27 nine-bit masks all `0x1FF`, and every
  clue matches.

## Stop unit

After round `r` (1-based):

| rule | id | stop when |
|---|---|---|
| full budget | 0 | `r >= 16` only |
| fixed budget | 1 | `r >= k` |
| halting head | 2 | `q_halt > thresh` |
| answer stability | 3 | answer unchanged for `stable_n` consecutive rounds |
| exact checker | 4 | checker passes |

Every rule also stops at `r >= N_SUP = 16`. The stability counter resets
to 0 on any change and saturates at 31.
