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

For `x[N]` int16 (any `N`: 256 for channel mixing, 97 for token mixing) and a
scalar gain `g` (signed 24-bit):

1. `ss = sum x[j]^2` (int64)
2. if `ss == 0`, output zeros
3. `e = floor(log2 ss)`, `k = e` rounded down to even
4. `m = ss >> (k-8)` (or `<< (8-k)`), so `m` is in `[256, 1024)`
5. `r = RSQRT_LUT[m - 256]`, where `LUT[i] = floor(2^15 / sqrt((i + 256.5)/256) + 0.5)`
6. `out[j] = sat16((x[j] * r * g + rnd) >> (15 + gshift + k/2))`

The gain is `g = round(sqrt(N) / s_out * 2^gshift)`, so `out = x / rms(x)` at
output scale `s_out` (the state scale, 2^-10). The max error vs float is about
0.002 in normalized units, tested for N = 97 and 256 and input magnitudes
from 1 to 32767. TRM's norm has no learned weight, so one scalar is enough.

## SwiGLU

```
gate = requant8(Wg x, mg[o], sg)     up = requant8(Wu x, mu[o], su)
h    = requant8(SILU_LUT[gate + 128] * up, mh, sh)
out  = requant16(Wd h, md[o], sd)
```

Weights are int8 with one scale per output row. Those scales are folded into
the per-channel multipliers `mg[]`, `mu[]` and `md[]`, and each matrix has
one shared shift. `SILU_LUT[q + 128] = sat8(round(silu(q * s_gate) / s_silu))`
is built offline. `h = silu(gate) * up` is heavy-tailed, so its scale comes
from the 99.9th percentile, not the max (see "Quantization" below).

Token mixing is the same block applied along the sequence axis. Its input
is padded from 97 to 128 positions with zeros, and the padded weight columns
are zero, so `IN = 128, HID = 512, OUT = 97`. Channel mixing has
`IN = OUT = 256, HID = 768`.

## Layer and network

```
sub-block(h, f, axis):                       # h int16 [97][256] at s_state = 2^-10
    a = requant8(h, m_in, s_in)              # per-tensor int8 input
    r = sat16(rshift_round(h, rsh) + f(a))   # residual formed at s_state * 2^rsh
    h = RMSNorm_axis(r)                      # back at s_state (RMSNorm ignores scale)
layer(h) = sub-block(sub-block(h, tok, positions), ch, channels)
net(h, inj) = layer_2(layer_1(sat16(h + inj)))
round: T times { inj = sat16(y + x); n times z = net(z, inj); y = net(y, z) }
```

`rsh` is calibrated per sub-block (`rshift_round` with `rsh = 0` is the
identity). It keeps the residual sum inside int16 when the MLP branch is
large.

## Quantization (golden/trm_model.py)

* The float model runs on calibration puzzles and records the max |value|
  of every matmul input, gate, up, `h` and residual sum.
* Activation scales are `max / 127`, except `h`, which uses the 99.9th
  percentile. On random weights this raised cell-argmax agreement with float
  from 0.56 to 0.75. Random recurrent nets amplify any noise, so the real
  check (H1) needs trained weights. If `h` turns out too lossy, the
  fallback is to keep `h` in int16 for the down projection (16x8 MACs).
* `quant_mult(ratio)` turns a real ratio (or a per-channel array of them)
  into `m * 2^-s` with `m < 2^31` and one shared `s`.
* LM head: one shared scale for all 11 rows, so the argmax compares like
  with like. Halting head: `q = wq . requant8(y[0]) + b`, and the real value
  is `q * q_scale`.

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
