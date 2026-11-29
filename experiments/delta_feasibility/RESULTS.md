# Delta-engine feasibility: results

Vitis HLS 2026.1 on balboa, part xck26-sfvc784-2LV-c, 5 ns clock target
(200 MHz), run on 2026-11-26.

## Does a skip-unchanged kernel synthesize? Yes.

One 256 -> 768 layer (the channel-mix gate/up shape). The delta kernel
includes its encoder, its last-sent buffer and its 768 output accumulators.

| Design | MACs/cycle | Cycles, all inputs changed | Cycles per changed input | DSP | LUT | FF | BRAM | Est. Fmax |
|---|---|---|---|---|---|---|---|---|
| Dense `top_matvec` | 32 | 6152 | - | 17 | 1321 | 448 | 0 | 297 MHz |
| Delta `top_delta_pe32` | 32 | 6702 | 24 | 32 | 3823 | 2793 | 3 | 283 MHz |
| Delta `top_delta_pe64` | 64 | 3618 | 12 | 64 | 6287 | 5033 | 3 | 283 MHz |

* Time: the delta kernel costs about `259 + 24 * n_changed + 24` cycles
  at PE = 32, where 259 cycles is the encoder pass over 256 inputs. It is
  faster than the dense kernel when fewer than about 95% of the inputs
  change. Its time scales with the change rate.
* Area: about 2 times the DSPs (the 9-bit deltas stop the tool from packing
  two 8-bit MACs into one DSP) and about 3 times the LUTs (the 768 int32
  accumulators are split into 32 banks). The clock is about 5% lower.
  The weights are stored transposed, at the same size.
* Correctness: in C-sim, threshold 0 gives exactly the dense result. With a
  threshold, the accumulators always equal `W * last_sent` (tb_delta.cpp,
  Mac, balboa g++ and Vitis C-sim).

## How many inputs change per loop?

See the section below (filled in from `analyze_proxy.py`).
