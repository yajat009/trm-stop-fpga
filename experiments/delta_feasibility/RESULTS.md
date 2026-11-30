# Delta-engine feasibility: results

Vitis HLS 2026.1 on balboa, part xck26-sfvc784-2LV-c, 5 ns clock target
(200 MHz), run on 2026-11-26.

## Does a skip-unchanged kernel synthesize? Yes.

One 256 -> 768 layer (the channel-mix gate/up shape). The delta kernel
includes its encoder, its last-sent buffer and its 768 output accumulators.
"Cycles" for the delta kernel is the worst case, when every input changed.

| Design | MACs/cycle | Cycles (worst case) | Cycles per changed input | DSP | LUT | FF | BRAM | Est. Fmax |
|---|---|---|---|---|---|---|---|---|
| Dense, PE 32 (`top_matvec`) | 32 | 6152 | - | 17 | 1321 | 448 | 0 | 297 MHz |
| Dense, PE 64 | 64 | 3080 | - | 33 | 3310 | 2867 | 0 | 296 MHz |
| Dense, PE 128 | 128 | 1544 | - | 65 | 6388 | 5440 | 0 | 306 MHz |
| Delta, PE 32 | 32 | 6702 | 24 | 32 | 3815 | 2793 | 3 | 283 MHz |
| Delta, PE 64 | 64 | 3618 | 12 | 64 | 6279 | 5033 | 3 | 283 MHz |
| Delta, PE 128 | 128 | 2076 | 6 | 128 | 11207 | 9385 | 3 | 283 MHz |

* The delta kernel takes about `259 + (768 / PE) * n_changed + 768 / PE`
  cycles. The 259 cycles are the encoder pass over the 256 inputs.
* **Same-area comparison.** Delta at PE 32 uses about the same DSPs and LUTs
  as dense at PE 64 (32 vs 33 DSP, 3815 vs 3310 LUT). Delta PE 32 is faster
  than dense PE 64 only when fewer than about 45% of the MACs are still
  needed: (3080 - 290) / 6144 = 45%. Delta PE 64 against dense PE 128 gives
  the same break-even point.
* The delta kernel uses about 2 times the DSPs of a dense kernel with the
  same PE. The 9-bit deltas stop the tool from packing two 8-bit MACs into
  one DSP. It uses about 2 to 3 times the LUTs, because the int32 output
  accumulators are split into PE banks. Its clock is about 5% to 8% lower.
* Correctness: in C-sim and Vitis C-sim, threshold 0 gives exactly the
  dense result. With a threshold, the accumulators always equal
  `W * last_sent` (`tb_delta.cpp`).

## How much work does the delta engine skip? (`analyze_proxy.py`)

The model is a stand-in trained on easy Sudoku (about half the cells given),
not the real TRM on Sudoku-Extreme. It has the same structure: D = 256, two
mlp_t layers, T = 3, n = 6. Test set: 60 puzzles, 8 rounds (168 passes).

| Threshold (int8 steps) | MACs still done | ... until the first correct round | Accuracy after 8 rounds | Late rounds (5 to 8) |
|---|---|---|---|---|
| 0 (exact, same output as dense) | 46.5% | 49.0% | 42% (float: 42%) | 43% per round |
| 1 | 9.8% | 13.2% | 37% | 3% to 4% per round |
| 2 | 5.5% | 7.7% | 40% | about 1% per round |
| 3 | 4.1% | 4.9% | 22% | about 0% per round |

* At threshold 0 the delta engine is exact and skips 53% of the MACs. Its
  saving is about the same as the break-even point for the same chip area
  (45% to 46.5%), so it is only a small win for the area.
* At threshold 2 it skips about 94% of the MACs and loses about 2 points of
  accuracy (40% vs 42%, on 60 puzzles; the difference is 1 puzzle). That is
  roughly 4 to 5 times faster than a dense engine of the same area, if the
  per-input cost and the encoder are the only overheads.
* At threshold 3 the accuracy collapses (22%).
* The channel-mix input (after RMSNorm) changes the most: 65% to 81% of
  inputs change even at threshold 0. The SwiGLU hidden values `h` change
  the least (18% to 38%). RMSNorm rescales every channel, which was a risk
  listed in the plan, and the data confirm it.
* Most of the saving comes after round 2. The skip rate before the first
  correct round (49.0% of the work done) is close to the overall rate
  (46.5%), so early stopping and delta skipping do not cancel each other.

Caveats: a stand-in model on easy puzzles, small test sets (60 puzzles),
and accuracy only 42%. The real kill test needs the trained D = 256 TRM on
Sudoku-Extreme.
