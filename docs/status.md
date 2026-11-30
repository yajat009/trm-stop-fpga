# Status and next steps

**The full write-up as of 2026-11-29 is in `docs/report.md`.** This file keeps the
earlier notes.

Last updated 2026-11-18.

## Done

* Bit-exact integer golden model for requant, matvec, RMSNorm, SiLU-LUT
  SwiGLU, halting head, Sudoku checker and stop unit (`golden/trm_int.py`).
* HLS kernels for each unit (`hls/src`), unit tops in `units_top.cpp`.
* C++ testbench, bit-exact against golden vectors, passing on the Mac and in
  Vitis C-sim on balboa.
* Vitis 2023.1 synthesis on balboa for the K26 part (`xck26-sfvc784-2LV-c`)
  at 200 MHz. See `reports/` and the README table.

* Full network (2026-11-18): float reference, quantizer and int8 golden model
  of the whole TRM loop (`golden/trm_model.py`). The HLS top `trm_top`
  (`hls/src/trm_model.cpp`) has on-chip weights, token- and channel-mixing
  layers, the z/y recursion state machine, the heads, the checker and the
  stop unit. It has four modes: load weights, solve (on-chip stopping),
  first round and next round (host-controlled stopping, for H3).
  `make test-model` matches the golden trace bit for bit, including full
  T = 3, n = 6 rounds.

## Next (in order)

1. **Model and data.** Train (or obtain) the D=256 TRM on Sudoku-Extreme
   and get the float baseline. Then load the checkpoint into
   `FloatTRM` (same parameter names), calibrate on real puzzles, and measure
   int8 vs float accuracy and halting-head quality (H1). Week-2 decision
   point: how many puzzles stop early?
2. **Speed.** At `MV_PE = 32` one engine does about 30 MACs/cycle. A round
   (21 net passes, about 4.0G MACs) would take about 0.7 s at 200 MHz, and
   16 rounds about 11 s. The proposal's 512 to 1024 MACs/cycle needs about
   16 to 32x more: run gate and up in parallel, process several channels
   or positions at once, and pack 2 int8 MACs per DSP.
3. **Weights in URAM.** Check the memory binding in the synthesis report and
   add `BIND_STORAGE` URAM pragmas where needed.
4. **C/RTL co-sim** of `trm_top` on a reduced loop, then the Vivado block
   design for the KR260 (Zynq PS + `trm_top` over AXI).
5. **Board runs** once KR260 access is confirmed.

## Synthesis results (Vitis HLS 2023.1, xck26-sfvc784-2LV-c, 5 ns clock)

| Unit top | Latency (cycles) | DSP | LUT | FF | BRAM | Est. Fmax |
|---|---|---|---|---|---|---|
| `top_matvec` (256 -> 768, 32 MAC/cycle) | 6152 | 17 | 1321 | 466 | 0 | 283 MHz |
| `top_swiglu` (256 -> 768 -> 256) | 19500 | 48 | 8224 | 2746 | 5 | 283 MHz |
| `top_rmsnorm` (N = 256) | 528 | 4 | 1793 | 677 | 1 | 275 MHz |
| `top_rmsnorm_tok` (N = 97) | 210 | 4 | 1762 | 667 | 1 | 275 MHz |
| `top_sudoku_check` | 90 | 0 | 2452 | 561 | 0 | 290 MHz |
| `top_stop_unit` | 0 (combinational) | 0 | 183 | 0 | 0 | 427 MHz |

**Full accelerator `trm_top`** (MV_PE = 32, 2026-11-18): 48 URAM (75%),
158 BRAM (54%), 128 DSP (10%), 53k LUT (45%), 21.5k FF (9%), estimated
Fmax 274 MHz. The worst-case latency of a 16-round solve is 2.53G cycles,
which is 12.6 s at 200 MHz (about 0.79 s per round). All weights sit in
URAM as 256-bit words (32 int8 values per word). The z, y, x and injection
states use most of the BRAM. So the weights fit on chip as the proposal
planned. Speed is what is left: the 0.6 s target for 16 rounds needs about
20x more parallelism. URAM and DSP have room for that, LUTs are the
tighter budget.

Weights are top-level ports in the unit tests, so those use no URAM.
The matvec runs at the ideal `OUT * IN / PE` cycles. SwiGLU is
589,824 MACs in 19,500 cycles (about 30 MACs/cycle at PE = 32). The proposal's
target is 512 to 1024 MACs/cycle, so the full design needs about 16 to 32 of
these engines, or a wider PE, plus gate/up running in parallel (dataflow).
