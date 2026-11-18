# Status and next steps

Last updated 2026-11-17.

## Done

* Bit-exact integer golden model for requant, matvec, RMSNorm, SiLU-LUT
  SwiGLU, halting head, Sudoku checker and stop unit (`golden/trm_int.py`).
* HLS kernels for each unit (`hls/src`), unit tops in `units_top.cpp`.
* C++ testbench, bit-exact against golden vectors, passing on the Mac and in
  Vitis C-sim on balboa.
* Vitis 2023.1 synthesis on balboa for the K26 part (`xck26-sfvc784-2LV-c`)
  at 200 MHz. See `reports/` and the README table.

## Next (in order)

1. **Model and data.** Train (or obtain) the D=256 TRM on Sudoku-Extreme,
   float baseline, then post-training int8 calibration that emits the
   multipliers/shifts and SiLU tables used here. Week-2 decision point:
   how many puzzles stop early?
2. **Full network in the golden model.** Embedding, token-mixing SwiGLU
   (97 -> 512 -> 97, padded), channel-mixing SwiGLU, residual + RMSNorm,
   2 layers, the z/y recursion (`T=3`, `n=6`), output and halting heads.
   Compare int8 against float on real weights (H1).
3. **Full network in HLS.** Weight ROMs in URAM, loop state machine over
   `N_SUP, T, n`, stop unit wired in, AXI-Lite control (rule, k, threshold)
   and host-controlled single-round mode.
4. **C/RTL co-sim and full synthesis**; tune `MV_PE` (512 to 1024 MACs/cycle
   is the proposal's target, so several engines in parallel).
5. **Board runs** once KR260 access is confirmed.

## Synthesis results (Vitis HLS 2023.1, xck26-sfvc784-2LV-c, 5 ns clock)

| Unit top | Latency (cycles) | DSP | LUT | FF | BRAM | Est. Fmax |
|---|---|---|---|---|---|---|
| `top_matvec` (256 -> 768, 32 MAC/cycle) | 6152 | 17 | 1321 | 466 | 0 | 283 MHz |
| `top_swiglu` (256 -> 768 -> 256) | 19500 | 48 | 8224 | 2938 | 5 | 283 MHz |
| `top_rmsnorm` (D = 256) | 528 | 4 | 1815 | 680 | 1 | 276 MHz |
| `top_sudoku_check` | 90 | 0 | 2452 | 561 | 0 | 290 MHz |
| `top_stop_unit` | 0 (combinational) | 0 | 183 | 0 | 0 | 427 MHz |

Weights are top-level ports in these unit tests, so URAM use is 0 here.
The matvec runs at the ideal `OUT * IN / PE` cycles. SwiGLU is
589,824 MACs in 19,500 cycles (about 30 MACs/cycle at PE = 32). The proposal's
target is 512 to 1024 MACs/cycle, so the full design needs about 16 to 32 of
these engines, or a wider PE, plus gate/up running in parallel (dataflow).
