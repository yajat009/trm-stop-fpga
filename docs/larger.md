# Branch `larger`: accelerator techniques from EECS 298 lectures 8–10

Written 2026-12-03 by Claude, at Yajat's request: "use some of the
techniques [in the slides] for acceleration ... test everything on balboa
... see how it could affect project direction".

**All FPGA times, clocks and powers are estimates.** Times come from HLS loop
latencies or the cycle model. Clocks and resources come from Vivado place and
route on balboa (part xck26, 5 ns target). Power is the Vivado vectorless
estimate. Nothing ran on a board. Every design below is bit-exact with the
int8 golden model in C simulation (random-weight case, and the trained extA
model in race mode).

Terms:

* **T x T array**: T rows of T multiply-accumulate units (MACs).
* **Stream**: one input vector to the array. In channel mixing a stream is
  a position (97). In token mixing a stream is a channel (256).
* **Round**: 21 network passes, then the heads and the checker.

## Results

| Technique | Lecture source | Design | Time per round | Clock | Power (est.) | LUT | DSP | BRAM18 | URAM |
|---|---|---|---|---|---|---|---|---|---|
| (baseline, P2) | – | pe64, 1 slot | 457 ms | 200 MHz | 1.06 W | 30% | 15% | 58% | 100% |
| L1 weight-stationary array | lec8 p34–57 (systolic, weight-stationary), lec9 p5–23 (filter reuse) | T = 16 | about 119 ms (HLS loops; model 23.6 M cycles) | 198.5 MHz (5.04 ns) | 1.29 W | 88,737 (76%) | 517 (41%) | 288 (100%) | 48 (75%) |
| L1 | same | T = 32 | about 37 ms (model) | – | – | needs 198,860 (170%): does not fit | – | – | – |
| L1 + L2 prefetch | TeLLMe p17 (function-level pipelining) | T = 16, prefetch | about 104 ms (model) | running | running | running | | | |
| L1 + L2 + narrow epilogue | TeLLMe p17; this work | T = 32, prefetch, 8 epilogue lanes | about 37 ms (model) | running | running | running | | | |
| L1 + L2 + narrow epilogue | same | T = 32, prefetch, 4 epilogue lanes | about 44 ms (model) | running | running | running | | | |
| P2 multi-position (N4) | – | pe32 PP8 | about 111 ms (csynth) | – | – | 185% (csynth): placement failed | 68% | 102% | – |
| P2 shared array (N4) | – | pe64 PP8 / PP16 | – | – | – | HLS ran out of memory (PP16) or did not finish in 5 h (PP8) | | | |

Energy per slot-round (estimate): baseline 0.48 J; WS T = 16 about 0.15 J (3.1x less).

## L1: weight-stationary T x T array (lec8, lec9)

**What changed.** The P2 engine works on one position (or one channel) at a
time and re-reads every weight for each of them. The N4 multi-position engine
fed one weight word to PP positions, but its per-lane arrays and runtime
multiplexers needed 185% of the LUTs (placement failed).

The new engine (`hls/src/trm_multi.cpp`, `-DTRM_WS`, `ws_tile` and
`mix_ws`) is the weight-stationary dataflow of lec8 p34–57 and lec9 p11–23:

* A T x T weight tile stays in registers.
* All streams pass through it, one T-wide input word per cycle.
* Each row of the array accumulates into its own small memory, indexed by
  the stream.
* Gate, up and down projections of both mixing blocks use one array (one
  call site, so HLS builds one instance).
* Token mixing needs channels as streams, so a T x T register tile transposes
  the state on the way in and on the way out.

Integer sums do not depend on the order of the terms, so the results are
bit-identical to the golden model.

**Result.** T = 16 (256 MACs) routes at 198.5 MHz and needs about 119 ms per
round: 3.8x faster than the best P2 engine, at 1.29 W (estimate). T = 32
(1,024 MACs, model 37 ms) needs 170% of the LUTs.

**Where the LUTs go.** In the T = 16 HLS estimate the MAC array is only
about 16k LUTs. Most LUTs are in the T-lane epilogue: three requantizers,
the SiLU table copies and RMSNorm per lane, plus the T x T transposes and the
multiplexers that select token-mixing or channel-mixing parameters. So the
multipliers are not the limit; the element-wise path is.

## L2: overlap (TeLLMe "dataflow fusion with function-level pipelining")

* **Weight-tile prefetch** (`-DTRM_WS_PF`): the next T x T tile loads during
  the first T stream cycles of the current tile. Bit-exact. Model: T = 16
  from 118 to 104 ms; T = 32 from 37 to 32 ms.
* **Element-wise ops.** In the weight-stationary engine the element-wise
  work (requant, SiLU, residual, RMSNorm) is already only 6% to 13% of the
  cycles (matmul share 87% to 94% in `results/novelty/ws_cycle_model.md`),
  because it runs T lanes wide once per output tile. The 20% to 28% of the
  P2 engine came from running it one value at a time per position. So
  further fusion gains little time; the issue is LUTs (see L1).
* **Narrow epilogue** (`-DTRM_WS_E=E`): E lanes instead of T, time-shared over
  T / E cycles per stream. This trades epilogue time for LUTs, so that
  T = 32 may fit. Bit-exact. Builds are running.

## L3: URAM-aware weight packing (TeLLMe p19–22)

`results/novelty/l3_uram_pack.md`: URAM blocks for the SwiGLU weights when
each matrix gets its own memory (what HLS does now) against packing all
matrices of the same word width in one address space (TeLLMe's address
mapping).

* D = 256, int8: 72 to 180 URAMs per matrix (HLS then moves some to BRAM)
  against 45 to 48 packed. Packing saves 30% to 75%, more at wide words.
* Packed int4 fits up to D = 384 (48 URAM). D = 512 needs int2/ternary (40 URAM).
* int8 fits only D = 256.

## L4: ternary and int4 weights (TeLLMe p5–16)

* **Ternary, post-training** (absmean scale as in BitNet b1.58, no fine-tune):
  **0% correct** at every round, every copy, 3 seeds. The checker accepted 0
  wrong grids in 2.76 M checks. So the checker keeps a broken model safe (it
  never certifies a wrong answer), but post-training ternary is useless.
  TeLLMe's ternary model is trained ternary; ours would need
  quantization-aware training. Not started (Yajat: not approved).
* **int4** (P5): 86.3% with 1 copy, 98.5% with 8 copies, 0 wrong certificates.
  int4 is the lowest precision that works without retraining.
* **Larger models** (not trained, on Yajat's instruction): with packed int4,
  D = 320 (34 URAM) and D = 384 (48 URAM) fit on chip; D = 512 does not.

## L5: dynamic partial reconfiguration (PD-Swap, DAC'26)

PD-Swap swaps a prefill attention engine and a decode attention engine in one
reconfigurable region. Loading the partial bitstream takes 45 ms; 14 ms is
visible after overlap (PD-Swap slide 11). It pays off because one LLM phase
(prefill, then thousands of decode steps) lasts much longer than the swap.

TRM alternates token mixing and channel mixing 4 times per network pass and
84 times per round. Each phase lasts about 5 ms in the P2 engine and about
1.4 ms in WS T = 16. A 14 ms swap per phase would make a round 10x to 40x
slower. **It does not apply** to the mixing blocks. It could apply only to
something that changes rarely (for example, swapping the Sudoku checker for
an N-Queens checker between tasks), which is not a speed problem.

## How this could change the project direction

Pending the running builds; filled in when they finish.
