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

## Where the FPGA numbers come from (no board)

There is no board yet, so every FPGA number comes from the AMD tools on
balboa, not from a measurement:

1. **Correctness: Vitis HLS C simulation.** The C++ design runs on the CPU
   and must match the golden Python model bit for bit (every answer and
   halting logit). This is real: the design computes exactly the int8 model.
2. **Cycles: HLS synthesis report** (`csynth.rpt`). HLS schedules every loop
   and reports its latency in clock cycles. Our cycle model reproduces these
   reports (within 0.02% for P2, 1% for the WS array).
3. **Clock and resources: Vivado place and route** (`export_impl.rpt`). Vivado
   places and wires the design on the real K26 chip model and reports the
   LUTs, DSPs, BRAM and URAM it uses and the fastest clock that meets timing.
4. **Power: Vivado vectorless power estimate** (`power.rpt`, confidence
   "Medium"). Vivado assumes default switching activity; a board measurement
   can differ by tens of percent.

Time per round = cycles / routed clock. Energy = estimated power x time. The
GPU and CPU numbers are measured (A100 energy from NVML). The board test later
replaces items 3–4 with measurements.

## Single puzzle at a time (batch 1): the main comparison

One puzzle, one copy, the checker stops it at its first certificate (mean
3.59 rounds, 91.2% correct with the int8 model over 3 seeds; the same trace
for every platform, so all rows do the same work). Latency = mean time per
puzzle. Energy per correct puzzle = energy for all puzzles / correct puzzles.

| Platform | Time per round | Latency per puzzle | Power | Energy per correct puzzle | Source |
|---|---|---|---|---|---|
| A100, bf16, batch 1 | 9.6 ms | 34 ms | about 96 W (measured) | 3.64 J | measured |
| Apple M4 CPU, fp32, batch 1 | 18.3 ms | 66 ms | not measured | – | measured (time) |
| Xeon CPU (HPC3), fp32, batch 1 | 36.3 ms | 130 ms | not measured | – | measured (time) |
| FPGA P2 pe64, 1 slot | 457 ms | 1.64 s | 1.06 W (est.) | 1.91 J (est.) | place and route |
| **FPGA WS T = 16 (L1)** | **119 ms** | **0.43 s** | **1.29 W (est.)** | **0.60 J (est.)** | place and route |
| FPGA WS T = 16 + prefetch (L1 + L2) | 108 ms | 0.39 s | 2.28 W (est.) | 0.97 J (est.) | place and route |
| FPGA WS T = 32 (model only, does not fit) | 32–44 ms | 0.11–0.16 s | – | – | cycle model |

* At batch 1 the A100 is still 13x faster per puzzle (34 ms against 0.43 s),
  but the WS T = 16 engine needs about 6x less energy per correct puzzle
  (0.60 J against 3.64 J, estimate against measurement).
* The prefetch build is 9% faster but its estimated power almost doubles
  (2.28 W), so it costs more energy per puzzle. For latency it is the best
  routed design; for energy the plain T = 16 build is.
* A 20 ms round (where on-chip stopping starts to matter, P4) needs the
  T = 32 array, which does not fit (see L1).

## All builds (resources)

| Technique | Lecture source | Design | Time per round | Clock | Power (est.) | LUT | DSP | BRAM18 | URAM |
|---|---|---|---|---|---|---|---|---|---|
| (baseline, P2) | – | pe64, 1 slot | 457 ms | 200 MHz | 1.06 W | 30% | 15% | 58% | 100% |
| L1 weight-stationary array | lec8 p34–57 (systolic, weight-stationary), lec9 p5–23 (filter reuse) | T = 16 | about 119 ms (HLS loops; model 23.6 M cycles) | 198.5 MHz (5.04 ns) | 1.29 W | 88,737 (76%) | 517 (41%) | 288 (100%) | 48 (75%) |
| L1 | same | T = 32 | about 37 ms (model) | – | – | needs 198,860 (170%): does not fit | – | – | – |
| L1 + L2 prefetch | TeLLMe p17 (function-level pipelining) | T = 16, prefetch | about 108 ms (model, routed clock) | 191.9 MHz (5.21 ns) | 2.28 W | 96,410 (82%) | 519 (42%) | 272 (94%) | 48 (75%) |
| L1 + L2 + narrow epilogue | TeLLMe p17; this work | T = 32, prefetch, 8 epilogue lanes | about 37 ms (model) | – | – | needs 184,427 (157%): does not fit | 902 (72%, csynth) | – | – |
| L1 + L2 + narrow epilogue | same | T = 32, prefetch, 4 epilogue lanes | about 44 ms (model) | – | – | needs 179,505 (153%): does not fit | 858 (68%, csynth) | – | – |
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
  T = 32 may fit. Bit-exact. **It does not help enough:** T = 32 needs 198,860 LUTs with 32 epilogue lanes, 184,427 with 8 and 179,505 with 4. So the epilogue is not the main LUT cost at T = 32; the rest grows with T x T (the double-buffered weight tile, the transposes and the multiplexers in front of the T-lane memories).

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

* **Batch 1 (Yajat's focus).** The weight-stationary engine makes the FPGA
  3.8x faster per round than P2 and gives the best estimated energy per
  correct puzzle of all platforms at batch 1 (0.60 J against 3.64 J on the
  A100). The A100 still has 13x lower latency. A latency claim needs the
  T = 32 array (about 32–44 ms per round, 0.11–0.16 s per puzzle) to fit; it
  needs about 1.6x the LUTs of the K26 now.
* **H3 (on-chip stopping matters below about 20 ms per round)** stays
  untestable on the K26 with this engine: the best routed design is 108 ms.
  Getting near 20 ms needs T = 32 or larger plus a LUT-lean design (for
  example, a true neighbor-to-neighbor systolic chain instead of broadcast
  and multiplexers, or a bigger device).
* **Bigger on-chip model.** Packed int4 weights fit D = 320 and D = 384 in
  URAM (L3), and int4 keeps 98.5% with an 8-copy race. Training is not
  started (Yajat's instruction). D = 512 would need ternary, and post-training
  ternary collapses (L4).
* **Checker and low precision.** The checker never certified a wrong grid,
  even for the collapsed ternary model (0 of 2.76 M checks). So exact
  certification makes aggressive quantization safe, but not useful by itself;
  usefulness needs quantization-aware training.
* **Racing at batch 1.** P2 ran k racing copies in k slots at no extra time
  per round. The WS engine uses all its MACs for one copy, so k copies cost k
  times the time. At batch 1, P2 with racing gives more accuracy per second of
  latency; WS gives lower latency and energy per copy. This is the main
  trade-off to decide before the board test.

## Update 2026-12-04: baselines, S1 lean 32 x 32, energy, shift-only requant

### Batch-1 baselines, int8 against int8 (time per round = 21 network passes)

Measured; Mac on AC power with Low Power Mode off (`results/baselines_m4_ac.jsonl`,
battery runs kept as `*_INVALID`); Xeon Gold 6326 (16 cores of an HPC3 node);
GPU with NVML energy. "Per puzzle" = 3.59 rounds (checker stop, 1 copy).

| Platform | Implementation | Precision | Threads | ms per round | ms per puzzle | Bit-exact with our int8 model |
|---|---|---|---|---|---|---|
| M4 | C++ (`experiments/baselines/cpu_int8.cpp`, NEON sdot) | int8 | 4 | 19.8 | 71 | yes |
| M4 | ONNX Runtime | fp32 | 4 | 15.9 | 57 | no (float) |
| M4 | ONNX Runtime, dynamic quantization | int8 | 4 | 16.8 | 60 | no (own quantization, random weights) |
| M4 | PyTorch | fp32 | 4 | 18.3 | 66 | no |
| M4 | PyTorch dynamic quantization (qnnpack) | int8 | 1 | 107 | 384 | no |
| Xeon 6326 | C++ (AVX-512 VNNI) | int8 | 16 | 22.5 | 81 | yes |
| Xeon 6326 | ONNX Runtime | fp32 / int8 dynamic | 16 | 20.4 / 20.6 | 73 / 74 | no |
| Xeon 6326 | PyTorch | fp32 / int8 dynamic | 4 / 16 | 40.4 / 34.0 | 145 / 122 | no |
| A30 | PyTorch eager | bf16 | – | 9.96 (0.67 J) | 36 | no |
| A30 | CUDA Graph of one round | bf16 | – | 3.33 (0.28 J) | 12 | no |
| A30 | torch.compile (reduce-overhead) | bf16 | – | 2.16 (0.19 J) | 7.8 | no |
| A100 | PyTorch eager (earlier run) | bf16 | – | 9.6 (0.92 J) | 34 | no |

The eager GPU number is mostly kernel-launch overhead; the fair GPU batch-1
number is about 2–3 ms per round. The A100 CUDA Graph job is still queued.

### Board-level energy (WS T = 16, 0.119 s per round, estimate)

No published idle measurement of the KR260/KV260 was found. Sources used:
the K26 SOM is rated 7.5 W typical, 15 W max (CNX Software, 2021); a KV260
running a vision AI app drew about 15–16 W at the wall (HotHardware review);
AMD's KR260 guide (UG1092) only gives the 12 V, 3 A supply.

| Power basis | J per round | J per correct puzzle |
|---|---|---|
| PL only, Vivado estimate, 1.29 W | 0.15 | 0.61 |
| Board, 7.5 W (K26 typical) | 0.89 | 3.5 |
| Board, 15 W (KV260 measured at the wall, other app) | 1.8 | 7.0 |
| A30, torch.compile (GPU card power, NVML) | 0.19 | 0.77 |

At board level the FPGA does not beat a compiled GPU on energy per puzzle.

### S1: lean 32 x 32 array (all bit-exact in C-sim)

| Step | Change | Place-and-route result |
|---|---|---|
| WS T = 32 (before S1) | – | needs 198,860 LUTs |
| + 8 shared epilogue lanes | | needs 184,427 |
| S1-A | one weight store (no 6-way weight mux) | needs 156,120 |
| S1-B | no transposes (token mixing activation-stationary) | needs 146,709 |
| S1-C | merged y/z state, gather and scale at 8 lanes | needs 125,173 |
| S1-D | one RMSNorm unit, one shared SwiGLU epilogue | 124,357 synth LUTs: passes the LUT check, placement fails (4,431 CLBs needed, 3,580 free) |
| S1-E | DSP multiply-add chain instead of LUT adder trees (1,024 DSPs) | place and route running |

Measured breakdown of S1-D (Vivado hierarchical utilization after synthesis):
array 64.1k LUTs (adder trees 54.4k, tile load 9.6k), element-wise units 33.1k,
mixing glue 4k, rest 22k. The adder trees dominate, not the element-wise lanes.

### Shift-only (power-of-two) requantization, no retraining

Every requant multiplier rounded to the nearest power of two (extA, 1,000 test
puzzles, 3 seeds, `results/novelty/pow2_summary.txt`):

| Copies k | int8 | shift-only requant |
|---|---|---|
| 1 | 91.2% | 27.5% |
| 8 | 98.7% | 75.8% |
| 16 | 99.5% | 89.2% |

0 wrong certificates in both. The accuracy loss is large, so shift-only
requant is not usable without retraining; the LUT/DSP saving (a few
multipliers in 8 shared lanes) is small anyway.

### S1-E fits (2026-12-04)

The DSP multiply-add chain (`-DTRM_WS -DTRM_WS2 -DTRM_WS_CHAIN`, T = 32) passes
place and route on balboa (`reports/trm_multi_s1e_t32`; estimates):

| Design | Time per round | Clock | Power (PL, Vivado) | J per round (PL) | J per correct puzzle (PL) | LUT | DSP | BRAM18 | URAM |
|---|---|---|---|---|---|---|---|---|---|
| WS T = 16 | about 119 ms | 198.5 MHz | 1.29 W | 0.15 | 0.61 | 88,737 (76%) | 517 (41%) | 288 (100%) | 48 |
| **S1-E, 32 x 32 DSP chain** | **about 51 ms** | **173 MHz (5.78 ns)** | **1.74 W** | **0.089** | **0.35** | **70,799 (60%)** | **1,203 (96%)** | 288 (100%) | 48 |

Time per round comes from the csynth loop latencies with the real trip counts
(8.9 M cycles per round). It is 9x faster than the P2 engine (457 ms) and
2.3x faster than WS T = 16, but still 2.6x slower than the bit-exact int8 C++
on the M4 (19.8 ms) and about 20x slower than the A30 with torch.compile
(2.2 ms). Where the cycles go: each reduction tile restarts the stream
pipeline (32 load cycles + 36 cycles of DSP-chain fill per tile), so channel
mixing does 97 useful cycles out of about 172. Next step (S4): one flattened
pipeline over tiles and streams with tile prefetch (model: about 6.4 M cycles,
37 ms per round at 173 MHz), then overlap of the element-wise steps.
