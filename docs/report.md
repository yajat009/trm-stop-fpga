# When to Stop Thinking: project report

EECS 298 final project. Yajat Nagaraj Kiran. Status on 2026-12-01 (final report).
Code: `github.com/yajat009/trm-stop-fpga` (private).

## 1. Summary

The project builds an int8 accelerator for the Tiny Recursive Model (TRM),
a small neural network that solves Sudoku by running the same network many
times. The accelerator targets the AMD Kria KR260 board. It is written in
C++ for Vitis High-Level Synthesis (HLS), a tool that turns C++ into a
circuit. A hardware stop unit decides after each round whether to stop.

What is done:

* **The full accelerator exists and is verified.** Its output matches an
  integer "golden" reference model bit for bit, in C simulation on the Mac
  and in Vitis on the EECS server. Six units also pass C/RTL co-simulation,
  which compares the generated circuit with the C++ code.
* **The accelerator fits the chip and meets timing.** After Vivado place
  and route, it meets the 200 MHz clock. It uses 48 of 64 UltraRAM blocks
  (75%), 165 block RAMs (57%), 148 DSP blocks (12%) and 23,046 lookup
  tables (LUTs, 20%). Vivado estimates 0.71 W on-chip power.
* **The stop-rule study (the main result of the proposal) is done in
  software.** It uses the int8 model, which has the same arithmetic as the
  hardware. The exact Sudoku checker reaches the best possible accuracy
  (69%) with 6.25 rounds on average, against 16 rounds for the full budget.
  A hybrid rule (checker, give up after 8 rounds) keeps 69% at 3.77 rounds,
  a 4.2 times reduction.
* **One accelerator round takes about 0.79 s.** This is about 21 times
  slower than the proposal's estimate, because the design has one 32-wide
  multiply engine instead of 512 to 1024 multipliers.

New since 2026-11-29 (sections 8 to 11):

* **Design-space sweep (section 9).** The same design with a 64-wide and a
  128-wide engine stays bit-exact and places and routes on the K26. At 64
  multiply-accumulates (MACs) per cycle, one round takes 0.45 s at 200 MHz
  and 1.22 W (estimate). At 128 MACs per cycle, one round takes 0.30 s at
  170 MHz, and block RAM is 99% full. Memory, not multipliers, now limits
  the design.
* **CPU and GPU baselines (section 8).** One round takes 18 ms on an
  Apple M4 CPU, 36 ms on a 16-core Xeon and 9.6 ms on an A100 GPU for one
  puzzle. The A100 uses 0.92 J per round for one puzzle (measured) and
  0.06 J per puzzle when it runs 2,048 puzzles at once. The FPGA design
  uses about 0.56 J per round (estimate). So the FPGA is more
  energy-efficient than a GPU that solves one puzzle at a time, but it is
  much slower, and a batched GPU is better on both.
* **Sudoku-Extreme model (section 10, preliminary).** The stand-in model
  solves 0% of Sudoku-Extreme puzzles. A new model with the same hardware
  shape, trained on the Sudoku-Extreme training set on an A100, solved 34%
  of 2,000 test puzzles after 30 minutes of training. Training continued
  overnight, but the server was not reachable when this report was
  written, so the later numbers are not in this report.
* **Comparison with prior early-exit work (section 11).**

What is not done:

* No KR260 board was available, so there are no board runs, no measured
  energy and no FPGA-versus-host comparison (hypothesis H3).
* The stop-rule study (section 5) uses a **stand-in model**: the same TRM
  structure, trained for about two hours on easy, generated Sudoku puzzles.
  Its numbers show how the method works. They are not final accuracy
  numbers. The Sudoku-Extreme model (section 10) is still training, and
  the stop-rule study was not rerun on it before the presentation.

## 2. What was built

### 2.1 Model

The model follows the TRM reference design with the attention layer
replaced by a token-mixing MLP (the "mlp_t" variant):

* Hidden size D = 256, 97 positions (81 cells and 16 puzzle-embedding
  positions), 2 layers.
* Each layer has a token-mixing SwiGLU (97 -> 512 -> 97, per channel) and a
  channel-mixing SwiGLU (256 -> 768 -> 256, per position). Each is followed
  by a residual add and RMSNorm.
* One round runs T = 3 recursions. Each recursion updates the latent state z
  n = 6 times and then the answer state y once, so a round has 21 network
  passes. The full budget is 16 rounds (336 passes).
* The output head picks a digit for each cell. The halting head gives one
  number q from position 0.

### 2.2 Number formats

The formats follow the proposal. `docs/numerics.md` defines every step
exactly.

* Weights: int8, one scale per output row.
* Matrix inputs: int8. Accumulators: int32.
* States z, y and the residual stream: int16 (scale 2^-10).
* RMSNorm: a 768-entry reciprocal-square-root table.
* SiLU: a 256-entry int8 table.
* Requantization: an integer multiply, then a rounded shift.

### 2.3 Code

| Part | File | What it does |
|---|---|---|
| Golden model | `golden/trm_int.py`, `golden/trm_model.py` | Float model, quantizer and int8 model. The int8 model defines the hardware's results. |
| HLS accelerator | `hls/src/trm_model.cpp` | Weights on chip (UltraRAM), the layer datapath, the loop state machine, the heads, the checker and the stop unit. |
| HLS units | `hls/src/*.h`, `hls/src/units_top.cpp` | Matrix-vector engine, RMSNorm, SwiGLU, Sudoku checker, stop unit. Each has its own synthesis top. |
| Testbenches | `hls/tb/` | Compare each HLS top with vectors from the golden model. |
| Stop-rule study | `golden/stop_rules.py` | Runs the int8 and float models for 16 rounds and replays every stop rule. |
| Server flow | `scripts/remote_hls.sh`, `scripts/vitis_all.sh` | Copy the repo to balboa, run Vitis, copy the reports back. |

The accelerator has four modes, which the host selects over AXI-Lite:

1. Load the weights from DDR memory.
2. Solve: the stop unit decides on the chip when to stop.
3. First round: run one round, then wait for the host.
4. Next round: run one more round, then wait for the host.

Modes 3 and 4 let the host make the stop decision. They exist for the H3
comparison.

### 2.4 Tools

* Vitis HLS 2026.1 on the EECS server balboa. On Nov 20 the server moved
  from 2023.1 to 2026.1. Version 2026.1 needs a license, so a free AMD
  "BASIC" node-locked license was created for balboa. It covers all Kria
  boards and Vitis HLS.
* Local C simulation on the Mac with clang and the Vitis `ap_int` headers.

## 3. Verification

| Test | Mac (clang) | balboa (Vitis 2026.1) |
|---|---|---|
| Unit tests, bit-exact against the golden model (requant, matvec, RMSNorm N=256 and N=97, SwiGLU, Sudoku checker, stop unit) | Pass | C-sim pass |
| C/RTL co-simulation of the six unit tops | - | Pass (all six) |
| Full accelerator, bit-exact per round and in solve mode (T = 3, n = 6) | Pass | C-sim pass |
| Skip-unchanged probe: exact at threshold 0, accumulators equal W times the last-sent inputs | Pass | C-sim pass |

The full accelerator was not co-simulated. One round takes about 158
million cycles, which is too long for RTL simulation.

## 4. Hardware results

### 4.1 Full accelerator (`trm_top`)

| Measure | After HLS synthesis | After Vivado place and route |
|---|---|---|
| Clock | 274 MHz (estimate) | 200 MHz target met; worst path 4.82 ns (about 207 MHz) |
| UltraRAM | 48 (75%) | 48 (75%) |
| Block RAM (18 Kb) | 156 (54%) | 165 (57%) |
| DSP | 128 (10%) | 148 (12%) |
| LUT | 48,233 (41%) | 23,046 (20%) |
| Flip-flops | 21,642 (9%) | 12,485 (5%) |

* All weights (about 1.5 MB) stay on chip in UltraRAM, as the proposal
  planned.
* **Power:** Vivado estimates 0.71 W on-chip (0.42 W dynamic, 0.29 W
  static). This is a vectorless estimate with default switching activity,
  for the accelerator alone (no processor system). It is not a measurement.
* **Latency:** 158 million cycles per round, so 0.79 s per round at
  200 MHz, and 12.6 s for 16 rounds.

### 4.2 Why the design is about 21 times slower than the proposal

The proposal estimated 0.6 s for 16 rounds (about 0.04 s per round) at
512 multiply-accumulates (MACs) per cycle. The current design has one
matrix-vector engine with 32 MACs per cycle, and it runs every matrix
product one after another. One round needs about 4.0 billion MACs, and
4.0 x 10^9 / 32 / 200 MHz is about 0.63 s. Normalization, activation and
data movement add the rest. To reach the proposal's speed, the design needs
about 20 times more parallel work. The chip still has room for that: 88% of
the DSPs and 80% of the LUTs are free. UltraRAM is the tightest resource,
at 75%.

### 4.3 Unit results (Vitis 2026.1, 200 MHz target)

| Unit | Cycles | DSP | LUT | Est. clock |
|---|---|---|---|---|
| Matrix-vector, 256 -> 768, 32 MACs/cycle | 6,152 | 17 | 1,321 | 297 MHz |
| SwiGLU 256 -> 768 -> 256 | 19,500 | 48 | 8,217 | 292 MHz |
| RMSNorm, 256 values | 528 | 4 | 1,793 | 287 MHz |
| RMSNorm, 97 values | 210 | 4 | 1,762 | 287 MHz |
| Sudoku checker | 90 | 0 | 2,169 | 278 MHz |
| Stop unit | 0 (one cycle) | 0 | 183 | 380 MHz |

The Sudoku checker and the stop unit are small. Checking the answer after
each round costs 90 cycles. The 158 million cycles of a round make this
negligible.

## 5. Stop-rule results (main result)

### 5.1 Method

1. Train the stand-in model (section 1).
2. Make test puzzles from random solved grids with about half the cells
   removed. Keep only puzzles with exactly one solution, checked by a
   backtracking solver, as the proposal requires. 100 test puzzles,
   40 validation puzzles.
3. Run the int8 model, which has the hardware's arithmetic, for 16 rounds
   on every puzzle. Record the answer, q, the "answer unchanged" flag and
   the checker flag after each round.
4. Replay each stop rule on these records. The model is deterministic, so
   a replay gives the same result as stopping early.
5. Tune the halting-head threshold on the validation puzzles. The tuning
   picks the fewest mean rounds with accuracy within 1 point of the full
   budget.
6. Estimated latency = mean rounds x 0.79 s.

### 5.2 Results (100 test puzzles)

| Stop rule | Accuracy | Mean rounds | Est. mean latency | Wrong stops | Lost opportunities |
|---|---|---|---|---|---|
| Full budget (16 rounds) | 66% | 16.00 | 12.6 s | 34 | 0 |
| Fixed budget, 2 rounds | 58% | 2.00 | 1.6 s | 42 | 11 |
| Fixed budget, 4 rounds | 65% | 4.00 | 3.2 s | 35 | 3 |
| Fixed budget, 8 rounds | 68% | 8.00 | 6.3 s | 32 | 0 |
| Halting head (tuned) | 55% | 10.13 | 8.0 s | 45 | 13 |
| Answer stability, 1 unchanged round | 67% | 4.25 | 3.4 s | 33 | 1 |
| Answer stability, 2 unchanged rounds | 68% | 5.71 | 4.5 s | 32 | 0 |
| **Exact Sudoku checker** | **69%** | **6.25** | **4.9 s** | 31 | 0 |
| Hybrid: checker, or 2 unchanged rounds | 69% | 4.26 | 3.4 s | 31 | 0 |
| **Hybrid: checker, give up after 8 rounds** | **69%** | **3.77** | **3.0 s** | 31 | 0 |

"Lost opportunity" means that the rule stopped on a wrong answer, and a
later round would have given the correct answer. The best possible
accuracy for any rule is 69%: 69 puzzles are correct at some round.

Figure 3 (`docs/figures/fig3_stop_rules.png`) plots accuracy against
estimated latency.

### 5.3 What the results show

* **The checker is a certificate.** When it passes, the answer is correct
  (the puzzles have one solution). It reaches the best possible accuracy.
* **The checker fires early on solvable puzzles.** On the 69 puzzles that
  the model solves, it fires at round 1.87 on average. Its mean of 6.25
  rounds comes from the 31 puzzles that the model never solves. On those
  puzzles the checker never fires, so they run all 16 rounds.
* **A give-up limit removes that cost.** "Checker, give up after 8 rounds"
  keeps 69% and needs 3.77 rounds on average: 4.2 times fewer rounds than
  the full budget. The proposal lists this hybrid as an extension.
* **More rounds can hurt.** The full budget (66%) is less accurate than
  8 rounds (68%) or the checker (69%), because later rounds break some
  correct answers.
* **The halting head is weak in this model.** It reaches only 55%. The head
  ranks correct rounds above wrong ones poorly (AUC 0.58 for int8 and 0.45
  for float, where 0.5 is chance). The short training of the stand-in model
  is the likely cause. The real model needs to be checked.
* **Energy (estimate).** At 0.71 W and 0.79 s per round, one round uses
  about 0.56 J. The full budget uses about 9.0 J per puzzle. The hybrid rule
  uses about 2.1 J. These numbers come from estimated power times estimated
  time. They do not include setup, data transfer, the processor or board
  power (hypothesis H2).

### 5.4 Int8 versus float (hypothesis H1)

* Accuracy after 16 rounds: float 66%, int8 66%.
* Tuned halting threshold: float q > 1.95, int8 q > 1.98 (in real units).
  The int8 model does not change the best threshold on this model.
* Both halting heads are weak (section 5.3), so this check of H1 needs the
  trained real model.

## 6. Extension: skip-unchanged engine

This part is outside the proposal. It tests a new idea: in later rounds
most values stop changing, so the engine skips the multiplications for
inputs that did not change. Details are in
`experiments/delta_feasibility/RESULTS.md`. Claude wrote this code as a
measurement tool only.

* **It synthesizes.** At 32 MACs per cycle it costs 24 cycles per changed
  input, against 6,152 cycles for the dense layer.
* **It needs more area.** About 2 times the DSPs and 2 to 3 times the LUTs
  of a dense engine with the same width.
* **Measured skip rate (stand-in model, 60 puzzles, 8 rounds):**
  * With exact skipping (threshold 0, same output as dense), it still does
    46.5% of the MACs.
  * With threshold 2, it does 5.5% of the MACs, and accuracy drops from
    42% to 40% (1 puzzle).
  * With threshold 3, accuracy collapses to 22%.
* **Against a dense engine of the same area:**
  * Exact skipping is about break-even: 3,140 against 3,080 cycles per
    layer (projection).
  * Threshold 2 is about 5 times faster: 621 cycles (projection).
* **RMSNorm makes the inputs after normalization change a lot:** 65% to 81%
  of them change even at threshold 0.

Figures 1 and 2 show the skip rate per round and the same-area comparison.


## 7. Where each hypothesis stands

| Hypothesis (from the proposal) | Status | Evidence |
|---|---|---|
| H1: int8 does not change the stop decision | Supported on the stand-in model only | Same accuracy (66%) and almost the same tuned threshold for int8 and float (section 5.4). The halting heads are weak, so the test is not strong. |
| H2: early stopping saves energy in proportion to rounds | Supported as an estimate | Energy per round is fixed by the hardware (0.55 to 0.56 J at 32 or 64 MACs/cycle). The hybrid rule runs 3.77 instead of 16 rounds, so it uses about 4.2 times less energy (2.1 J against 9.0 J). Not measured on a board. |
| H3: stopping in the FPGA beats stopping on the host | Not tested | Needs a board. The design has both modes (on-chip stop and one round per host call). |

## 8. CPU and GPU baselines

### 8.1 Method

* The script `experiments/baselines/bench_platforms.py` runs the float
  model in PyTorch. The model has the same shape as the accelerator: one
  round is 21 network passes, about 4.0 billion MACs.
* It measures the wall-clock time per round after a warm-up, for at least
  8 to 10 seconds per setting.
* On the A100, it reads the GPU's energy counter (NVML, the NVIDIA
  management library). This counter covers the whole GPU board, including
  its idle power.
* The CPUs give no energy counter without administrator rights, so CPU
  energy is not reported.
* Raw results: `results/bench_mac.jsonl`, `results/bench_hpc3.jsonl`.

### 8.2 Results

Time and energy for **one round of one puzzle**:

| Platform | Batch | Time per puzzle-round | Energy per puzzle-round | Source |
|---|---|---|---|---|
| FPGA design, 32 MACs/cycle, 200 MHz | 1 | 790 ms | 0.56 J | estimate |
| FPGA design, 64 MACs/cycle, 200 MHz | 1 | 450 ms | 0.55 J | estimate |
| FPGA design, 128 MACs/cycle, 170 MHz | 1 | 297 ms | about 0.36 J | estimate |
| Intel Xeon Gold 6148, 16 cores (HPC3) | 1 | 36.3 ms | - | measured |
| Intel Xeon Gold 6148, 16 cores (HPC3) | 64 | 13.1 ms | - | measured |
| Apple M4 CPU, 4 performance cores | 1 | 18.3 ms | - | measured |
| Apple M4 GPU (Metal) | 1 | 23.3 ms | - | measured |
| Apple M4 GPU (Metal) | 8 | 6.4 ms | - | measured |
| NVIDIA A100 80 GB, fp32 | 1 | 9.9 ms | 1.13 J | measured |
| NVIDIA A100 80 GB, bf16 | 1 | 9.6 ms | 0.92 J | measured |
| NVIDIA A100 80 GB, bf16 | 64 | 0.27 ms | 0.07 J | measured |
| NVIDIA A100 80 GB, bf16 | 2,048 | 0.20 ms | 0.06 J | measured |

Figure 4 (`docs/figures/fig4_platforms.png`) plots these numbers.

### 8.3 What the baselines show

* **Speed: the FPGA design is the slowest platform.** At 128 MACs/cycle
  it is about 16 times slower than the M4 CPU and about 31 times slower
  than the A100 for one puzzle. The reason is the low number of parallel
  multipliers (section 9), not the stop logic.
* **Energy for one puzzle: the FPGA design is better than the A100.**
  0.36 to 0.56 J per round against 0.92 J. One reason is that the GPU board
  draws about 50 to 100 W even when it is mostly idle, waiting for small
  kernels. The FPGA number is an estimate without the processor system or
  board, so the real gap is smaller.
* **Energy for many puzzles: the GPU wins.** When the A100 runs 2,048
  puzzles at once, it uses 0.06 J per puzzle-round, about 6 to 9 times
  less than the FPGA design. An FPGA design only wins here if it reaches
  much higher throughput.
* **What this means for early stopping.** With the hybrid rule (3.77
  rounds), one puzzle costs about 2.1 J and 1.7 s on the 64-wide FPGA
  design, 3.5 J and 36 ms on the A100 (one puzzle), and 0.23 J on the A100
  (2,048 puzzles). Early stopping helps every platform by the same factor
  (4.2 times). The FPGA advantage is that the stop decision costs one clock
  cycle and needs no host. On a GPU that runs a batch, one puzzle that
  stops early does not shorten the batch.

## 9. Design-space sweep

### 9.1 Method

* `MV_PE`, the number of MACs per cycle in the matrix-vector engine, can
  now be set at compile time (`-DTRM_MV_PE=64`). No kernel code changed.
* For each width, the flow ran C simulation (bit-exact check against the
  golden model), HLS synthesis, Vivado place and route and a vectorless
  power estimate on balboa.
* A width of 256 does not compile: the token-mixing input is padded to
  128 values, and the engine width must divide it.

### 9.2 Results (after Vivado place and route, K26 part)

| MACs/cycle | Bit-exact | Cycles per round | Clock reached | Time per round | Power (est.) | Energy per round | LUT | DSP | BRAM (18 Kb) | URAM |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | Yes | 158.0 M | 200 MHz (met) | 0.79 s | 0.71 W | 0.56 J | 23,046 (20%) | 148 (12%) | 165 (57%) | 48 (75%) |
| 64 | Yes | 90.1 M | 200 MHz (met) | 0.45 s | 1.22 W | 0.55 J | 36,042 (31%) | 218 (17%) | 229 (80%) | 64 (100%) |
| 128 | Yes | 50.6 M | 170 MHz (5.87 ns; 200 MHz missed) | 0.30 s | about 1.2 W at 170 MHz (1.36 W at 200 MHz) | about 0.36 J | 61,941 (53%) | 447 (36%) | 286 (99%) | 60 (94%) |

Figure 5 (`docs/figures/fig5_sweep.png`) plots time per round against
engine width, next to the ideal time if only the multiplications counted.

### 9.3 What the sweep shows

* **Doubling the width gives less than double the speed:** 1.75 times
  from 32 to 64 and 1.78 times from 64 to 128 (in cycles). The rest of the
  round does not get wider: data gathering, the SiLU step, residual adds
  and RMSNorm run one value per cycle. At 128 MACs/cycle they are about
  20% to 40% of the round.
* **Memory is the limit, not multipliers.** At 128 MACs/cycle, 64% of the
  DSPs are still free, but block RAM is 99% full and UltraRAM is 94% full.
  A wider engine needs wider weight words. The tools then waste part of
  each memory block, because one weight matrix does not fill the depth of
  a wide memory.
* **Energy per round stays the same or falls.** A wider engine draws more
  power but finishes sooner. At 64 MACs/cycle the energy per round is the
  same as at 32. At 128 it is about 35% lower.
* **How to reach the proposal's speed (not built):**
  1. Reuse each weight word for several positions. In channel mixing, all
     97 positions use the same weights. An engine that multiplies one
     weight word with k positions at once does k times more work for the
     same memory bandwidth and the same weight storage.
  2. Widen the per-value steps (SiLU, residual, RMSNorm) by the same
     factor, so they do not become the new bottleneck.
  3. Pack two int8 multiplies into each DSP.
  4. Pack several weight matrices into one memory so that wide words do
     not waste memory blocks.
  The ideal line in Figure 5 reaches the 0.0375 s target near 512
  MACs/cycle. This matches the proposal's 512 to 1,024 estimate.

## 10. Sudoku-Extreme model (preliminary)

### 10.1 Why

The stand-in model was trained on easy puzzles. On 8 Sudoku-Extreme test
puzzles it solved none (0%) in all 16 rounds. A stop rule cannot be
judged on a model that never solves anything, so a model trained on the
real benchmark is needed.

### 10.2 Method

* Script: `experiments/sudoku_extreme/train_extreme.py`.
* Model: the same as the hardware (D = 256, 2 token- and channel-mixing
  layers, T = 3, n = 6, 16 rounds, halting head). Its weights load into
  the int8 golden model and the HLS design without changes.
* Data: the Sudoku-Extreme training split (3.8 million hard puzzles from
  the HRM and TRM papers). The TRM paper trains on only 1,000 of these
  puzzles with augmentation for a much longer time. We used the full split
  because we had about one GPU-day.
* Augmentation: relabel the digits, transpose, and shuffle rows, columns,
  bands and stacks. Each transform keeps a valid Sudoku.
* Training: deep supervision (one optimizer step per round), as in TRM.
  Each batch slot keeps its state between steps. A slot gets a new puzzle
  after 16 rounds or when the halting head says "stop". Adam with weight
  decay, bf16 arithmetic, and an exponential moving average of the
  weights. One A100 GPU on HPC3.
* Evaluation: exact-puzzle accuracy after each of the 16 rounds on 2,000
  random test puzzles. "Exact" means that all 81 cells are correct.

### 10.3 Results so far

| Model | Training | Exact accuracy after 16 rounds (Sudoku-Extreme test) |
|---|---|---|
| Stand-in model | 2 h, easy puzzles | 0% (8 puzzles) |
| New model, run A (learning rate 2e-4, batch 384) | 30 min | 34.1% (2,000 puzzles) |
| New model, run B (learning rate 1e-4, batch 768, weight decay 1.0) | 30 min | 2.5% (stopped; replaced by run C) |
| Published TRM, MLP variant (paper; larger model, D = 512) | much longer, 1,000 puzzles with heavy augmentation | 87.4% |

Accuracy of run A by round after 30 minutes: 6.3% after 1 round, 20.4%
after 2, 28.1% after 3, 31.2% after 5, 32.8% after 9 and 34.1% after 16.
Most of the gain comes in the first 3 to 5 rounds. This is the pattern
that early stopping exploits.

**Status.** Runs A and C continued overnight (20 hours were planned). The
HPC3 server was not reachable from this computer when this report was
written (the UCI VPN was off), so the later checkpoints and the stop-rule
study on this model are not in this report. Treat all numbers in this
section as preliminary.

## 11. Comparison with prior early-exit work

Full table: `docs/related_work.md`. In short:

* Most early-exit work (BranchyNet, DeeBERT, CALM) exits between
  *different* layers and uses a learned confidence score.
* Learned halting for repeated networks comes from ACT (Graves 2016),
  Universal Transformers and PonderNet. HRM and TRM use a learned halting
  head of this kind.
* The closest FPGA work (ATHEENA, 2023; ExitLUT, 2026) puts exits between
  different stages of a network. ExitLUT also argues that cheap logical
  exit tests suit FPGAs better than arithmetic confidence scores.
* **What this project adds:** (1) an exact checker as the stop signal,
  which is a certificate (it never accepts a wrong answer); (2) a stop unit
  next to one looped engine, so the stop only controls a loop counter; and
  (3) a measured comparison of learned, stability-based and exact rules on
  the int8 arithmetic of the hardware.
* We did not rerun these works, so the comparison is about design, not
  numbers.

## 12. Limitations

* **Stand-in model for the stop-rule study.** The main stop-rule result
  (section 5) uses a model trained on easy puzzles. The Sudoku-Extreme
  model is preliminary and has no stop-rule study yet.
* **Estimated FPGA latency, power and energy.** Latency comes from the
  synthesis cycle count. Power comes from a vectorless Vivado estimate.
  None of these were measured on a board.
* **GPU energy includes idle board power; CPU energy is missing.**
* **Small test sets.** With 100 test puzzles in section 5, a difference of
  1 to 2 points is 1 to 2 puzzles, so it is not significant.
* **Narrow engine.** Even the 128-wide design is about 8 times slower than
  the proposal's target, and memory is full.

## 13. Next steps

1. Get the final checkpoints of runs A and C from HPC3
   (`~/trm/runs/extA`, `~/trm/runs/extC`). Run
   `golden/stop_rules.py --data <Sudoku-Extreme test.csv>` on 1,000
   puzzles (about 30 minutes on one 40-core HPC3 node; batch script
   `~/trm/stop.sbatch`).
2. Board runs on a KR260: latency and energy per stop rule (H2), and
   on-chip against host stopping (H3).
3. Speed: multi-position weight reuse, wider per-value steps, two MACs
   per DSP, packed weight memories (section 9.3).
4. Skip-unchanged engine: repeat the measurement on the Sudoku-Extreme
   model.

## 14. How to reproduce

```bash
make headers && make test && make test-model           # Mac: unit and full-model tests
scripts/vitis_all.sh                                   # balboa: C-sim, synthesis, co-sim
scripts/remote_hls.sh trm_top "synth impl"             # balboa: place and route
scripts/remote_power.sh trm_top                        # balboa: power estimate
# design-space sweep (section 9)
REMOTE_DIR=trm-sweep-pe64 REPORT=trm_top_pe64 EXTRA_CFLAGS=-DTRM_MV_PE=64 scripts/remote_hls.sh trm_top "csim synth impl"
REMOTE_DIR=trm-sweep-pe64 REPORT=trm_top_pe64 scripts/remote_power.sh trm_top
# baselines (section 8)
python3 experiments/baselines/bench_platforms.py --device cpu --batches 1 8 64
python3 experiments/baselines/bench_platforms.py --device cuda --dtype bfloat16 --batches 1 64 512 2048
# Sudoku-Extreme model (section 10) and its stop-rule study
python3 experiments/sudoku_extreme/train_extreme.py --data <dir with train.csv, test.csv> --hours 20 --out runs/extA
python3 golden/stop_rules.py --weights runs/extA/weights.npz --data <test.csv> --val 200 --test 1000 --tag _extreme
python3 golden/stop_rules.py --weights build/proxy/weights.npz      # stop-rule table (stand-in model)
python3 docs/figures/make_figures.py && python3 docs/figures/make_figures_v2.py   # figures
```

Model weights are not stored in git.
