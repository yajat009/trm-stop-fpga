# When to Stop Thinking: project report

EECS 298 final project. Yajat Nagaraj Kiran. Status on 2026-11-29.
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

What is not done:

* No KR260 board was available, so there are no board runs, no measured
  energy and no FPGA-versus-host comparison (hypothesis H3).
* No trained TRM on Sudoku-Extreme exists yet. All model results use a
  **stand-in model**: the same TRM structure, trained for about two hours on
  easy, generated Sudoku puzzles. Its numbers show how the method works.
  They are not the final accuracy numbers.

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

## 7. Limitations

* **Stand-in model.** It is trained on easy puzzles, not on
  Sudoku-Extreme, and it uses about 2 hours of training. Its accuracy (69%
  best possible) is far below the published TRM (87.4% on Sudoku-Extreme).
* **Estimated latency, power and energy.** The latency comes from the
  synthesis cycle count. The power comes from a vectorless Vivado estimate.
  None of these were measured on a board.
* **Small test sets.** With 100 test puzzles, a difference of 1 to 2 points
  is 1 to 2 puzzles, so it is not significant.
* **One engine.** The accelerator runs every matrix product on one
  32-wide engine. This is why it is 21 times slower than the proposal.

## 8. Next steps

1. **Train the real model:** D = 256 TRM on Sudoku-Extreme, on a GPU
   (HPC3). Then rerun `golden/stop_rules.py` with its weights.
2. **Board runs on the KR260 (needs board access):**
   * Vivado block design: Zynq processor plus `trm_top` over AXI.
   * Measure latency and energy for every stop rule. Use the on-board
     power sensor or an inline 12 V meter (H2).
   * Compare stopping in the FPGA (solve mode) with stopping on the host
     (one round per call), which is H3.
3. **Speed:**
   * Run the gate and up products in parallel.
   * Process several channels or positions at the same time.
   * Pack two int8 MACs into each DSP.
   * Target: 16 to 32 times the current throughput.
4. **Skip-unchanged engine:** repeat the measurement on the real model
   before deciding whether to build it into the accelerator.

## 9. How to reproduce

```bash
make headers && make test && make test-model           # Mac: unit and full-model tests
scripts/vitis_all.sh                                   # balboa: C-sim, synthesis, co-sim
scripts/remote_hls.sh trm_top "synth impl"             # balboa: place and route
scripts/remote_power.sh trm_top                        # balboa: power estimate
python3 golden/stop_rules.py --weights build/proxy/weights.npz      # stop-rule table
python3 experiments/delta_feasibility/analyze_proxy.py              # skip-unchanged study
python3 docs/figures/make_figures.py                   # figures
```

The stand-in model's weights come from
`experiments/delta_feasibility/train_proxy.py`. They are not stored in git.
