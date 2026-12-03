# Comparison with prior early-exit work

Written 2026-11-30 for the final report (gap 3). "Early exit" means that a
network stops before it runs all of its computation, when a rule says the
answer is good enough. Prior work differs in two ways:

* **What repeats.** Most early-exit work stops partway through a stack of
  *different* layers. TRM repeats the *same* small network, so a stop
  saves whole rounds, and the stop unit can sit outside the datapath.
* **What decides.** Most methods use a learned confidence score. Sudoku
  also allows an exact check of the answer, which a learned score cannot
  give.

| Work | What repeats or exits | Stop signal | Hardware | How it relates to this project |
|---|---|---|---|---|
| ACT, Graves 2016 (arXiv 1603.08983) | Steps of a recurrent network | Learned halting unit, cumulative probability > 1 - eps | None (software) | Origin of learned halting. Our halting head is the same idea. |
| Universal Transformers, Dehghani et al. 2018 (arXiv 1807.03819) | One shared transformer layer, applied repeatedly | ACT per position | None | Weight-tied repetition, like TRM. |
| BranchyNet, Teerapittayanon et al. 2016 | Layers of a CNN, with side classifiers | Entropy of the side classifier | CPU/GPU | Classic confidence-based exit between different layers. |
| DeeBERT, Xin et al. 2020 (arXiv 2004.12993) | BERT layers | Entropy threshold | GPU | Same idea for transformers; needs a classifier per exit. |
| PonderNet, Banino et al. 2021 (arXiv 2107.05407) | Steps of a recurrent network | Learned probability of halting, trained with a prior | None | Improved training of a halting head. |
| CALM, Schuster et al. 2022 (arXiv 2207.07061) | Decoder layers per token | Confidence, calibrated for a quality guarantee | GPU/TPU | Shows that confidence thresholds need calibration. |
| ATHEENA, Biggs et al. 2023 | CNN stages with exits | Confidence threshold | FPGA (toolflow that sizes each stage for the expected exit rate) | Closest FPGA work. It exits between different stages; it does not loop one engine. |
| ExitLUT, 2026 (arXiv 2611.31540) | Exits of an FPGA network | Boolean (lookup-table) exit logic in place of arithmetic confidence | FPGA | Also argues that a cheap logical stop test fits FPGAs better than a float score. |
| HRM, Wang et al. 2025 (arXiv 2506.21734) | Two coupled recurrent modules | Learned Q-head (ACT with Q-learning) | GPU | Parent of TRM. Same halting idea. |
| TRM, Jolicoeur-Martineau 2025 (arXiv 2510.04871) | One tiny network, many rounds | Learned halting head (binary, "is the answer correct") | GPU | The model this project accelerates. |
| Adaptive halting in looped LMs, 2026 (arXiv 2611.02333, 2607.20519) | Loops of a looped language model | Learned gate vs. readouts of the trajectory (for example, "answer stopped changing") | GPU | Finds that trajectory rules often match a learned gate. Our "answer stability" rule is such a rule. |
| **This project** | Rounds of TRM (21 network passes each) | Exact Sudoku checker, answer stability, halting head, hybrids; decided by a 1-cycle stop unit next to the datapath | FPGA (KR260 target, int8, weights on chip) | The checker is a certificate: when it fires, the answer is correct. A give-up limit removes its cost on unsolved puzzles. |

What is new here, stated carefully:

1. **A certificate as the stop signal.** For problems with a cheap exact
   check (Sudoku, other constraint puzzles), the stop rule cannot stop on
   a wrong answer that the check rejects. Learned scores can. The checker
   costs 90 cycles and about 2,200 LUTs.
2. **Stop logic next to a looped engine.** Prior FPGA early-exit work
   (ATHEENA, ExitLUT) exits between different stages. Here one engine
   loops, so the stop unit only controls the loop counter.
3. **What is not claimed.** We did not reproduce any of these works, so
   the table compares designs, not measured numbers.

## Test-time compute for recursive reasoners (added 2026-12-02)

These four works spend extra inference compute on a trained TRM or HRM to
recover puzzles that one standard pass fails. They are the closest prior
work to the novelty experiments (`docs/novelty_experiments.md`). We read
each paper; the numbers below are theirs, on their own checkpoints.

| Work | What a retry or extra copy changes | How a candidate is accepted | Parallel or one at a time | Hardware | Their Sudoku-Extreme result |
|---|---|---|---|---|---|
| Speed is Confidence, Dillon 2026 (arXiv 2601.19085) | Different trained models, and digit-permutation and rotation test-time augmentation (TTA) | Halt-first: the first chain whose halting head fires wins | Parallel (12 chains) | GPU | Halt-first over 12 chains: 97.2%; TTA-8: 97.3%; one model: 85.5%. Reports that 89% of failures are solved by some digit permutation. Also trains K = 4 parallel z_L states (WTA) for 96.9% at 1x inference cost. |
| PTRM, Sghaier, Parviz, Jolicoeur-Martineau 2026 (arXiv 2605.19943) | Gaussian noise added to z before every supervision step | Highest halting logit q among K rollouts (best-Q@K) | Parallel (K = 100), every puzzle | GPU | 87.3% to 98.75% (K = 100, 64 steps, 400 standard passes). |
| 2611.28971, Zang, Peng, Wei 2026 | Noise on the HRM state; for comparison, 8 random Sudoku symmetries (Appendix J) | Highest final q among 9 candidates | Parallel, every puzzle | GPU | HRM checkpoint: symmetry TTA +34.6 points (41.6% to 76.2%); noise +4.8; extended depth +5.6. Noise adds only +0.5 on top of symmetry. |
| GAR, Illouz 2026 (arXiv 2610.16427) | Restart from the initial state with the blank cells of y resampled (random direction, norm of y_init) | Halting head q >= 0 at the end of a 16-step block; fallback to the highest q | One at a time, only for puzzles the head rejects (restarts are independent, so they can also run in parallel) | GPU | 85.9% to 98.3% (R = 16, 1.68 standard passes) and 99.4% (R = 64, 2.03 passes). Resampling y beats resampling or perturbing z, and beats PTRM at matched retries. One gate false positive on one PPBench split. |
| **This project** | A Sudoku symmetry copy, a resampled y, or both | The exact checker (certificate), after every round; no threshold | Both: one slot with restarts, or k slots in a race with refill, in an FPGA engine | FPGA (KR260 target, int8 and int4, estimates only) | See `docs/novelty_experiments.md` (GAR comparison section). |

What this changes for our claims:

* **Symmetry copies at inference are not new.** Speed is Confidence uses
  digit-permutation TTA and a halt-first race; 2611.28971 uses 8 random
  Sudoku symmetries with q selection. Our earlier note that 2611.28971
  used symmetries at *training* time was wrong: its +34.6 points come from
  test-time symmetry augmentation.
* **A race that stops at the first accepted chain is not new.** Halt-first
  (Speed is Confidence) is this race with the halting head as the gate.
  Restarts gated by the halting head are GAR.
* **What remains ours:** (a) the gate is an exact certificate, so a stop
  can never accept a wrong grid and there is no threshold to tune or
  calibrate; (b) the measured comparison of restart sources (symmetry copy,
  resampled y, both) under the same gate and work; (c) the race and restart
  controller in hardware slots with refill; (d) int4 weights made safe by
  the certificate. Claims (b) to (d) hold only as far as the measurements in
  `docs/novelty_experiments.md` support them.

## Weight reuse across positions (added 2026-12-03, for N4)

N4 lets one weight word feed several positions (or channels) of the same
puzzle, and several slots. This is not new as a technique:

* Using one weight for many inputs is ordinary batching: a matrix-matrix
  product in place of a matrix-vector product. Weight-stationary systolic
  arrays (for example the TPU, Jouppi et al. 2017, arXiv 1704.04760) are
  built on it.
* Packing two int8 multiplies that share one operand into one DSP48E2 is
  described by Xilinx (white paper WP486, "Deep Learning with INT8
  Optimization on Xilinx Devices", 2017). Vitis HLS already does this in our
  P2 engines (66 DSPs for 128 MACs per matrix-vector unit).

What N4 adds is only the measurement for TRM on one small FPGA: how far
these standard methods bring the round time toward the point (about 20 ms,
P4) where on-chip stopping matters, and what limits them. We make no novelty
claim for the engine technique itself.
