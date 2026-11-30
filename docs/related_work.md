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
