# Novelty experiments: certified racing, multi-slot engine, stop granularity

Branch `novelty`, written 2026-12-02 (Claude, for Yajat). This file has the
method, the numbers and the limits of experiments P0 to P5. Every number
comes from a file in `results/novelty/` or `reports/`. FPGA time, power and
energy are **estimates** from Vitis HLS synthesis, Vivado place and route and
the Vivado vectorless power model. No board was used.

## Terms

* **Round**: one deep-supervision step. It has T = 3 recursions. Each
  recursion does n = 6 updates of the latent state z and then 1 update of
  the answer state y. So a round has 21 network passes and 3 y updates.
* **Copy**: the same puzzle after a Sudoku symmetry. A symmetry relabels the
  digits, can transpose the grid, and shuffles bands, stacks, and rows or
  columns inside a band or stack. Every copy has exactly one solution, and
  this solution maps back to the solution of the original puzzle.
* **Certificate**: the exact Sudoku checker passes on a copy's answer. The
  checker tests all 27 rows, columns and boxes and every clue. Sudoku-Extreme
  puzzles have one solution, so a certified answer is correct.
* **Certified race**: k copies of one puzzle run side by side. All of them
  stop at the first round in which any copy is certified, and that copy's
  answer is mapped back.
* **Copy-round**: one copy running one round (21 network passes). This is
  the unit of work.
* **Slot**: one puzzle state (y and z) in the accelerator. A multi-slot
  engine holds NS slots and runs them in lockstep with shared weight reads.

## Summary

| Step | Question | Answer (numbers on the 1,000 test puzzles) |
|---|---|---|
| P0 | Is the GPU copy of the int8 hardware exact? | Yes. 320 of 320 compared states match the golden model bit for bit (int4: 32 of 32). |
| P1 | Does a race over symmetry copies help? | Yes. 1 copy: 91.2%. 4 copies: 97.9%. 16 copies: 99.5%. The checker accepted 0 wrong answers in 2.76 M checks. |
| P2 | Can one engine run many slots for almost no extra time? | Yes. The time per round does not change with the slot count. Memory, not time, limits the slot count. |
| P3 | Is a finer check, or a smarter give-up, better? | A check after every y update saves 9% to 16% of passes. A restart with a new copy every 4 rounds gives 94.3% (from 91.2%) at the same work. A violation-based give-up is not better than a fixed limit. |
| P4 | When does on-chip stopping matter? | Only when a round takes less than about 20 ms (Linux host) or 1 ms (bare-metal host). Our engines need 0.46 to 1.04 s per round. |
| GAR | Does our method beat Gated Answer Resampling (GAR, arXiv 2610.16427) at matched work? | Yes, on our int8 model. Restarts with a symmetry copy and the checker gate: 98.6% at 4.9 copy-rounds, 0 wrong answers. GAR as published (resampled y, halting-head gate): 96.6% at 22.3 copy-rounds, 27.7 wrong answers per 1,000. Resampled y with the checker gate: 97.2% at 6.1 copy-rounds. Symmetry + resampled y is no better than symmetry alone. |
| N3 | Does the method carry over to a second task with an exact checker (16 x 16 N-Queens)? | Partly. Racing 8 symmetry copies lifts 96.1% to 100.0% with 0 wrong accepts. But the halting head is already reliable here (about 0 to 1 wrong accept per 1,000), so the checker gate adds safety and saves work against GAR's gate (2.97 vs 16.96 copy-rounds), not accuracy. 234 of 1,200 test solutions also occur in training up to symmetry. |
| N5 | Does the GAR comparison change with 64 retries (extA, seed 0)? | No. GAR's gate stays at 96.7% (33 wrong accepts per 1,000); the checker gate with the same draws gives 98.9% at the same work. Symmetry copies with the checker: 99.7% at 6.0 to 10.2 copy-rounds. |
| N2 | Do the results hold on GAR's own checkpoint (float, GAR's code and pool)? | Partly. The checker gate: 0 wrong accepts and about a third less work than GAR's gate (99.5% at 21.6 against GAR's 99.3% at 33.5, R = 64). Symmetry copies alone do not beat resampled y here (equal at R = 16, -0.4 points at R = 64). Symmetry + resampled y with the checker gate is best: 99.8% at 14.6. |
| N1 | Do the results hold on a second checkpoint (extC)? | Yes. Bit-exact again. Symmetry copies beat resampled y by +2.4 points (check gate, d4: 98.4% against 96.0%). 0 wrong certificates. GAR's gate accepts 6.0 wrong grids per 1,000 (extA: 27.7). int4 with 8 copies: 98.6%. |
| N4 | Can weight reuse across positions bring a round near 20 ms? | Not yet measured. The engine is bit-exact in C simulation for PP = 1 to 16. A cycle model (calibrated to csynth within 0.02% at PP = 1, 4% at PP = 8) estimates 107 ms per round for pe32 PP = 8 as coded, and 32 to 35 ms with a shared MAC array (pe64, PP = 16). pe32 PP = 8 does NOT fit: placement fails (LUT 185% in csynth, 3,980 CLBs needed, 3,196 free). The shared builds are in synthesis. 20 ms needs about 1,100 MACs per cycle. |
| P5 | Is int4 safe with the checker? | Yes. 1 copy falls to 86.3%, but 8 copies give 98.5% (int8: 98.7%; 3 seeds). 0 wrong certificates. int4 frees memory for twice the slots (pe64 with 4 slots fits; with int8 it does not), but energy per correct puzzle does not improve. |

## Method common to all steps

* **Model**: extA checkpoint (`runs/extA/weights.npz`), D = 256, 2 layers,
  T = 3, n = 6, 16 rounds. int8 weights, int16 states. The quantization
  calibration is the same as `golden/stop_rules.py` (8 puzzles, seed 777).
* **Data**: 1,200 puzzles from `data/test.csv`, drawn with seed 31337. The
  first 200 are the validation set. The other 1,000 are the test set. Every
  rule with a free parameter is tuned on the validation set and reported on
  the test set.
* **GPU path** (`experiments/novelty/trm_gpu.py`): it runs the same integer
  arithmetic as the HLS code on an A100. Matrix products use float64. A
  float64 number holds every integer sum of this model exactly, because each
  sum is smaller than 2^53. All other steps use int64. TF32 is off.
* **Traces** (`experiments/novelty/run_traces.py`): for every puzzle, every
  copy and every y update, we save: correct (yes or no), checker pass,
  halting logit q, number of changed cells, number of violated units, number
  of clue mismatches, and the answer mapped back to the original puzzle.
  Copy 0 is the puzzle itself. Copy i uses the random generator
  `default_rng([seed, i])`. Seeds 0, 1 and 2 give three independent sets of
  copies.
* **Raw logs**: `results/novelty/logs/` (HPC3 job output) and
  `reports/trm_multi_*` (HLS, Vivado and power reports).

## P0: baseline and bit-exact GPU path

* **Bit-exact check** (`check_bitexact.py`): 20 test puzzles, 16 rounds. We
  compare y, z, the answer, q and the checker result after every round. Result:
  320 states, 0 mismatches (`results/novelty/bitexact_gpu_vs_golden.json`).
  The golden model needs 135 s for this. The GPU needs 1.4 s.
* **Accuracy by round, 1 copy, int8**: 28.4%, 71.2%, 80.4%, ... 91.2% at
  round 16. Float: 93.7% came from the training-time evaluation (2,000
  puzzles, seed 123, bf16), not from this 1,000-puzzle test split; the
  matched float number on the same split (fp32 numpy, `float_p0.py`,
  `results/novelty/float_p0.json`) is **93.8%** at round 16 (45.0% at round 1),
  so int8 costs 2.6 points. Float with the checker stop: 93.8% at 3.04 rounds
  on average, 0 wrong certificates; the halting head (stop at the first
  q > 0) accepts 9 wrong answers per 1,000.
* **Checker stop**: 91.2% at 3.59 rounds on average. A stop on the checker
  never loses a correct answer, because a certified answer is correct.
* **Wrong certificates**: 0 in all three seeds (2.76 M checker calls).
* **More rounds**: 1 copy for 32 rounds gives 93.5% (91.2% at round 16). No
  puzzle that is correct at round 16 is wrong at round 32. 23 puzzles are
  newly solved.

## P1: certified racing over symmetry copies

**Idea.** A Sudoku symmetry (digit relabel, transpose, band, stack, row and
column shuffles) gives a different input with the same solution after the
inverse map. The model does not see these copies as the same problem, so its
errors on them are partly independent. We run k copies at the same time. All
stop at the first round in which any copy passes the exact checker. Because
the checker is exact, the result is a *Las Vegas* algorithm: the answer is
either correct or "no answer", never a wrong answer.

Results, test set, mean of 3 seeds (`results/novelty/p1_racing.json`, Fig. 6 and 7):

| Copies k | Race accuracy | Mean rounds | p99 rounds | Work (copy-rounds) | Vote after 16 rounds | Vote work |
|---|---|---|---|---|---|---|
| 1 | 91.2% | 3.59 | 16 | 3.6 | 91.2% | 16 |
| 2 | 95.6% | 2.72 | 16 | 5.4 | 91.2% | 32 |
| 4 | 97.9% | 2.13 | 16 | 8.5 | 95.8% | 64 |
| 8 | 98.7% | 1.78 | 16 | 14.3 | 97.8% | 128 |
| 16 | 99.5% | 1.50 | 6.3 | 24.0 | 99.0% | 256 |

* The race is more accurate than a majority vote and uses 5x to 10x less work.
* **Adaptive spawn**: start with 1 copy. If no copy is certified after round
  r, add 15 copies. With r = 4: 99.4% at 8.7 copy-rounds. With r = 6: 99.3%
  at 7.8 copy-rounds. So most of the gain of k = 16 costs about 2x the work of
  one copy.
* **Halting-head race** (stop when q > threshold, threshold tuned on
  validation): about the same accuracy, but it accepts 0.3 to 3.7 wrong
  answers per 1,000 puzzles. The checker race accepts 0.
* **32-round budget** (seed 0, k up to 8): k = 1 goes from 91.2% to 93.5%; k = 4
  from 97.6% to 98.1%; k = 8 from 98.6% to 98.8%. Racing is a better use of
  work than more rounds.

**Prior work (corrected 2026-12-02).** Symmetry copies at inference are
*not* new. 2611.28971 (Appendix J) runs 8 random Sudoku symmetries of each
puzzle and keeps the grid with the highest halting logit (+34.6 points on an
HRM checkpoint). An earlier version of this file said that 2611.28971 used
symmetries at training time; that was wrong. Speed is Confidence
(arXiv 2601.19085) uses digit-permutation test-time augmentation and a
"halt-first" race, which is our race with the halting head as the gate.
What these works do not have is the exact certificate as the gate, the
early stop of all copies at the first certificate, and the hardware. See
`docs/related_work.md` and the GAR section below.

## GAR comparison: resampled y against symmetry copies

**Question.** GAR (Illouz, arXiv 2610.16427) is the closest prior method. After
the standard 16-round pass, the halting head re-opens each puzzle whose
halting logit q is negative. Each retry restarts from the initial state, with
the blank cells of the answer state y replaced by random directions of the
norm of y_init. A retry runs 16 rounds and is accepted when q >= 0. We ask:
on our int8 model and the same 1,000 test puzzles, is a symmetry copy a better
restart source than a resampled y, and is the checker a better gate than the
halting head?

**Method.**

* `trm_gpu.resample_y` follows GAR Algorithm 1, line 6, in the integer
  state format: each blank cell of y gets eps / |eps| x |y_init|
  (eps ~ N(0, I), 256 values), rounded to the int16 state grid. The prefix
  and the given cells keep y_init. z restarts from z_init.
* `run_traces.py --copies 17 --source {y, sym, sym+y}`: copy 0 is the
  standard pass; copies 1 to 16 are 16 independent restart draws (seeds 0,
  1, 2). The three sources: resampled y on the plain puzzle (GAR), a symmetry
  copy with the standard y_init (ours), and a symmetry copy with a resampled
  y (combined). Because a restart carries no state, the first d rounds of a
  copy are exactly a retry of depth d.
* The traces ran on A30 GPUs (the A100 queue was full). Copy 0 and the
  symmetry copies match the earlier A100 traces bit for bit.
* `analyze_gar.py` replays three gates over these traces. **halt** is GAR as
  published: q >= 0 at the end of a block, at most R retries, and a fallback
  to the grid with the highest q. **haltearly** reads q after every round.
  **check** is ours: the exact checker after every round. Work is in
  copy-rounds (one copy, one round), mean per puzzle.

**Results** (mean of 3 seeds; full table in `results/novelty/gar_table.md`;
Fig. 13):

| Method (one slot, R = 16 retries) | Accuracy | Wrong answers accepted per 1,000 | Work (copy-rounds) |
|---|---|---|---|
| Standard pass, 16 rounds, checker stop | 91.2% | 0 | 3.6 |
| GAR as published: resampled y, halting-head gate, 16-round blocks | 96.6% | 27.7 | 22.3 |
| Symmetry copy, halting-head gate, 16-round blocks | 99.5% | 0 | 20.8 |
| Resampled y, checker gate, 16-round blocks | 98.2% | 0 | 12.2 |
| Symmetry copy, checker gate, 16-round blocks | 99.5% | 0 | 7.6 |
| Resampled y, checker gate, 4-round blocks | 97.2% | 0 | 6.1 |
| **Symmetry copy, checker gate, 4-round blocks** | **98.6%** | **0** | **4.9** |
| Symmetry copy + resampled y, checker gate, 4-round blocks | 98.4% | 0 | 5.2 |

| Parallel race, k copies, checker gate, 16 rounds | k = 2 | k = 4 | k = 8 | k = 16 |
|---|---|---|---|---|
| Resampled y | 93.7% (6.1) | 95.6% (10.2) | 97.0% (17.6) | 98.1% (29.7) |
| Symmetry copy | 95.6% (5.4) | 97.9% (8.5) | 98.7% (14.3) | 99.5% (24.0) |
| Symmetry copy + resampled y | 95.3% (5.7) | 97.7% (9.2) | 98.8% (15.3) | 99.4% (26.2) |

(Accuracy, with the work in copy-rounds in brackets.)

Paired differences in accuracy (per puzzle and seed; 95% bootstrap interval,
10,000 resamples):

* Symmetry minus resampled y, checker gate, 4-round blocks, R = 16:
  +1.3 points [+0.8, +1.9], with less work (4.9 against 6.1).
* The same with 16-round blocks: +1.4 points [+0.9, +1.8] (7.6 against 12.2).
* Race with 4 copies: +2.3 points [+1.6, +2.9]. With 16 copies: +1.5 points
  [+1.0, +1.9].
* Combined minus symmetry alone, 4-round blocks: -0.2 points [-0.6, +0.3].
  Adding a resampled y to a symmetry copy does not help.
* Checker gate minus GAR's gate, both with resampled y and 16-round blocks:
  +1.6 points [+1.2, +2.1], at 12.2 against 22.3 copy-rounds.

**Why GAR's gate fails here.** Over all 16 retries of seed 0, the halting
head accepts (q >= 0) 14,658 resampled-y blocks; 1,137 of them (7.8%) are
wrong. For symmetry copies it accepts 14,659 blocks and 7 are wrong (0.05%).
Almost all wrong accepted grids are complete, valid Sudoku grids (0 broken
rows, columns or boxes) that disagree with exactly one clue and differ from
the solution in about 32 cells. The halting head does not see the clue
mismatch. The checker rejects every one of them. A symmetry copy is an input
of the kind the model was trained on (the training data uses the same
augmentations), and its y_init is the standard one; a resampled y is a state
the model never saw in training. This is our explanation, not a tested cause.

**Limits of this comparison.**

* One checkpoint (our extA int8 model, D = 256), not GAR's. GAR reports a
  reliable gate on its own checkpoint (no lost puzzle on Sudoku-Extreme),
  so the wrong-accept rate of the halting head depends on the model.
* Our standard pass is stronger (91.2%) than GAR's (85.9%), so there are
  fewer failures to recover (88 against 141 per 1,000).
* We ran R up to 16, not 64.
* The resampling is quantized to int16. A float run may behave slightly
  differently.
* In hardware, a symmetry copy needs no new data path (the job record
  already carries the digit map and the cell map). A resampled y needs
  81 x 256 int16 values per restart from the host, or an on-chip Gaussian
  generator. Neither is built.

## N3: a second task with an exact checker (16 x 16 N-Queens completion)

Added 2026-12-03. Task: a 16 x 16 board with some queens given (9.2 on
average); place the rest so that every row, column and diagonal has at most
one queen and every row and column has exactly one. Every puzzle has a unique
completion. Exact checker: `experiments/nqueens/nq.py check`. Symmetries: the
8 rotations and reflections of the square (D4). A TRM of the same shape as the
Sudoku model (D = 256, 2 layers, 3 x 6 recursion, 16 rounds), trained 4 hours
on one A30 with 300,000 generated puzzles and random D4 augmentation
(`experiments/nqueens/train_nq.py`), float (bf16) inference. Traces: 8 copies
(copy 0 plain, 7 random D4 copies), 3 seeds, 1,000 test puzzles
(`results/nqueens/`).

* **Overlap:** 0 test puzzles appear in training, but 234 of 1,200 test
  solutions appear as training solutions up to symmetry (with different
  givens). The model may partly recall solutions.
* **One copy:** 96.1% after 16 rounds (61% after round 1).

| Method | Accuracy | Wrong accepts per 1,000 | Work (copy-rounds) |
|---|---|---|---|
| halting head, stop at first q >= 0, no restart | 96.1% | 0 | 2.48 |
| checker, stop at first certificate, no restart | 96.1% | 0 | 2.47 |
| GAR-style halt gate, 16-round blocks, 7 restarts | 100.0% | 0 | 16.96 |
| checker gate, 16-round blocks, 7 restarts | 100.0% | 0 | 2.97 |
| checker gate, 2-round blocks, 7 restarts | 98.9% | 0 | 2.13 |
| halt gate, 2-round blocks, 7 restarts | 98.8% | 1.0 | 2.81 |
| race k = 2 / 4 / 8 (checker) | 98.7% / 99.8% / 100.0% | 0 | 3.35 / 5.02 / 8.74 |

* Symmetry restarts and races recover the 3.9% the single pass misses
  (race k = 8 - k = 1: +3.9 points, 95% interval [+3.2, +4.6]).
* **The halting head is reliable on this task**: it accepts a wrong board only
  with very short blocks (about 1 per 1,000). So on N-Queens the checker gate
  gives no accuracy gain over an early-stopping halting head; its gains are
  the zero-error guarantee and less work than GAR's end-of-block gate (2.97
  against 16.96 copy-rounds at the same 100%).

## N5: GAR comparison with 64 retries (extA)

Added 2026-12-03. Same setup as the GAR comparison above, but 65 draws per
puzzle (R = 64 retries, as in GAR's paper), seed 0 only (one seed; the
R = 16 results above have 3). Sources y and sym. `results/novelty/n5/`.

| Method (block d, R retries) | Accuracy | Wrong accepts per 1,000 | Work |
|---|---|---|---|
| GAR as published (y, halt gate, d16, R64) | 96.7% | 33 | 23.9 |
| y, check gate, d16, R64 | 98.9% | 0 | 23.9 |
| y, check gate, d4, R64 | 98.8% | 0 | 10.2 |
| sym, check gate, d16, R64 | 99.7% | 0 | 10.2 |
| sym, check gate, d4, R64 | 99.7% | 0 | 6.0 |
| race k = 64: y / sym | 98.9% / 99.7% | 0 | 96.4 / 77.5 |

Paired differences (95% bootstrap over puzzles, one seed):

* Checker gate - GAR's gate, same y draws, d16, R64: +2.2 points [+1.3, +3.1]
  at the same work. More retries do not help GAR's gate here (96.6% at R16,
  96.7% at R64), because its wrong accepts grow (27 to 33): it commits wrong
  grids instead of retrying.
* sym - y, checker gate, R64: +0.8 [+0.3, +1.4] (d16) and +0.9 [+0.4, +1.5]
  (d4), with less work.

On extA the symmetry advantage holds at 64 retries (it shrinks from about
+2 points at R16 to about +0.9). On GAR's float checkpoint (N2) it does not.

## N2: GAR's own checkpoint and setting

Added 2026-12-03. We ran GAR's public checkpoint (`TRM-MLP-Sudoku-Extreme.pt`,
huggingface.co/MaximeILL/GAR_ckpts, sha256 b456fbfb...) with the original TRM
code (SamsungSAILMontreal/TinyRecursiveModels at commit c011037, as GAR's
notebook pins) in bf16 on an A30 (`experiments/novelty/gar_ckpt_eval.py`).
This is GAR's own model (hidden size 512, float), not our int8 model.

* **Pool:** GAR's: 1,000 Sudoku-Extreme test puzzles drawn with
  `np.random.default_rng(0)` from the 422,786 test puzzles.
* **GAR's code paths:** the blocks of 16 supervision steps and the y
  resampling (blank cells of z_H set to random directions at the norm of
  H_init) follow `SudokuExtreme_GAR.ipynb`. GAR's self-test passes: a restart
  that resamples nothing replays the standard pass exactly.
* **Draws:** 65 per puzzle (R = 64 retries, as in GAR), 3 seeds, sources y,
  sym and sym+y. One step here is one supervision step (one "copy-round").
* **Environment:** the HPC3 Python env has no einops or pydantic, and we
  installed no packages. Two small stand-ins in `experiments/novelty/gar_ckpt/`
  replace them (einops is used only by attention, which this MLP model does
  not have).

Standard pass: 85.9% after 16 steps. The halting head accepts 1 wrong grid
per 1,000 at step 16.

| Method (block d steps, R retries) | Accuracy | Wrong accepts per 1,000 | Work |
|---|---|---|---|
| **GAR as published** (y, halt gate, d16, R64) | 99.3% | 2.3 | 33.5 |
| y, check gate, d16, R64 | 99.5% | 0 | 21.6 |
| sym, check gate, d16, R64 | 99.1% | 0 | 22.7 |
| **sym+y, check gate, d16, R64** | **99.8%** | 0 | **14.6** |
| sym+y, check gate, d4, R64 | 99.5% | 0 | 10.7 |
| GAR (y, halt gate, d16, R16) | 97.9% | 2.3 | 26.7 |
| y, check gate, d16, R16 | 98.1% | 0 | 14.6 |
| sym, check gate, d16, R16 | 98.3% | 0 | 13.6 |
| sym+y, check gate, d16, R16 | 99.1% | 0 | 11.4 |
| race k = 4: y / sym / sym+y | 94.4% / 95.2% / 96.0% | 0 | 13.1 / 11.7 / 12.4 |

Paired differences (95% bootstrap interval over puzzle x seed;
`results/novelty/n2/gar_table.md`, `extra_paired.txt`):

* Checker gate - GAR's halt gate, same y draws, d16, R64: +0.20 points
  [+0.07, +0.37] with 36% less work (21.6 against 33.5).
* sym+y with the checker gate - GAR, R64: +0.47 points [+0.20, +0.77] with
  56% less work (14.6 against 33.5).
* sym - y, checker gate, d16, R16: +0.20 [-0.27, +0.67] (no difference).
  At R64: -0.43 [-0.73, -0.13] (d16) and -1.30 [-1.80, -0.80] (d4):
  **symmetry alone is worse than resampled y on this model at many retries.**
* sym+y - y, checker gate: +1.03 [+0.57, +1.50] at d16 R16; +0.27 [+0.07, +0.50] at d16 R64.

What this means:

* **The checker gate replicates on GAR's model:** 0 wrong accepts, higher or
  equal accuracy, and about a third less work than GAR's halting-head gate.
  GAR's gate accepts few wrong grids on this float model (2.3 per 1,000), so
  the accuracy gain is small.
* **The restart-source result does not fully replicate.** On our two int8
  models, symmetry copies beat resampled y (+1.3 to +2.4 points). On GAR's
  float model they are equal at 16 retries and worse at 64 retries. The best
  source on GAR's model is the combination (symmetry copy and resampled y).
  A likely reason: a symmetry copy of a puzzle is still the same puzzle, so
  after many retries the model fails on the same hard puzzles, while y
  resampling also changes the start state. We have not tested this.

## N1: second checkpoint (extC)

Added 2026-12-03. extC is a second Sudoku-Extreme model, trained like extA
with another seed (float accuracy 92.3% after 16 rounds, EMA weights). Same
int8 quantization, same 1,000 test puzzles, same scripts
(`results/novelty/extC/`, logs in `results/novelty/logs/hpc3/n1-*.out`).

* **Bit-exact GPU path.** 320 of 320 int8 states and 32 of 32 int4 states
  match the golden model.
* **One copy (int8):** 90.8% after 16 rounds (extA: 91.2%).

GAR comparison on extC (3 seeds, 16 retries; work in copy-rounds):

| Method | Accuracy | Wrong accepts per 1,000 | Work |
|---|---|---|---|
| GAR as published (y, halt gate, d16) | 97.0% | 6.0 | 26.6 |
| y, check gate, d16 | 97.3% | 0 | 14.2 |
| y, check gate, d4 | 96.0% | 0 | 6.9 |
| sym, halt gate, d16 | 99.1% | 3.3 | 21.5 |
| sym, check gate, d16 | 99.4% | 0 | 8.5 |
| sym, check gate, d4 | 98.4% | 0 | 5.2 |
| sym+y, check gate, d4 | 98.6% | 0 | 5.1 |
| race k = 4: sym / y | 97.2% / 94.8% | 0 | 9.2 / 10.5 |

Paired differences (95% bootstrap interval over puzzle x seed):

* sym - y, check gate, d4: +2.40 points [+1.77, +3.07], with less work (5.2 against 6.9).
* sym - y, race k = 4: +2.40 points [+1.77, +3.03].
* sym+y - sym, check gate, d4: +0.13 points [-0.27, +0.53] (no gain).
* check gate - halt gate (GAR), y source, d16: +0.33 points [+0.13, +0.57] at about half the work (14.2 against 26.6).

int4 on extC: 1 copy 84.4%, 8 copies 98.6%, 16 copies 99.5%; 0 wrong
certificates in 921,600 checks (extA int4: 86.3%, 98.6%, 99.1%).

**What replicates.** Symmetry copies beat resampled y on both models
(+1.3 to +2.4 points at matched or lower work). The checker gate accepts no
wrong grid and needs less work. int4 with an 8-copy race matches int8.
**What changes.** On extC the halting head accepts fewer wrong grids (6.0
per 1,000 with resampled y, against 27.7 on extA), so the accuracy gap of the
checker gate over GAR's gate is small on extC (+0.3 points); the work saving
stays (about 2x).

## P2: multi-slot engine

**Design** (`hls/src/trm_multi.cpp`). The engine holds NS slots. Each slot
has its own y, z, embedding tables and LUTs. The engine reads each weight
word once and multiplies it into all NS slots in the same cycle. Each slot
has its own checker and stop unit. A controller reloads a slot as soon as it
stops (refill). In race mode, the first certificate of a group stops the
other copies of that group, and the controller skips queued copies of a
group that is already certified. `experiments/novelty/ref_controller.py`
is the Python reference. The HLS C simulation matches it exactly for a
random-weight case and for a real extA case with a race.

**Place and route** (KR260 part xck26-sfvc784-2LV-c, 5 ns target,
`results/novelty/p2_hw_table.md`, Fig. 8). Power is the Vivado vectorless
estimate.

| Config | Time per round | Clock | Power (est.) | J per slot-round (est.) | LUT | DSP | BRAM18 | URAM |
|---|---|---|---|---|---|---|---|---|
| pe32, NS 1 | 0.80 s | 200 MHz | 0.84 W | 0.67 | 20% | 10% | 36% | 75% |
| pe32, NS 2 | 0.80 s | 200 MHz | 1.20 W | 0.48 | 29% | 20% | 74% | 75% |
| pe32, NS 4, states in URAM | 0.99 s | 163 MHz | 1.14 W | 0.28 | 49% | 40% | 51% | 100% |
| pe64, NS 1 | 0.46 s | 200 MHz | 1.06 W | 0.49 | 30% | 15% | 58% | 100% |
| pe64, NS 2 | 0.46 s | 200 MHz | 1.07 W | 0.25 | 45% | 29% | 96% | 100% |
| pe32, NS 4, URAM, int4 weights | 1.04 s | 154 MHz | 1.31 W | 0.34 | 49% | 14% | 52% | 62% |
| pe32, NS 8, URAM, int4 weights | 1.17 s | 138 MHz | 3.61 W | 0.53 | 95% | 29% | 83% | 88% |
| pe64, NS 4, URAM, int4 weights | 0.59 s | 159 MHz | 1.50 W | 0.22 | 71% | 16% | 50% | 81% |

* One network pass takes the same number of cycles for every NS (7.57 M at
  pe32, 4.34 M at pe64). A slot costs memory and DSPs, not time.
* Without URAM, NS = 4 needs 122% of BRAM. NS = 8 needs 234% of BRAM (or 125%
  of URAM with the URAM option). pe64 with NS = 4 needs 122% of BRAM.

**Scheduler simulation** (`sched_sim.py`, Fig. 9). It replays the
certificate round of every test puzzle and copy through the same controller
as the hardware. FPGA time is cycles / clock. FPGA energy is estimated power
x time. A100 energy is the *measured* bf16 energy per puzzle-round
(`results/bench_hpc3.jsonl`) x the simulated schedule.

| Platform and policy | Accuracy | Correct puzzles/s | Energy per correct puzzle |
|---|---|---|---|
| FPGA pe64 NS 2, static batch | 91.2% | 0.76 | 1.41 J (est.) |
| FPGA pe64 NS 2, refill | 91.2% | 1.11 | 0.97 J (est.) |
| FPGA pe32 NS 4, static batch | 91.2% | 0.47 | 2.41 J (est.) |
| FPGA pe32 NS 4, refill | 91.2% | 1.02 | 1.11 J (est.) |
| FPGA pe32 NS 4, race k = 4 | 97.9% | 0.47 | 2.44 J (est.) |
| FPGA pe32 NS 4, one puzzle at a time, 1 copy | 91.2% | 0.26 | 4.41 J (est.) |
| FPGA pe32 NS 4, one puzzle at a time, 4 copies | 97.9% | 0.47 | 2.44 J (est.) |
| A100 batch 1 | 91.2% | 26 | 3.64 J |
| A100 batch 64, static | 91.2% | 205 | 1.25 J |
| A100 batch 64, compaction | 91.2% | 268 | 0.64 J |
| A100 batch 64, refill | 91.2% | 809 | 0.30 J |
| A100 batch 1,000, refill (= compaction at this size) | 91.2% | 1,111 | 0.26 J |

The A100 refill rows were corrected on 2026-12-03 (audit finding C): the
simulation now runs refill as a closed queue, round by round, like the FPGA
controller (each step runs the puzzles in the B slots; fewer in the tail).
Before, it charged ceil(work / B) full-batch steps and ignored the tail
(4 steps at B = 1,000). Batch 64 refill moves from 915 to 809 correct
puzzles/s and from 0.28 to 0.30 J; batch 1,000 moves from 1,098 to 1,111
puzzles/s and from 0.25 to 0.26 J. No FPGA-vs-GPU statement changes.

* Refill halves the FPGA energy per correct puzzle (pe32 NS 4: 2.41 J to
  1.11 J), because static batches wait for their slowest puzzle.
* When only one puzzle is waiting, the idle slots still use power. Racing
  copies in those slots raises accuracy from 91.2% to 97.9% and lowers the
  energy per correct puzzle from 4.41 J to 2.44 J. This is the clearest case
  for racing in hardware.
* **Honest comparison.** Refill and compaction help the GPU by a similar
  factor. The FPGA beats only small-batch GPU use (batch 1: 3.64 J). The A100
  is 100x to 1,000x faster per round. The contribution is the controller
  (per-slot certificate stop, refill and race in hardware), not an energy win.

## N4: multi-position weight reuse (speed engine)

Added 2026-12-03. **All times in this section are estimates** (cycle model or
csynth cycles; no routed clock, no board). Synthesis status: pe32 PP = 8 (as
coded) synthesized and failed placement (LUT-limited, see below); the two
shared-array builds are running on balboa (reached through HPC3 with
`SSH_OPTS="-J hpc3"`, because the UCI VPN was off).

**Problem.** In the P2 engine, each weight word feeds NS slots. One round
still takes 91 M cycles (pe64) because the network is applied to one
position (channel mixing) or one channel (token mixing) at a time, and each
of those re-reads every weight. P4 showed that on-chip stopping matters only
when a round takes less than about 20 ms.

**Design** (`hls/src/trm_multi.cpp`, option `-DTRM_PP=PP`). A *lane* is one
input vector of a matrix-vector product. With PP > 1, each slot gives PP
lanes: PP positions in channel mixing, PP channels in token mixing. Each
weight word then feeds NS x PP x PE multiply-accumulates (MACs) in one
cycle. Example: PP = 8 and PE = 64 give 512 MACs per weight fetch for one
slot. Channel mixing has 97 positions, so the last group is partial (97 =
6 x 16 + 1 for PP = 16); its spare lanes compute on a repeated position and
are not written back. The slot state is split into PP x PP banks so that
both access patterns read one value per bank per cycle.

A second option, `-DTRM_SHARED`, puts token mixing and channel mixing on
**one** MAC array and one set of element-wise units. The csynth reports of
P2 show that HLS builds one MAC array per matrix-vector call site (four
sites), although only one works at a time. So the shared option should need
about a quarter of the MAC DSPs.

**Bit-exactness (C simulation, local clang).** Every configuration below
matched the golden records exactly (`results/novelty/logs/n4_csim.txt`):

* random-weight case: (NS, PP) = (1, 1), (2, 1), (4, 1), (2, 4), (4, 4),
  (2, 8), (1, 16), pe32 (1, 8), and the shared option at (2, 1), (2, 4),
  (2, 16) and pe64 (1, 16);
* int4 weights: NS = 4 with PP = 8, with and without `TRM_SHARED`;
* trained extA model, race mode (certify, kill, skip, mapped-back answer):
  NS = 2 with PP = 1, 8, and with `TRM_SHARED` at PP = 1, 4, 16.

**Cycle model** (`experiments/novelty/n4_cycle_model.py`). It adds the loop
trip counts of one network pass and the fixed loop overheads read from the
P2 csynth reports. For PP = 1 it reproduces csynth within 0.02% (pe32 NS 1,
pe64 NS 1, pe64 NS 2). DSP counts use the P2 reports: two int8 MACs that
share a weight pack into one DSP, plus about 46 DSPs per lane for requant
and RMSNorm (23 per lane in the shared option; this value is a guess). The
K26 has 1,248 DSPs. One round is 4.35 G MACs per slot.

| PE | NS | PP | Cycles per round | ms per round at 200 MHz (est.) | at 150 MHz (est.) | MAC use | DSP, as coded (est.) | DSP, shared (est.) |
|---|---|---|---|---|---|---|---|---|
| 64 | 1 | 1 (P2) | 91.4 M | 457 | 610 | 74% | 174 | 55 |
| 32 | 1 | 8 | 21.4 M | 107 | 143 | 79% | 880 | 312 |
| 64 | 1 | 4 | 23.8 M | 119 | 159 | 71% | 696 | 220 |
| 64 | 1 | 8 | 12.6 M | 63 | 84 | 68% | 1,392 (too many) | 440 |
| 64 | 1 | 16 | 6.9 M | 35 | 46 | 61% | 2,784 (too many) | 880 |
| 64 | 1 | 16, add loop x16 | 6.5 M | 32 | 43 | 66% | 2,784 (too many) | 880 |
| 64 | 1 | 32, add loop x32 | 3.6 M | 18 | 24 | 59% | 5,568 (too many) | 1,760 (too many) |

How close does it get to 20 ms per round?

* **As coded**, the fastest configuration within the DSP budget is pe32 with
  PP = 8: about 107 ms per round (model). **It does not fit the device**
  (synthesis and place-and-route on balboa, 2026-12-03,
  `reports/trm_multi_pe32_ns1_pp8`): csynth gives 1,044,801 cycles per network
  pass (model: 1.00 M, 4% low), so about 22.2 M cycles = 111 ms per round at
  200 MHz (estimate; no routed clock), and 856 DSPs (68%); but csynth also
  estimates 185% of the LUTs and 102% of the BRAM, and placement fails (it
  needs 3,980 CLBs, 3,196 are free). The limit at PP = 8 as coded is logic
  (LUTs for the per-lane arrays and their multiplexers, built twice: once for
  token mixing, once for channel mixing), not DSPs.
* **With the shared MAC array**, pe64 with PP = 16 stays within the DSP budget
  (about 880 DSPs, model) and would give about 32 to 35 ms per round at
  200 MHz. Its synthesis is running (the first attempt stopped at HLS error
  214-247, "pointer selection"; fixed in 4b28a1f). Whether it fits in LUTs is
  not known yet; given the pe32 PP = 8 result, LUTs are the main risk.
* **20 ms needs about 1,100 MACs per cycle at full use.** The floor with all
  1,248 DSPs packed (2 MACs each), 100% use and 200 MHz is 8.7 ms. In
  practice the MAC use falls as PP grows (66% at PP = 16).

What limits it (in order):

0. **LUTs (measured).** pe32 PP = 8 as coded needs about 125% of the
   device's logic blocks. Wide lanes cost logic, not only DSPs.
1. **DSPs.** One MAC array per call site wastes 3/4 of the MAC DSPs; the
   shared option removes this. After that, the element-wise units
   (requant, SwiGLU product, RMSNorm) cost about 23 to 46 DSPs per lane and
   become the main DSP cost at PP = 16.
2. **Element-wise loops run in series with the MACs.** Gather, activation,
   requant, residual, RMSNorm and scatter take 20% to 28% of each group's
   cycles. They do not shrink with PP. Overlapping them with the next
   group's MACs (dataflow) is the next step.
3. **Lane waste in channel mixing.** 97 positions in groups of 16 leave 15
   of 112 lanes idle (13%). Groups of 25 or 33 would waste less, but token
   mixing needs PP to divide 256, so the two blocks would need different PP.
4. **Clock.** P2 engines with many lanes routed at 138 to 163 MHz. A wide
   design may not close 200 MHz. At 150 MHz, pe64 PP = 16 is about 43 ms.
5. **State banking.** PP x PP banks per state (256 for PP = 16) may use many
   LUTs or BRAMs. A skewed layout (bank = (position + channel) mod PP) needs
   only PP banks; it is not implemented.

Synthesis runs: `scripts/launch_n4.sh` runs pe32 NS 1 PP 8 (as coded),
pe64 NS 1 PP 8 shared, and pe64 NS 1 PP 16 shared, with C-sim, synthesis and
place-and-route. `scripts/collect_multi.py` reads the
reports.

## P3: stop granularity, violation give-up and restarts

**(a) Check after every y update.** A round has 3 y updates. The checker can
run after each one instead of once per round (Fig. 10a). Network passes per
puzzle, mean over 3 seeds (`results/novelty/p3.json`; corrected 2026-12-03:
the table showed seed 0 only):

| Copies | Once per round | After every y update | Saving |
|---|---|---|---|
| 1 | 75.4 | 68.9 | 9% |
| race, 4 | 179.1 | 155.8 | 13% |
| race, 16 | 503.9 | 422.1 | 16% |

Accuracy does not change. The saving grows with k because the race stops at
the earliest certificate of any copy.

**(b) Violation give-up.** The checker can also count violated units
(rows, columns and boxes that are not a permutation of 1..9). The rule "give
up when the count has not dropped for m rounds" was tuned on validation. On
test it is about equal to a fixed round limit at the same accuracy loss (for
example, 1-point loss: violation rule 3.31 rounds, fixed limit G = 11 3.10
rounds). This is a negative result: the violation trajectory does not predict
failure better than the round count.

**(c) Restarts (one slot).** Instead of 16 rounds on one copy, give up after
c rounds and start a new copy. Mean of 3 seeds:

| Policy | Accuracy | Mean rounds |
|---|---|---|
| 1 copy, 16 rounds | 91.2% | 3.59 |
| Budget 16, new copy every 4 rounds | 94.3% | 3.43 |
| Budget 16, new copy when violations do not drop for 3 rounds | 94.1% | 3.44 |
| 1 copy, 32 rounds | 93.5% | 4.82 |
| Budget 32, new copy every 3 rounds | 97.0% | 4.19 |

A restart gives +3.1 points for less work, with one slot. It is the race in
time instead of in space. The violation trigger is not better than a fixed
period.

**(d) Hardware cost of the violation counter.** `hls/src/check_viol.h` counts the violated units
with a popcount of the 27 unit masks. Its C simulation matches the Python
count on 201 cases (`experiments/novelty/make_viol_tb.py`). Place and route,
same flow and part as the plain checker (`reports/top_check_viol`,
`reports/top_sudoku_check_impl`):

| Checker | LUT | FF | DSP / BRAM | Latency | Post-route period |
|---|---|---|---|---|---|
| Plain (pass or fail) | 447 | 330 | 0 | 90 cycles | 2.82 ns |
| With violation count | 379 | 340 | 0 | 93 cycles | 2.51 ns |

The count costs 3 cycles and 10 flip-flops. The LUT difference is inside the
normal variation of synthesis. So the counter is almost free, but (b) and (c)
show it gives no gain over a fixed limit. We keep it as an optional output.

## P4: host-decided versus on-chip stopping (model, H3)

`experiments/novelty/p4_h3_model.py`, `results/novelty/p4_h3_table.md`, Fig. 11.

* A host-decided stop stalls the engine for: interrupt latency + AXI-Lite
  reads + software decision + AXI-Lite writes. An on-chip stop costs 90 cycles
  (the checker).
* Interrupt latency on Zynq UltraScale+: 0.232 us best case and about 8.6 us
  worst case (Horst et al., CPS-IoTBench 2020, arXiv 2009.00506, ZCU102). The
  AXI-Lite access time (0.2 us) and the Linux user-space time (20 us or
  200 us) are **assumptions**.
* Built engines (0.46 to 1.04 s per round): the host stop costs less than
  0.15% in every case.
* Proposal target (2.3 ms per round): Linux at 200 us costs 8.6% (once per
  round) or 26% (every y update). Bare-metal costs 0.08% to 0.56% once per
  round, but 0.23% to 1.69% at every y update (best / worst interrupt
  latency). (Corrected 2026-12-03: this line said "at most 0.6%", which holds
  only for once-per-round stops.)
* A host stop costs 1% extra time when decisions come every 0.18 ms
  (bare-metal best) to every 20 ms (Linux at 200 us).

**Claim for the paper.** On-chip stopping matters for engines that are
20x to 50x faster than ours, or for fine-grained (y-update) stops with a Linux
host. The paper should state H3 as a condition, not as a measured result.

## P5: int4 weights with the checker

* Per-channel symmetric int4 weights for the SwiGLU layers (`quant_weight(W, qmax=7)`), post-training,
  no fine-tuning. The GPU path is bit-exact with the int4 golden model
  (32 of 32 states, `bitexact_gpu_vs_golden_int4.json`).
* Accuracy, mean over 3 seeds of copies, 1,000 test puzzles (Fig. 12;
  `results/novelty/p5_int4_3seeds.txt`; updated 2026-12-03, before: seed 0 only):

| Copies k | int8 race | int4 race | int4 mean rounds |
|---|---|---|---|
| 1 | 91.2% | 86.3% | 4.44 |
| 2 | 95.6% | 92.9% | 3.30 |
| 4 | 97.9% | 96.4% | 2.55 |
| 8 | 98.7% | 98.5% | 2.00 |
| 16 | 99.5% | 99.2% | 1.70 |

* Wrong certificates with int4: 0 in 2.76 M checks (3 seeds). The halting head, used as "stop at the
  first round where q > 0", accepts 14 wrong answers out of 1,000 with int4
  (17 with int8). If q is read only at round 16, it accepts 4 wrong answers
  with int4 and 0 with int8 (seed 0 copy 0; the copy-0 pass is the same for every seed).
* So the checker makes a cheaper, less accurate model safe, and racing
  recovers the accuracy: int4 with 8 copies (98.5%) is within 0.2 points of int8 with 8 copies (98.7%).
* Hardware (pe32, NS 4, URAM states): URAM falls from 64 to 40 blocks, DSPs
  from 500 to 180. With int4 weights, pe32 with 8 slots and pe64
  with 4 slots fit on the device after place and route. With int8 weights
  neither fits. pe64 with 4 slots has the lowest estimated energy per
  slot-round of all builds (0.22 J). pe32 with 8 slots uses 95% of the LUTs,
  and its estimated power rises to 3.61 W.
* **Energy per correct puzzle does not improve** (scheduler simulation with
  the int4 certificate rounds): pe64 NS 4 int4 with refill needs 1.14 J at
  86.3% accuracy, against 0.97 J at 91.2% for pe64 NS 2 int8. One puzzle at a
  time with 4 racing copies: 96.4% at 2.33 J (int4, pe64 NS 4, 3 seeds) against 95.6%
  at 1.40 J with 2 copies (int8, pe64 NS 2). The lower accuracy of int4 uses
  up the gain from more slots. int4 is useful when the goal is more copies
  per chip (more accuracy per puzzle in one pass), not lower energy.

## Limits

* **No board.** All FPGA time, power and energy numbers are estimates from
  HLS, Vivado place and route and the vectorless power model. Real power
  depends on switching activity and can differ by a large factor.
* The cycle count per round adds a margin of NS x 100 cycles for the
  controller. The load time per job comes from the HLS report.
* The A100 schedule is simulated from measured per-round cost at each batch
  size. We did not run the refill policy on the GPU.
* int4 is post-training quantization only. Fine-tuning may change the numbers.
* One model (extA) and one dataset (Sudoku-Extreme test split). The halting
  head of extA is very strong (AUC 0.99997), so the checker's safety margin
  over the halting head is small in absolute terms (0.3 to 3.7 wrong answers
  per 1,000).
* The Linux interrupt-to-user-space time is an assumption, not a measurement.
* The literature check on inference-time symmetry racing is not complete.

## Novelty claims we can make (restated 2026-12-02, after the GAR comparison)

Prior work already has: symmetry test-time augmentation with selection by
the halting head (2611.28971, Speed is Confidence), a halt-first race
(Speed is Confidence), and gated restarts with a resampled answer state
(GAR). We therefore claim only the following, each with its evidence:

1. **(a) Exact-certificate gating.** The gate is the Sudoku checker, run
   after every round. It accepted 0 wrong grids in all runs (2.76 M checks in
   P1, and every GAR-comparison run). It has no threshold. On our model,
   GAR's halting-head gate accepts 27.7 wrong grids per 1,000 puzzles with
   resampled y. The checker gate also stops inside a block, which cuts work:
   98.2% at 12.2 copy-rounds against GAR's 96.6% at 22.3 (same restart source).
2. **(b) Symmetry copies as a restart source (weakened 2026-12-03 after N1
   and N2).** On our two int8 models (extA, extC), a symmetry copy beats a
   resampled y at matched work and the same gate (+1.3 to +2.4 points), and
   combining the two adds nothing. On GAR's float checkpoint, symmetry alone
   is equal to resampled y at 16 retries and worse at 64 (-0.4 points); the
   combination is best there (99.8% at 14.6 copy-rounds against GAR's 99.3%
   at 33.5). The claim is therefore: symmetry copies are a useful restart
   source, best combined with y resampling; which one is better alone
   depends on the model.
3. **(c) Race and restart in hardware slots with refill.** The multi-slot
   engine runs copies in lockstep with shared weight reads, stops each slot
   on its own certificate, kills the other copies of a solved puzzle and
   refills the slot. C simulation matches the reference controller exactly.
   Time, power and energy are estimates (no board).
4. **(d) int4 safety by certificate.** With int4 weights, single-copy
   accuracy falls to 86.3%, the checker still accepts 0 wrong grids, and an
   8-copy race gives 98.6% (equal to int8).

Dropped or weakened claims:

* "Racing symmetry copies at inference is new": dropped (2611.28971,
  Speed is Confidence).
* "Restarts with a new copy are new": weakened to the comparison of restart
  sources in (b); gated restarts are GAR's.
* The H3 model (P4) stays a model, not a result.

## How to reproduce

All commands run from the repository root. GPU steps ran on one HPC3 A100
(`scripts/hpc3_gpu.sbatch`); HLS steps ran on balboa with Vitis 2026.1.

```bash
python3 experiments/novelty/check_bitexact.py --weights runs/extA/weights.npz --data data/test.csv --out results/novelty/bitexact_gpu_vs_golden.json
python3 experiments/novelty/run_traces.py --weights runs/extA/weights.npz --data data/test.csv --seed 0 --copies 16 --out results/novelty/traces_k16_seed0.npz
python3 experiments/novelty/run_traces.py --weights runs/extA/weights.npz --data data/test.csv --seed 0 --copies 16 --wbits 4 --out results/novelty/traces_int4_k16_seed0.npz
python3 experiments/novelty/analyze_racing.py
python3 experiments/novelty/analyze_p3.py
python3 experiments/novelty/run_traces.py --weights runs/extA/weights.npz --data data/test.csv --seed 0 --copies 17 --source y --out results/novelty/traces_y_k17_seed0.npz   # also --source sym, sym+y; seeds 0-2
python3 experiments/novelty/analyze_gar.py > results/novelty/gar_table.md
NS=4 EXTRA_CFLAGS="-DTRM_NS=4 -DTRM_MV_PE=32 -DTRM_STATE_URAM" REMOTE_DIR=trm-multi-pe32-ns4-uram REPORT=trm_multi_pe32_ns4_uram scripts/remote_hls.sh trm_multi "csim synth impl"
python3 scripts/collect_multi.py > results/novelty/p2_hw_table.md
python3 experiments/novelty/sched_sim.py > results/novelty/p2_sched_table.md
python3 experiments/novelty/p4_h3_model.py > results/novelty/p4_h3_table.md
python3 docs/figures/make_figures_novelty.py
```
