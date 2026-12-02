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

<!-- RESULTS -->
