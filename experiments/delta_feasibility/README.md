# Delta (skip-unchanged) datapath: feasibility probe

Throwaway scaffolding written by Claude on 2026-11-22 to answer one
question before you commit to the change-driven engine: does a
skip-unchanged matrix-vector kernel synthesize in Vitis HLS, and what does
it cost next to the dense engine? This is **not** the contribution-path
code. Your own delta kernel (weeks 2 to 3 of the plan) should be written
from scratch. Use this only as a measuring stick.

* `delta_matvec.h`: delta encoder (compares each int8 input with the value
  last sent and passes on only changes larger than a threshold) and a
  column-update kernel `y += W[:, i] * delta_i`, PE outputs per cycle.
* `delta_top.cpp`: synthesizable tops for 256 -> 768 (channel-mix gate/up
  shape) at PE = 32 and PE = 64.
* `tb_delta.cpp`: checks that threshold 0 gives exactly the dense result,
  and that with a threshold the accumulator always equals `W * last_sent`
  (the skipped changes are not lost, only delayed).
* `change_rate.py`: measures how many int8 matmul inputs change between
  consecutive calls of the same kind in the int8 golden model.

Results are in `RESULTS.md`.
