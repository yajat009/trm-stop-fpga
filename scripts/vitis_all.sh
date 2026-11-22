#!/bin/sh
# Full Vitis regression on the EECS server: C-sim + synthesis of every unit
# top and of trm_top, plus C/RTL co-simulation of the small unit tops.
# Writes a one-line summary per top to build/vitis_all.txt.
cd "$(dirname "$0")/.."
OUT=build/vitis_all.txt
: > $OUT
for t in top_sudoku_check top_stop_unit top_rmsnorm top_rmsnorm_tok top_matvec top_swiglu; do
  rm -rf reports/$t
  if scripts/remote_hls.sh $t "csim synth cosim" > build/remote_$t.out 2>&1; then rc=ok; else rc=FAIL; fi
  echo "$t: $rc | $(grep -E 'PASS|FAIL' build/remote_$t.out | head -1) | $(grep -o 'Estimated Fmax: [0-9.]* MHz' build/remote_$t.out) | cosim: $(grep -oE 'C/RTL co-simulation finished: (PASS|FAIL)' reports/$t/hls_$t.log | head -1)" >> $OUT
done
rm -rf reports/trm_top
if scripts/remote_hls.sh trm_top "csim synth" > build/remote_trm_top.out 2>&1; then rc=ok; else rc=FAIL; fi
echo "trm_top: $rc | $(grep -E 'PASS|FAIL' build/remote_trm_top.out | head -1) | $(grep -o 'Estimated Fmax: [0-9.]* MHz' build/remote_trm_top.out)" >> $OUT
cat $OUT
