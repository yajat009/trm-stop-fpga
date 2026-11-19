#!/bin/bash
# Runs on the server (called by remote_hls.sh): source Vitis and run one unit.
#   bash scripts/vitis_run.sh <top> "<steps>" [src] [tb] [argv]
TOP=$1; STEPS=$2; SRC=$3; TB=$4; ARGV=$5
source /ecelib/eceware/xilinx_2023.1/Vitis/2023.1/settings64.sh >/dev/null
mkdir -p build
TOP=$TOP STEPS="$STEPS" SRC=${SRC:-units_top.cpp} TB=${TB:-tb_units.cpp} ARGV=${ARGV:-build/vectors} vitis_hls -f scripts/hls_unit.tcl > build/hls_$TOP.log 2>&1
rc=$?
grep -E 'ERROR|PASS|FAIL|CSIM done|Finished C synthesis|Estimated|Total elapsed' build/hls_$TOP.log | tail -25
exit $rc
