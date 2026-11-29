#!/bin/bash
# Runs on the server (called by remote_hls.sh): source Vitis and run one top.
#   bash scripts/vitis_run.sh <top> "<steps>" [src] [tb] [argv]
# Uses Vitis HLS 2023.1 if installed, else the 2026.1 unified install
# (balboa moved to 2026.1 on 2026-11-20; vitis_hls is replaced by vitis-run).
TOP=$1; STEPS=$2; SRC=$3; TB=$4; ARGV=$5
OLD=/ecelib/eceware/xilinx_2023.1/Vitis/2023.1/settings64.sh
NEW=/ecelib/eceware/xilinx_2026.1/2026.1/Vitis/settings64.sh
mkdir -p build
export TOP STEPS SRC=${SRC:-units_top.cpp} TB=${TB:-tb_units.cpp} ARGV=${ARGV:-build/vectors}
if [ -f "$OLD" ]; then
  source "$OLD" >/dev/null
  vitis_hls -f scripts/hls_unit.tcl > build/hls_$TOP.log 2>&1
else
  # 2026.1 needs a node-locked license (free BASIC tier). scripts/install_license.sh puts it here.
  [ -f "$HOME/.Xilinx/Xilinx.lic" ] && export XILINXD_LICENSE_FILE="$HOME/.Xilinx/Xilinx.lic"
  source "$NEW" >/dev/null
  vitis-run --mode hls --tcl scripts/hls_unit.tcl --work_dir build/vitis_work_$TOP > build/hls_$TOP.log 2>&1
fi
rc=$?
grep -E 'ERROR|PASS|FAIL|CSIM done|Finished C synthesis|Estimated|co-simulation finished|Total elapsed' build/hls_$TOP.log | tail -25
exit $rc
