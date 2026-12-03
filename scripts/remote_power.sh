#!/bin/sh
# Vivado power estimate for a top that was run with STEPS including "impl".
#   scripts/remote_power.sh <top> [host]
TOP=${1:-trm_top}; HOST=${2:-balboa}
REMOTE_DIR=${REMOTE_DIR:-trm-stop-fpga}; REPORT=${REPORT:-$TOP}   # as in remote_hls.sh
cd "$(dirname "$0")/.."
scp -q $SSH_OPTS scripts/power.tcl "$HOST:$REMOTE_DIR/scripts/power.tcl"
cat <<REMOTE | ssh $SSH_OPTS "$HOST" bash
cd $REMOTE_DIR
[ -f "\$HOME/.Xilinx/Xilinx.lic" ] && export XILINXD_LICENSE_FILE="\$HOME/.Xilinx/Xilinx.lic"
source /ecelib/eceware/xilinx_2026.1/2026.1/Vivado/settings64.sh >/dev/null
DCP=\$(ls build/hls_$TOP/sol1/impl/verilog/project.runs/impl_1/*_routed.dcp | head -1)
mkdir -p build/power_$TOP && cd build/power_$TOP
vivado -mode batch -nojournal -nolog -source ../../scripts/power.tcl -tclargs ../../\$DCP power.rpt > vivado.out 2>&1
grep -E "Total On-Chip Power|Dynamic \(W\)|Device Static|Confidence Level|ERROR" power.rpt vivado.out | head
REMOTE
mkdir -p reports/$REPORT/power
scp -q $SSH_OPTS "$HOST:$REMOTE_DIR/build/power_$TOP/power*.rpt" reports/$REPORT/power/
