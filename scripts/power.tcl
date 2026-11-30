# Vectorless power estimate of a routed checkpoint (default activity rates).
#   vivado -mode batch -source scripts/power.tcl -tclargs <routed.dcp> <out.rpt>
set dcp [lindex $argv 0]
set out [lindex $argv 1]
open_checkpoint $dcp
report_power -file $out
report_utilization -file [file rootname $out]_util.rpt
