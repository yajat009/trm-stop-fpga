# Vivado block design and bitstream for the TRM accelerator on the KR260.
# Run from the repo root after board/hls_export.tcl:
#   vivado -mode batch -source board/kr260_bd.tcl -tclargs trm_top
# Needs the KR260 board files (Vivado 2023.1 ships them; otherwise install them
# from the Xilinx board store: xhub::install [xhub::get_xitems *kr260*]).
# Output: build/kr260_<top>/trm_kr260.bit and trm_kr260.hwh (PYNQ needs both,
# with the same base name).
#
# Block design:
#   Zynq UltraScale+ PS (KR260 preset)
#     M_AXI_HPM0_FPD -> AXI interconnect -> s_axi_control of the HLS IP (registers)
#     S_AXI_HP0_FPD  <- m_axi_gmem of the HLS IP (weights in DDR, read once by MODE_LOAD)
#   pl_clk0 = 200 MHz drives the IP. Set FREQ below to 187.5 or 150 if timing fails.
set top  [expr {$argc > 0 ? [lindex $argv 0] : "trm_top"}]
set FREQ [expr {$argc > 1 ? [lindex $argv 1] : 200}]
set root [pwd]
set out  "$root/build/kr260_$top"
file mkdir $out

create_project -force kr260_$top $out/proj -part xck26-sfvc784-2LV-c
set bp [lindex [lsort [get_board_parts -quiet *kr260_som*]] end]
if {$bp eq ""} { error "KR260 board files not found; see the header of this script" }
set_property board_part $bp [current_project]
set_property board_connections {som240_1_connector xilinx.com:kr260_carrier:som240_1_connector:1.0 \
                                 som240_2_connector xilinx.com:kr260_carrier:som240_2_connector:1.0} \
    [current_project]

file mkdir $out/iprepo
exec unzip -o "$root/build/ip_$top/$top.zip" -d $out/iprepo/$top
set_property ip_repo_paths $out/iprepo [current_project]
update_ip_catalog

create_bd_design design_1
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e zynq_ultra_ps_e_0]
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} $ps
set_property -dict [list \
  CONFIG.PSU__USE__M_AXI_GP0 {1} \
  CONFIG.PSU__USE__M_AXI_GP1 {0} \
  CONFIG.PSU__USE__M_AXI_GP2 {0} \
  CONFIG.PSU__USE__S_AXI_GP2 {1} \
  CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $FREQ \
] $ps

set ip [create_bd_cell -type ip -vlnv [lindex [get_ipdefs -filter "NAME==$top"] 0] ${top}_0]

apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
  -config [list Clk_master {/zynq_ultra_ps_e_0/pl_clk0} Clk_slave {/zynq_ultra_ps_e_0/pl_clk0} \
           Clk_xbar {/zynq_ultra_ps_e_0/pl_clk0} Master {/zynq_ultra_ps_e_0/M_AXI_HPM0_FPD} \
           Slave "/${top}_0/s_axi_control" intc_ip {New AXI Interconnect} master_apm {0}] \
  [get_bd_intf_pins ${top}_0/s_axi_control]
foreach m [get_bd_intf_pins -quiet ${top}_0/m_axi_*] {
  apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config [list Clk_master {/zynq_ultra_ps_e_0/pl_clk0} Clk_slave {/zynq_ultra_ps_e_0/pl_clk0} \
             Clk_xbar {/zynq_ultra_ps_e_0/pl_clk0} Master "$m" \
             Slave {/zynq_ultra_ps_e_0/S_AXI_HP0_FPD} intc_ip {Auto} master_apm {0}] \
    [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP0_FPD]
}
# The HLS IP's interrupt is not used: the driver polls ap_done.
assign_bd_address
validate_bd_design
save_bd_design

make_wrapper -files [get_files design_1.bd] -top
add_files -norecurse [glob $out/proj/kr260_$top.gen/sources_1/bd/design_1/hdl/design_1_wrapper.v]
set_property top design_1_wrapper [current_fileset]

launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { error "implementation failed" }

open_run impl_1
report_timing_summary -file $out/timing.rpt
report_utilization    -file $out/util.rpt
report_power          -file $out/power.rpt

file copy -force [glob $out/proj/kr260_$top.runs/impl_1/*.bit] $out/trm_kr260.bit
file copy -force [glob $out/proj/kr260_$top.gen/sources_1/bd/design_1/hw_handoff/design_1.hwh] \
    $out/trm_kr260.hwh
puts "Wrote $out/trm_kr260.bit and trm_kr260.hwh"
