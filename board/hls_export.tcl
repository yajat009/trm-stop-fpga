# Export an HLS top as a Vivado IP (ip_catalog), for the KR260 block design.
# Run from the repo root on a server with Vitis HLS:
#   TOP=trm_top SRC=trm_model.cpp vitis_hls -f board/hls_export.tcl
#   TOP=trm_multi SRC=trm_multi.cpp EXTRA_CFLAGS="-DTRM_NS=2" vitis_hls -f board/hls_export.tcl
# Output: build/ip_<TOP>/<TOP>.zip (the IP) and build/ip_<TOP>/x<top>_hw.h
# (the register map that board/trm_kr260.py reads).
set top   $::env(TOP)
set part  [expr {[info exists ::env(PART)] ? $::env(PART) : "xck26-sfvc784-2LV-c"}]
set clk   [expr {[info exists ::env(CLK_NS)] ? $::env(CLK_NS) : 5}]
set root  [pwd]
set cfl   "-std=c++14 -I$root/hls/include -I$root/hls/src -I$root/hls/tb"
if {[info exists ::env(EXTRA_CFLAGS)]} { append cfl " $::env(EXTRA_CFLAGS)" }
set src   $::env(SRC)

file mkdir build
cd build
open_project -reset hlsip_$top
set_top $top
add_files "$root/hls/src/$src" -cflags $cfl
open_solution -reset sol1 -flow_target vivado
set_part $part
create_clock -period $clk -name default
csynth_design
export_design -format ip_catalog -output "$root/build/ip_$top/$top.zip"
# Copy the generated register map next to the IP.
foreach h [glob -nocomplain "hlsip_$top/sol1/impl/misc/drivers/*/src/x*_hw.h"] {
  file copy -force $h "$root/build/ip_$top/"
}
exit
