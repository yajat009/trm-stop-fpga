# Vitis HLS 2023.1 flow for one unit top.  Run from the repo root:
#   TOP=top_matvec STEPS="csim synth" vitis_hls -f scripts/hls_unit.tcl
set top   $::env(TOP)
set steps [expr {[info exists ::env(STEPS)] ? $::env(STEPS) : "csim synth"}]
set part  [expr {[info exists ::env(PART)] ? $::env(PART) : "xck26-sfvc784-2LV-c"}]
set root  [pwd]
set cfl   "-std=c++14 -I$root/hls/include -I$root/hls/src -I$root/hls/tb"

file mkdir build
cd build
open_project -reset hls_$top
set_top $top
add_files    $root/hls/src/units_top.cpp -cflags $cfl
add_files -tb $root/hls/tb/tb_units.cpp  -cflags $cfl
open_solution -reset sol1 -flow_target vivado
set_part $part
create_clock -period 5 -name default

if {[lsearch $steps csim] >= 0}  { csim_design -argv "$root/build/vectors" }
if {[lsearch $steps synth] >= 0} { csynth_design }
if {[lsearch $steps cosim] >= 0} { cosim_design -argv "$root/build/vectors" }
exit
