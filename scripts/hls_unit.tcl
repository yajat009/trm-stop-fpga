# Vitis HLS 2023.1 flow for one top (a unit, or the full trm_top).  Run from the repo root:
#   TOP=top_matvec STEPS="csim synth" vitis_hls -f scripts/hls_unit.tcl
set top   $::env(TOP)
set steps [expr {[info exists ::env(STEPS)] ? $::env(STEPS) : "csim synth"}]
set part  [expr {[info exists ::env(PART)] ? $::env(PART) : "xck26-sfvc784-2LV-c"}]
set root  [pwd]
set cfl   "-std=c++14 -I$root/hls/include -I$root/hls/src -I$root/hls/tb -I$root/experiments/delta_feasibility"
if {[info exists ::env(EXTRA_CFLAGS)]} { append cfl " $::env(EXTRA_CFLAGS)" }
# Full model: TOP=trm_top SRC=trm_model.cpp TB=tb_model.cpp ARGV=build/model
set src   [expr {[info exists ::env(SRC)] ? $::env(SRC) : "units_top.cpp"}]
set tb    [expr {[info exists ::env(TB)] ? $::env(TB) : "tb_units.cpp"}]
set argv_ [expr {[info exists ::env(ARGV)] ? $::env(ARGV) : "build/vectors"}]

file mkdir build
cd build
open_project -reset hls_$top
set_top $top
# SRC/TB are names under hls/src and hls/tb, or paths from the repo root.
proc srcpath {root dir f} { expr {[string first "/" $f] >= 0 ? "$root/$f" : "$root/$dir/$f"} }
add_files    [srcpath $root hls/src $src] -cflags $cfl
add_files -tb [srcpath $root hls/tb $tb] -cflags $cfl
open_solution -reset sol1 -flow_target vivado
# C-sim alone does not need a device; skipping set_part lets it run without a
# Vivado license (balboa's 2026.1 install has none for the K26 as of 2026-11-22).
if {$steps ne "csim"} { set_part $part }
create_clock -period 5 -name default

if {[lsearch $steps csim] >= 0}  { csim_design -argv "$root/$argv_" }
if {[lsearch $steps synth] >= 0} { csynth_design }
# impl: Vivado synthesis + place and route (out of context) for post-route
# timing and utilization; reports land in sol1/impl/report/verilog.
if {[lsearch $steps impl] >= 0}  { export_design -flow impl -format ip_catalog }
if {[lsearch $steps cosim] >= 0} { cosim_design -argv "$root/$argv_" }
exit
