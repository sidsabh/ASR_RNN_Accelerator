# ==========================================================
# Vivado Full Flow Script — rnn_top (Single Layer)
# ==========================================================
# Usage:
#   vivado -mode batch -source scripts/synth_rnn_top.tcl
# ==========================================================

# -------- Project setup --------
set proj_name "rnn_top_proj"
set proj_dir  "./vivado/${proj_name}"
set part_name "xc7z020clg484-1"

create_project -force $proj_name $proj_dir -part $part_name
set_msg_config -id {Common 17-55} -new_severity {INFO}

# -------- RTL source files --------
# Order matters for SystemVerilog compilation
add_files [list \
    "rtl/types.svh" \
    "rtl/pe.sv" \
    "rtl/pe_array.sv" \
    "rtl/lut.sv" \
    "rtl/lstm_epu.sv" \
    "rtl/lstm_cell.sv" \
    "rtl/rnn_top.sv" \
]

set_property top rnn_top [current_fileset]

# -------- Constraints --------
file mkdir constraints
set xdc_file "constraints/rnn_top.xdc"

if {![file exists $xdc_file]} {
    set xdc_fd [open $xdc_file w]
    # 100 MHz clock
    puts $xdc_fd {create_clock -name clk -period 10.000 [get_ports clk]}
    # I/O delays (arbitrary for OOC)
    puts $xdc_fd {set_input_delay  2.0 -clock [get_clocks clk] [get_ports {start rst_n load_*}]}
    puts $xdc_fd {set_output_delay 2.0 -clock [get_clocks clk] [get_ports {done}]}
    close $xdc_fd
}
read_xdc $xdc_file

# -------- Synthesis --------
puts {\n[INFO] Starting synthesis (Out-of-Context)...}

# IMPORTANT: Enable Out-Of-Context (OOC) mode because rnn_top has too many pins for the device.
# This allows us to synthesize the logic block without mapping to physical I/O pins.
set_property -name {STEPS.SYNTH_DESIGN.ARGS.MORE OPTIONS} -value {-mode out_of_context} -objects [get_runs synth_1]

launch_runs synth_1 -jobs 8
wait_on_run synth_1
open_run synth_1

# -------- Reports (Post-Synthesis) --------
file mkdir reports
report_utilization    -hierarchical -file reports/utilization_synth.txt
report_timing_summary -file reports/timing_synth.txt

# Power estimation setup
set_operating_conditions -ambient_temp 35
set_switching_activity -static_probability 0.5 -toggle_rate 0.02 [get_ports *]
set_switching_activity -static_probability 0.5 -toggle_rate 0.05 [all_registers]
report_power          -file reports/power_synth.txt

puts "\n==========================================================="
puts "SUCCESS: Synthesis complete!"
puts "Reports:    reports/"
puts "Note: Implementation (Place & Route) was skipped because"
puts "      rnn_top I/O count exceeds device limits."
puts "===========================================================\n"
