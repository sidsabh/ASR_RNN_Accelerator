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
    "rtl/data/sigmoid.hex" \
    "rtl/data/tanh.hex" \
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
# NOTE: Using small dimensions for quick synthesis test (INPUT_SIZE=16, HIDDEN_SIZE=32, N_PE=8)
#       This keeps weight arrays under Vivado's 1Mbit register limit.
#       For full-scale synthesis, need to refactor weights to use true BRAM inference.
set_property -name {STEPS.SYNTH_DESIGN.ARGS.MORE OPTIONS} -value {-mode out_of_context -generic INPUT_SIZE=16 -generic HIDDEN_SIZE=32 -generic N_PE=8} -objects [get_runs synth_1]

launch_runs synth_1 -jobs 8
wait_on_run synth_1
open_run synth_1

# -------- Reports (Post-Synthesis) --------
file mkdir reports
report_utilization    -hierarchical -file reports/utilization_synth.txt
report_timing_summary -file reports/timing_synth.txt
report_design_analysis -logic_level_distribution -file reports/design_analysis.txt

# Power estimation setup
set_operating_conditions -ambient_temp 35
set_switching_activity -static_probability 0.5 -toggle_rate 0.02 [get_ports *]
set_switching_activity -static_probability 0.5 -toggle_rate 0.05 [all_registers]
report_power          -file reports/power_synth.txt

# -------- Export Design for GUI Visualization --------
# Save checkpoint so user can open in Vivado GUI to view schematics
write_checkpoint -force reports/post_synth.dcp
puts "\n[INFO] Design checkpoint saved: reports/post_synth.dcp"
puts "       Open in Vivado GUI to view schematics:"
puts "       vivado reports/post_synth.dcp"

# Export hierarchical module structure
puts "\n[INFO] Module Hierarchy:"
report_hierarchy -file reports/hierarchy.txt

# Export schematic diagrams
puts "\n[INFO] Exporting schematic diagrams..."
write_schematic -format pdf -output reports/rnn_top_schematic.pdf -orientation landscape -scope visible -force
write_schematic -format png -output reports/rnn_top_schematic.png -scope visible -force
puts "       Schematics saved: reports/rnn_top_schematic.{pdf,png}"

puts "\n==========================================================="
puts "SUCCESS: Synthesis complete!"
puts "Reports:    reports/"
puts "Checkpoint: reports/post_synth.dcp (open in GUI for visuals)"
puts "Note: For die/floorplan view, need to add place & route."
puts "===========================================================\n"
