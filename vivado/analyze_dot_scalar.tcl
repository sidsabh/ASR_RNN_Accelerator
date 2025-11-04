# ==========================================================
# Vivado Full Flow Script — dot_scalar
# ==========================================================
# Usage:
#   vivado -mode batch -source full_flow_dot_scalar.tcl
#   or
#   vivado -mode gui   -source full_flow_dot_scalar.tcl
# ==========================================================

# -------- Project setup --------
set proj_name "dot_scalar_proj"
set proj_dir  "./vivado/${proj_name}"
set part_name "xc7z020clg484-1"

create_project -force $proj_name $proj_dir -part $part_name
set_msg_config -id {Common 17-55} -new_severity {INFO}

# -------- RTL source files --------
add_files [list \
    "../rtl/dot_scalar.sv" \
    "../rtl/dot_scalar_wrapper.sv" \
]
set_property top dot_scalar_wrapper [current_fileset]

# -------- Constraints --------
file mkdir ../constraints
set xdc_file "../constraints/dot_scalar.xdc"

if {![file exists $xdc_file]} {
    set xdc_fd [open $xdc_file w]
    puts $xdc_fd {create_clock -name clk -period 10.000 [get_ports clk]}
    puts $xdc_fd {set_input_delay  2.0 -clock [get_clocks clk] [get_ports {a* b* start rst}]}
    puts $xdc_fd {set_output_delay 2.0 -clock [get_clocks clk] [get_ports {y* done}]}
    close $xdc_fd
}
read_xdc $xdc_file

# -------- Synthesis --------
puts {\n[INFO] Starting synthesis...}
launch_runs synth_1 -jobs 8
wait_on_run synth_1
open_run synth_1

# -------- Pre-implementation reports --------
file mkdir ../reports
report_utilization    -hierarchical -file ../reports/utilization_pre.txt
report_timing_summary -file ../reports/timing_pre.txt

# Power estimation setup
set_operating_conditions -ambient_temp 35
set_switching_activity -static_probability 0.5 -toggle_rate 0.02 [get_ports *]
set_switching_activity -static_probability 0.5 -toggle_rate 0.05 [all_registers]
report_power          -file ../reports/power_pre.txt

# -------- Implementation --------
puts {\n[INFO] Starting implementation...}
launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1
open_run impl_1

# -------- Post-route reports --------
puts {\n[INFO] Generating post-route reports...}
report_utilization    -hierarchical -file ../reports/utilization_post.txt
report_timing_summary -file ../reports/timing_post.txt
set_operating_conditions -ambient_temp 35
set_switching_activity -static_probability 0.5 -toggle_rate 0.02 [get_ports *]
set_switching_activity -static_probability 0.5 -toggle_rate 0.05 [all_registers]
report_power          -file ../reports/power_post.txt

# -------- Bitstream --------
# # Allow bitstream creation without physical I/O mapping
set_property SEVERITY {Warning} [get_drc_checks NSTD-1]
set_property SEVERITY {Warning} [get_drc_checks UCIO-1]
set_property IOSTANDARD LVCMOS33 [get_ports *]
file mkdir ../bitstreams
set bit_file "../bitstreams/dot_scalar.bit"
write_bitstream -force $bit_file
puts "\nINFO: ✅ Bitstream written to: $bit_file"

# -------- Optional schematic (GUI only) --------
if { [string match "gui" [current_gui_mode]] } {
    puts {\n[INFO] Generating schematic PDF (GUI only)...}
    catch { current_instance [get_cells dut] }
    create_schematic [get_cells dut]
    after 2000
    catch { write_schematic -format pdf -force ../reports/dot_scalar_schematic.pdf }
    puts {\n[INFO] Schematic saved to ../reports/dot_scalar_schematic.pdf}
}

puts "\n==========================================================="
puts "SUCCESS: Full synthesis, implementation, and reports done!"
puts "Reports:    ../reports/"
puts "Bitstream:  ../bitstreams/dot_scalar.bit"
puts "===========================================================\n"

