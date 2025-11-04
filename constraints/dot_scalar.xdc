create_clock -name clk -period 10.000 [get_ports clk]
set_input_delay  2.0 -clock [get_clocks clk] [get_ports {a* b* start rst}]
set_output_delay 2.0 -clock [get_clocks clk] [get_ports {y* done}]
