TOPLEVEL = dot_scalar_wrapper
COCOTB_TEST_MODULES = sim.test_dot_scalar

VERILOG_SOURCES = rtl/dot_scalar.sv rtl/dot_scalar_wrapper.sv
TOPLEVEL_LANG   = verilog
SIM             = verilator
WAVES           = 1

include $(shell cocotb-config --makefiles)/Makefile.sim