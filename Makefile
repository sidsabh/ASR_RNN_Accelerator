# ============================================================================
# FPGA RNN Accelerator - Makefile
# ============================================================================
# This Makefile provides targets for running cocotb simulations and tests
# for the FPGA-based RNN accelerator modules.
#
# Prerequisites:
#   - Python virtual environment with cocotb installed (.venv/)
#   - Verilator simulator
#
# Quick Start:
#   make test-all          # Run all tests
#   make test-pe           # Test Processing Element
#   make test-pe-array     # Test PE Array
#   make test-epu          # Test LSTM EPU
#   make test-e2e          # Test full system integration
#   make gen-luts          # Generate LUT hex files
#   make clean             # Clean build artifacts
# ============================================================================

# Environment setup
SHELL := /bin/bash
VENV_PATH := $(PWD)/.venv/bin
export PATH := $(VENV_PATH):$(PATH)

# Cocotb configuration
SIM ?= verilator
TOPLEVEL_LANG ?= verilog
WAVES ?= 1

# Common RTL paths
RTL_DIR := rtl
TEST_DIR := tests
# Note: This list of RTL files is used by the test-e2e target
RTL_CORE := $(RTL_DIR)/pe.sv $(RTL_DIR)/pe_array.sv $(RTL_DIR)/lstm_epu.sv $(RTL_DIR)/lut.sv


# Ensure Verilator can find SystemVerilog includes like types.svh
export EXTRA_ARGS += -I$(RTL_DIR)

# --- FIXES FOR COCOTB/VERILATOR COMPATIBILITY ---
EXTRA_LD_FLAGS ?= -L$(VERILATOR_ROOT)/share/verilator/include -lvpi
SIM_TOPLEVEL_TARGET = Vtop

# ============================================================================
# Test Targets (Reverted and Fixed)
# ============================================================================

.PHONY: test-all
test-all: gen-luts test-pe test-pe-array test-lut test-epu test-e2e test-ref
	@echo "✅ All tests completed"

.PHONY: test-pe
test-pe: ## Test Processing Element (MAC operation)
	@echo "Testing Processing Element..."
	@$(MAKE) sim COCOTB_TEST_MODULES=tests.test_pe TOPLEVEL=pe \
		VERILOG_SOURCES="$(RTL_DIR)/pe.sv" \
		# FIX: Use VERILATOR_INCLUDE_DIRS instead of COMPILE_ARGS
		VERILATOR_INCLUDE_DIRS="$(RTL_DIR)"

.PHONY: test-pe-array
test-pe-array: ## Test PE Array (parallel MACs)
	@echo "Testing PE Array..."
	@$(MAKE) sim COCOTB_TEST_MODULES=tests.test_pe_array TOPLEVEL=pe_array \
		VERILOG_SOURCES="$(RTL_DIR)/pe.sv $(RTL_DIR)/pe_array.sv"


.PHONY: test-lut-sigmoid
test-lut-sigmoid: gen-luts clean-sim ## Test Sigmoid LUT
	@echo "Testing Sigmoid LUT..."
	@$(MAKE) sim COCOTB_TEST_MODULES=tests.test_lut TOPLEVEL=sigmoid_lut \
		COCOTB_TESTCASE="test_sigmoid.*" \
		VERILOG_SOURCES="$(RTL_DIR)/lut.sv"

.PHONY: test-lut-tanh
test-lut-tanh: gen-luts clean-sim ## Test Tanh LUT
	@echo "Testing Tanh LUT..."
	@$(MAKE) sim COCOTB_TEST_MODULES=tests.test_lut TOPLEVEL=tanh_lut \
		COCOTB_TESTCASE="test_tanh.*" \
		VERILOG_SOURCES="$(RTL_DIR)/lut.sv"

.PHONY: clean-sim
clean-sim:
	@rm -rf sim_build/

.PHONY: test-epu
test-epu: gen-luts ## Test LSTM EPU (element-wise operations)
	@echo "Testing LSTM EPU..."
	@$(MAKE) sim COCOTB_TEST_MODULES=tests.test_lstm_epu TOPLEVEL=lstm_epu \
		VERILOG_SOURCES="$(RTL_DIR)/lut.sv $(RTL_DIR)/lstm_epu.sv"

.PHONY: test-lstm-cell
test-lstm-cell: gen-luts ## Test LSTM Cell (end-to-end)
	@echo "Testing LSTM Cell..."
	@$(MAKE) sim COCOTB_TEST_MODULES=tests.test_lstm_cell TOPLEVEL=lstm_cell \
		VERILOG_SOURCES="$(RTL_DIR)/lut.sv $(RTL_DIR)/lstm_epu.sv $(RTL_DIR)/lstm_cell.sv"

.PHONY: test-rnn-top
test-rnn-top: gen-luts ## Test simplified RNN top (sim-only)
	@echo "Testing RNN Top..."
	@$(MAKE) sim COCOTB_TEST_MODULES=tests.test_rnn_top TOPLEVEL=rnn_top \
		EXTRA_ARGS="-I$(RTL_DIR) -GINPUT_SIZE=4 -GHIDDEN_SIZE=4 -GN_PE=4" \
		VERILOG_SOURCES="$(RTL_DIR)/pe.sv $(RTL_DIR)/pe_array.sv $(RTL_DIR)/lut.sv $(RTL_DIR)/lstm_epu.sv $(RTL_DIR)/lstm_cell.sv $(RTL_DIR)/rnn_top.sv"

.PHONY: test-rnn-top-large
test-rnn-top-large: gen-luts ## Test RNN Top with INPUT_SIZE=123, HIDDEN_SIZE=256 (slow)
	@echo "Testing RNN Top (large config)..."
	@$(MAKE) sim COCOTB_TEST_MODULES=tests.test_rnn_top TOPLEVEL=rnn_top \
		EXTRA_ARGS="-I$(RTL_DIR) -GINPUT_SIZE=123 -GHIDDEN_SIZE=256 -GN_PE=64" \
		VERILOG_SOURCES="$(RTL_DIR)/pe.sv $(RTL_DIR)/pe_array.sv $(RTL_DIR)/lut.sv $(RTL_DIR)/lstm_epu.sv $(RTL_DIR)/lstm_cell.sv $(RTL_DIR)/rnn_top.sv"

.PHONY: test-rnn-top-real
test-rnn-top-real: gen-luts ## Test RNN Top with real weights only (INPUT_SIZE=123, HIDDEN_SIZE=256)
	@echo "Testing RNN Top with real weights..."
	@$(MAKE) sim COCOTB_TEST_MODULES=tests.test_rnn_top TOPLEVEL=rnn_top \
		COCOTB_TESTCASE=test_rnn_top_real_weights \
		EXTRA_ARGS="-I$(RTL_DIR) -GINPUT_SIZE=123 -GHIDDEN_SIZE=256 -GN_PE=256" \
		VERILOG_SOURCES="$(RTL_DIR)/pe.sv $(RTL_DIR)/pe_array.sv $(RTL_DIR)/lut.sv $(RTL_DIR)/lstm_epu.sv $(RTL_DIR)/lstm_cell.sv $(RTL_DIR)/rnn_top.sv"

test-rnn-stack:
	@echo "Testing RNN Stack (3 Layers)..."
	@$(MAKE) sim COCOTB_TEST_MODULES=tests.test_rnn_stack TOPLEVEL=rnn_stack \
		COCOTB_TESTCASE=test_rnn_stack_real_weights \
		EXTRA_ARGS="-I$(RTL_DIR) -GINPUT_SIZE_L0=123 -GHIDDEN_SIZE=256 -GN_PE=256" \
		VERILOG_SOURCES="$(RTL_DIR)/pe.sv $(RTL_DIR)/pe_array.sv $(RTL_DIR)/lut.sv $(RTL_DIR)/lstm_epu.sv $(RTL_DIR)/lstm_cell.sv $(RTL_DIR)/rnn_top.sv $(RTL_DIR)/rnn_stack.sv"

.PHONY: test-e2e
test-e2e: gen-luts ## Test full RNN system (end-to-end)
	@echo "Testing RNN Top (E2E)..."
	@$(MAKE) sim COCOTB_TEST_MODULES=tests.test_rnn_top TOPLEVEL=rnn_top \
		EXTRA_ARGS="-GN_PE=32 -GINPUT_SIZE=16 -GHIDDEN_SIZE=32" \
		VERILOG_SOURCES="$(RTL_CORE) $(RTL_DIR)/bram_controller.sv $(RTL_DIR)/rnn_top.sv"

.PHONY: test-ref
test-ref: ## Test Python reference model
	@echo "Testing Python reference model..."
	@$(VENV_PATH)/python3 tests/test_lstm_ref.py

# ============================================================================
# Utility Targets
# ============================================================================

.PHONY: gen-luts
gen-luts: ## Generate LUT hex files for sigmoid/tanh
	@echo "Generating LUT files..."
	@python3 scripts/gen_lut.py

.PHONY: clean
clean:: ## Clean build artifacts
	@echo "Cleaning build artifacts..."
	@rm -rf sim_build/ *.vcd *.fst results.xml __pycache__
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete 2>/dev/null || true

.PHONY: help
help: ## Show this help message
	@echo "Available targets:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  %-20s %s\n", $$1, $$2}'

# ============================================================================
# Internal Targets (used by cocotb)
# ============================================================================

# --- FIXES FOR COCOTB/VERILATOR COMPATIBILITY ---
# 1. FIX LINKER ERROR: Explicitly link the VPI library (libvpi.a)
#    Required due to recent changes in how cocotb/Verilator handle VPI linking.
EXTRA_LD_FLAGS ?= -L$(VERILATOR_ROOT)/share/verilator/include -lvpi

# 2. FIX Vtop.mk ERROR: Explicitly set the name of the final target Verilator should build.
#    The cocotb makefiles often expect 'Vtop' regardless of the actual TOPLEVEL module name.
SIM_TOPLEVEL_TARGET = Vtop
# --- END FIXES ---

# Legacy target for backward compatibility
TOPLEVEL = dot_scalar_wrapper
COCOTB_TEST_MODULES = tests.test_dot_scalar
VERILOG_SOURCES = rtl/legacy/dot_scalar.sv rtl/legacy/dot_scalar_wrapper.sv

# Include cocotb makefiles
include $(shell cocotb-config --makefiles)/Makefile.sim

.DEFAULT_GOAL := help
