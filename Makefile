# ============================================================================
# FPGA RNN Accelerator - Makefile
# ============================================================================
# This Makefile provides targets for running cocotb simulations and tests
# for the FPGA-based RNN accelerator modules.
#
# Prerequisites:
#   - Python virtual environment with cocotb installed (.venv/)
#   - Verilator simulator
#
# Quick Start:
#   make test-all          # Run all tests
#   make test-pe           # Test Processing Element
#   make test-pe-array     # Test PE Array
#   make test-epu          # Test LSTM EPU
#   make test-e2e          # Test full system integration
#   make gen-luts          # Generate LUT hex files
#   make clean             # Clean build artifacts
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
RTL_CORE := $(RTL_DIR)/pe.sv $(RTL_DIR)/pe_array.sv $(RTL_DIR)/lstm_epu.sv $(RTL_DIR)/lut.sv

# ============================================================================
# Test Targets
# ============================================================================

.PHONY: test-all
test-all: gen-luts test-pe test-pe-array test-epu test-e2e test-ref
	@echo "✅ All tests completed"

.PHONY: test-pe
test-pe: ## Test Processing Element (MAC operation)
	@echo "Testing Processing Element..."
	@$(MAKE) sim COCOTB_TEST_MODULES=tests.test_pe TOPLEVEL=pe \
		VERILOG_SOURCES="$(RTL_DIR)/pe.sv"

.PHONY: test-pe-array
test-pe-array: ## Test PE Array (parallel MACs)
	@echo "Testing PE Array..."
	@$(MAKE) sim COCOTB_TEST_MODULES=tests.test_pe_array TOPLEVEL=pe_array \
		VERILOG_SOURCES="$(RTL_DIR)/pe.sv $(RTL_DIR)/pe_array.sv"

.PHONY: test-epu
test-epu: gen-luts ## Test LSTM EPU (activation functions)
	@echo "Testing LSTM EPU..."
	@$(MAKE) sim COCOTB_TEST_MODULES=tests.test_lstm_epu TOPLEVEL=lstm_epu \
		VERILOG_SOURCES="$(RTL_DIR)/lstm_epu.sv $(RTL_DIR)/lut.sv"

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
		awk 'BEGIN {FS = ":.*?## "}; {printf "  %-20s %s\n", $$1, $$2}'

# ============================================================================
# Internal Targets (used by cocotb)
# ============================================================================

# Legacy target for backward compatibility
TOPLEVEL = dot_scalar_wrapper
COCOTB_TEST_MODULES = tests.test_dot_scalar
VERILOG_SOURCES = rtl/legacy/dot_scalar.sv rtl/legacy/dot_scalar_wrapper.sv

# Include cocotb makefiles
include $(shell cocotb-config --makefiles)/Makefile.sim

.DEFAULT_GOAL := help