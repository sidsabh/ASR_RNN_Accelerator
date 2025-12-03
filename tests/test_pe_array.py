"""
Cocotb test for PE Array module.

Tests parallel matrix-vector multiplication using multiple PEs.
"""

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from model.fixed_point import Q3_5, Q22_10, float_to_fixed, fixed_to_float, matrix_vector_multiply_fixed


async def reset_dut(dut):
    """Reset the DUT"""
    dut.rst_n.value = 0
    dut.enable.value = 0
    dut.clear.value = 0
    dut.data.value = 0
    # Initialize weight array
    for i in range(dut.N_PE.value):
        dut.weights[i].value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


def to_signed(val, bits):
    """Convert unsigned value to signed (two's complement)"""
    if val >= (1 << (bits - 1)):
        return val - (1 << bits)
    return val


@cocotb.test()
async def test_pe_array_parallel_mac(dut):
    """Test parallel MAC operations across all PEs"""

    # Start clock
    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())

    # Get N_PE parameter
    N_PE = int(dut.N_PE.value)
    dut._log.info(f"Testing PE Array with N_PE={N_PE}")

    # Reset
    await reset_dut(dut)

    # Test: Each PE computes weight[i] × data
    # weights = [0.5, 1.0, 1.5, 2.0, ...] (different per PE)
    # data = 2.0 (broadcast to all)
    # Expected: [1.0, 2.0, 3.0, 4.0, ...]

    weights_f = [0.5 * (i + 1) for i in range(N_PE)]
    weights_q = np.array([float_to_fixed(w, Q3_5) for w in weights_f], dtype=np.int8)
    data_q = float_to_fixed(2.0, Q3_5)

    # Compute expected using fixed-point reference (single MAC operation)
    # For single MAC: acc = weight * data (no accumulation over multiple inputs)
    W_matrix = weights_q.reshape(-1, 1)  # [N_PE, 1]
    x_vector = np.array([data_q], dtype=np.int8)  # [1]
    expected_q = matrix_vector_multiply_fixed(W_matrix, x_vector, Q3_5, Q3_5, Q22_10, Q22_10)

    # Clear accumulators
    dut.clear.value = 1
    await RisingEdge(dut.clk)
    dut.clear.value = 0

    # Load weights and data
    for i in range(N_PE):
        dut.weights[i].value = int(weights_q[i]) & 0xFF
    dut.data.value = int(data_q) & 0xFF
    dut.enable.value = 1

    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")

    # Check outputs (bit-exact)
    mismatches = 0
    for i in range(N_PE):
        acc_hw = to_signed(int(dut.acc_out[i].value), 32)
        expected = int(expected_q[i])

        if acc_hw != expected:
            mismatches += 1
            acc_real = fixed_to_float(acc_hw, Q22_10)
            expected_real = fixed_to_float(expected, Q22_10)
            dut._log.error(f"PE[{i}]: HW={acc_hw} ({acc_real:.4f}), Expected={expected} ({expected_real:.4f})")

    assert mismatches == 0, f"{mismatches}/{N_PE} PEs had mismatches"
    dut._log.info(f"✓ Parallel MAC test passed - bit-exact match for all {N_PE} PEs!")


@cocotb.test()
async def test_pe_array_matrix_vector(dut):
    """Test matrix-vector multiplication"""

    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    N_PE = int(dut.N_PE.value)
    INPUT_SIZE = 8  # Small test

    # Create test matrix and vector
    np.random.seed(42)
    W_float = np.random.uniform(-2, 2, (N_PE, INPUT_SIZE))
    x_float = np.random.uniform(-2, 2, INPUT_SIZE)

    # Quantize
    W_q = float_to_fixed(W_float, Q3_5)
    x_q = float_to_fixed(x_float, Q3_5)

    # Compute expected using Python reference
    y_expected_q = matrix_vector_multiply_fixed(W_q, x_q, Q3_5, Q3_5, Q22_10, Q22_10)

    # Clear accumulators
    dut.clear.value = 1
    await RisingEdge(dut.clk)
    dut.clear.value = 0

    # Stream input vector
    for j in range(INPUT_SIZE):
        # Load weights for this input element (column j of W)
        for i in range(N_PE):
            dut.weights[i].value = int(W_q[i, j]) & 0xFF

        # Broadcast data
        dut.data.value = int(x_q[j]) & 0xFF
        dut.enable.value = 1

        await RisingEdge(dut.clk)

    await Timer(1, unit="ns")

    # Check results
    dut._log.info("Checking matrix-vector multiplication results...")
    max_error = 0.0
    for i in range(N_PE):
        acc_hw = to_signed(int(dut.acc_out[i].value), 32)
        expected_q = int(y_expected_q[i])

        if acc_hw != expected_q:
            acc_real = fixed_to_float(acc_hw, Q22_10)
            expected_real = fixed_to_float(expected_q, Q22_10)
            error = abs(acc_real - expected_real)
            max_error = max(max_error, error)
            dut._log.warning(f"PE[{i}]: HW={acc_hw} ({acc_real:.4f}), Expected={expected_q} ({expected_real:.4f}), error={error:.6f}")

    dut._log.info(f"✓ Matrix-vector test passed (max error: {max_error:.6f})")
    assert max_error < 0.01, f"Max error {max_error} exceeds threshold"


@cocotb.test()
async def test_pe_array_accumulation(dut):
    """Test accumulation over multiple data inputs"""

    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    N_PE = int(dut.N_PE.value)

    # Accumulate: weights[i] × 1.0 three times
    # Expected: 3 × weights[i]
    weights_f = [0.5 * (i + 1) for i in range(N_PE)]
    weights_q = np.array([float_to_fixed(w, Q3_5) for w in weights_f], dtype=np.int8)
    data_q = float_to_fixed(1.0, Q3_5)

    # Compute expected using fixed-point reference
    # 3 accumulations of weight * 1.0
    W_matrix = np.tile(weights_q.reshape(-1, 1), 3)  # [N_PE, 3] - same weight repeated 3 times
    x_vector = np.array([data_q, data_q, data_q], dtype=np.int8)  # [3]
    expected_q = matrix_vector_multiply_fixed(W_matrix, x_vector, Q3_5, Q3_5, Q22_10, Q22_10)

    # Clear
    dut.clear.value = 1
    await RisingEdge(dut.clk)
    dut.clear.value = 0

    for _ in range(3):
        for i in range(N_PE):
            dut.weights[i].value = int(weights_q[i]) & 0xFF
        dut.data.value = int(data_q) & 0xFF
        dut.enable.value = 1
        await RisingEdge(dut.clk)

    await Timer(1, unit="ns")

    # Check (bit-exact)
    mismatches = 0
    for i in range(N_PE):
        acc_hw = to_signed(int(dut.acc_out[i].value), 32)
        expected = int(expected_q[i])

        if acc_hw != expected:
            mismatches += 1
            acc_real = fixed_to_float(acc_hw, Q22_10)
            expected_real = fixed_to_float(expected, Q22_10)
            dut._log.error(f"PE[{i}]: HW={acc_hw} ({acc_real:.4f}), Expected={expected} ({expected_real:.4f})")

    assert mismatches == 0, f"{mismatches}/{N_PE} PEs had mismatches"
    dut._log.info("✓ Accumulation test passed - bit-exact match!")


@cocotb.test()
async def test_pe_array_clear(dut):
    """Test clearing all accumulators"""

    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    N_PE = int(dut.N_PE.value)

    # Accumulate some values
    dut.clear.value = 1
    await RisingEdge(dut.clk)
    dut.clear.value = 0

    weights_q = [float_to_fixed(1.0, Q3_5) for _ in range(N_PE)]
    data_val = float_to_fixed(1.0, Q3_5)

    for i in range(N_PE):
        dut.weights[i].value = int(weights_q[i]) & 0xFF
    dut.data.value = int(data_val) & 0xFF
    dut.enable.value = 1
    await RisingEdge(dut.clk)

    await Timer(1, unit="ns")

    # Verify non-zero
    acc_before = to_signed(int(dut.acc_out[0].value), 32)
    assert acc_before != 0, "Accumulator should be non-zero before clear"

    # Clear
    dut.clear.value = 1
    await RisingEdge(dut.clk)
    dut.clear.value = 0
    await Timer(1, unit="ns")

    # Verify all zero
    for i in range(N_PE):
        acc_after = to_signed(int(dut.acc_out[i].value), 32)
        assert acc_after == 0, f"PE[{i}] accumulator should be 0 after clear, got {acc_after}"

    dut._log.info("✓ Clear test passed")


@cocotb.test()
async def test_pe_array_full_mvm(dut):
    """Test full matrix-vector multiply matching Python reference"""

    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    N_PE = int(dut.N_PE.value)
    N = 16  # Input vector size

    # Random test
    np.random.seed(123)
    W_float = np.random.randn(N_PE, N) * 0.5
    x_float = np.random.randn(N) * 0.5

    # Quantize
    W_q = float_to_fixed(W_float, Q3_5).astype(np.int8)
    x_q = float_to_fixed(x_float, Q3_5).astype(np.int8)

    # Expected (Python reference)
    y_expected_q = matrix_vector_multiply_fixed(W_q, x_q, Q3_5, Q3_5, Q22_10, Q22_10)

    # Hardware execution
    dut.clear.value = 1
    await RisingEdge(dut.clk)
    dut.clear.value = 0

    for j in range(N):
        for i in range(N_PE):
            dut.weights[i].value = int(W_q[i, j]) & 0xFF
        dut.data.value = int(x_q[j]) & 0xFF
        dut.enable.value = 1
        await RisingEdge(dut.clk)

    await Timer(1, unit="ns")

    # Compare bit-exact
    dut._log.info("Comparing bit-exact results...")
    mismatches = 0
    for i in range(N_PE):
        acc_hw = to_signed(int(dut.acc_out[i].value), 32)
        expected = int(y_expected_q[i])
        if acc_hw != expected:
            mismatches += 1
            dut._log.error(f"PE[{i}]: HW={acc_hw}, Expected={expected}")

    assert mismatches == 0, f"{mismatches}/{N_PE} PEs had mismatches"
    dut._log.info(f"✓ Full MVM test passed - bit-exact match for all {N_PE} PEs!")
