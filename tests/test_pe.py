"""
Cocotb test for Processing Element (PE) module.

Tests the MAC operation: acc = acc + (weight × data)
"""

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from model.fixed_point import Q3_5, Q6_10, Q22_10, float_to_fixed, fixed_to_float


async def reset_dut(dut):
    """Reset the DUT"""
    dut.rst_n.value = 0
    dut.enable.value = 0
    dut.clear.value = 0
    dut.weight.value = 0
    dut.data.value = 0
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
async def test_pe_single_mac(dut):
    """Test single MAC operation"""

    # Start clock
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    # Reset
    await reset_dut(dut)

    # Test case: 1.0 × 0.5 = 0.5
    weight_val = float_to_fixed(1.0, Q3_5)
    data_val = float_to_fixed(0.5, Q3_5)

    # Clear accumulator
    dut.clear.value = 1
    await RisingEdge(dut.clk)
    dut.clear.value = 0

    # Perform MAC
    dut.weight.value = int(weight_val) & 0xFF
    dut.data.value = int(data_val) & 0xFF
    dut.enable.value = 1
    await RisingEdge(dut.clk)

    # Wait for output to stabilize
    await Timer(1, units="ns")

    # Read accumulator
    acc_hw = to_signed(int(dut.acc_out.value), 32)
    acc_real = fixed_to_float(acc_hw, Q22_10)

    dut._log.info(f"Weight: {1.0}, Data: {0.5}")
    dut._log.info(f"Expected: ~0.5, Got: {acc_real}")

    # Check result (should be close to 0.5)
    assert abs(acc_real - 0.5) < 0.01, f"Expected ~0.5, got {acc_real}"


@cocotb.test()
async def test_pe_accumulation(dut):
    """Test accumulation over multiple cycles"""

    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    # Clear accumulator
    dut.clear.value = 1
    await RisingEdge(dut.clk)
    dut.clear.value = 0

    # Accumulate: 0.5 + 0.5 + 0.5 = 1.5
    test_vals = [(0.5, 1.0), (0.5, 1.0), (0.5, 1.0)]

    for weight_f, data_f in test_vals:
        weight_q = float_to_fixed(weight_f, Q3_5)
        data_q = float_to_fixed(data_f, Q3_5)

        dut.weight.value = int(weight_q) & 0xFF
        dut.data.value = int(data_q) & 0xFF
        dut.enable.value = 1
        await RisingEdge(dut.clk)

    await Timer(1, units="ns")

    # Read result
    acc_hw = to_signed(int(dut.acc_out.value), 32)
    acc_real = fixed_to_float(acc_hw, Q22_10)

    dut._log.info(f"Accumulated 3 × (0.5 × 1.0)")
    dut._log.info(f"Expected: ~1.5, Got: {acc_real}")

    assert abs(acc_real - 1.5) < 0.05, f"Expected ~1.5, got {acc_real}"


@cocotb.test()
async def test_pe_clear(dut):
    """Test accumulator clear functionality"""

    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    # Accumulate some value
    dut.clear.value = 1
    await RisingEdge(dut.clk)
    dut.clear.value = 0

    weight_q = float_to_fixed(1.0, Q3_5)
    data_q = float_to_fixed(1.0, Q3_5)
    dut.weight.value = int(weight_q) & 0xFF
    dut.data.value = int(data_q) & 0xFF
    dut.enable.value = 1
    await RisingEdge(dut.clk)

    await Timer(1, units="ns")
    acc_before = to_signed(int(dut.acc_out.value), 32)

    # Clear
    dut.clear.value = 1
    await RisingEdge(dut.clk)
    dut.clear.value = 0

    await Timer(1, units="ns")
    acc_after = to_signed(int(dut.acc_out.value), 32)

    dut._log.info(f"Before clear: {fixed_to_float(acc_before, Q22_10)}")
    dut._log.info(f"After clear: {fixed_to_float(acc_after, Q22_10)}")

    assert acc_after == 0, f"Accumulator should be 0 after clear, got {acc_after}"


@cocotb.test()
async def test_pe_dot_product(dut):
    """Test dot product computation"""

    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    # Compute dot product: [1, 2, 3] · [0.5, 0.5, 0.5] = 3.0
    weights = [1.0, 2.0, 3.0]
    data = [0.5, 0.5, 0.5]
    expected = sum(w * d for w, d in zip(weights, data))

    # Clear accumulator
    dut.clear.value = 1
    await RisingEdge(dut.clk)
    dut.clear.value = 0

    # Accumulate
    for w, d in zip(weights, data):
        weight_q = float_to_fixed(w, Q3_5)
        data_q = float_to_fixed(d, Q3_5)

        dut.weight.value = int(weight_q) & 0xFF
        dut.data.value = int(data_q) & 0xFF
        dut.enable.value = 1
        await RisingEdge(dut.clk)

    await Timer(1, units="ns")

    acc_hw = to_signed(int(dut.acc_out.value), 32)
    acc_real = fixed_to_float(acc_hw, Q22_10)

    dut._log.info(f"Dot product: {weights} · {data}")
    dut._log.info(f"Expected: {expected}, Got: {acc_real}")

    assert abs(acc_real - expected) < 0.1, f"Expected {expected}, got {acc_real}"


@cocotb.test()
async def test_pe_negative_values(dut):
    """Test with negative weights and data"""

    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    # Test: (-1.0) × (0.5) = -0.5
    weight_q = float_to_fixed(-1.0, Q3_5)
    data_q = float_to_fixed(0.5, Q3_5)

    dut.clear.value = 1
    await RisingEdge(dut.clk)
    dut.clear.value = 0

    dut.weight.value = int(weight_q) & 0xFF
    dut.data.value = int(data_q) & 0xFF
    dut.enable.value = 1
    await RisingEdge(dut.clk)

    await Timer(1, units="ns")

    acc_hw = to_signed(int(dut.acc_out.value), 32)
    acc_real = fixed_to_float(acc_hw, Q22_10)

    dut._log.info(f"(-1.0) × (0.5) = {acc_real}")

    assert abs(acc_real - (-0.5)) < 0.01, f"Expected -0.5, got {acc_real}"


@cocotb.test()
async def test_pe_random_sequence(dut):
    """Test with random sequence and compare to Python reference"""

    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    # Generate random test data
    np.random.seed(42)
    n_macs = 20
    weights_f = np.random.uniform(-2, 2, n_macs)
    data_f = np.random.uniform(-2, 2, n_macs)

    # Quantize
    weights_q = [float_to_fixed(w, Q3_5) for w in weights_f]
    data_q = [float_to_fixed(d, Q3_5) for d in data_f]

    # Compute expected (Python reference)
    acc_expected = 0
    for w_q, d_q in zip(weights_q, data_q):
        # Simulate hardware: Q3.5 × Q3.5 = Q6.10, extend to Q22.10, accumulate
        product = np.int16(w_q) * np.int16(d_q)  # Q6.10
        acc_expected += np.int32(product)  # Accumulate in Q22.10
    acc_expected_real = fixed_to_float(acc_expected, Q22_10)

    # Run hardware
    dut.clear.value = 1
    await RisingEdge(dut.clk)
    dut.clear.value = 0

    for w_q, d_q in zip(weights_q, data_q):
        dut.weight.value = int(w_q) & 0xFF
        dut.data.value = int(d_q) & 0xFF
        dut.enable.value = 1
        await RisingEdge(dut.clk)

    await Timer(1, units="ns")

    acc_hw = to_signed(int(dut.acc_out.value), 32)
    acc_hw_real = fixed_to_float(acc_hw, Q22_10)

    dut._log.info(f"Random sequence ({n_macs} MACs)")
    dut._log.info(f"Expected: {acc_expected_real}, Got: {acc_hw_real}")
    dut._log.info(f"Difference: {abs(acc_hw_real - acc_expected_real)}")

    # Should match exactly (bit-exact)
    assert acc_hw == acc_expected, f"Hardware: {acc_hw}, Expected: {acc_expected}"
