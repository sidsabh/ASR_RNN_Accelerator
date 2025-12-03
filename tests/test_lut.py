"""
Cocotb test for LUT modules.

Tests sigmoid and tanh lookup tables against Python reference.
"""

import cocotb
from cocotb.triggers import Timer
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from model.fixed_point import Q3_5, Q0_8, Q1_7, float_to_fixed, fixed_to_float


def load_lut_file(filename):
    """Load LUT hex file into numpy array"""
    lut = np.zeros(256, dtype=np.uint8)
    with open(filename, 'r') as f:
        for i, line in enumerate(f):
            if i >= 256:
                break
            lut[i] = int(line.strip(), 16)
    return lut


def to_signed(val, bits):
    """Convert unsigned value to signed (two's complement)"""
    if val >= (1 << (bits - 1)):
        return val - (1 << bits)
    return val


def to_unsigned(val, bits):
    """Convert signed value to unsigned (two's complement)"""
    val = int(val)  # Convert to Python int first (handles numpy types)
    if val < 0:
        return val + (1 << bits)
    return val


@cocotb.test()
async def test_sigmoid_lut_sweep(dut):
    """Test sigmoid LUT across full input range"""

    # Load reference LUT
    lut_ref = load_lut_file("rtl/data/sigmoid.hex")
    dut._log.info("Testing Sigmoid LUT")

    mismatches = 0
    max_diff = 0

    # Test all 256 possible input values
    for addr_signed in range(-128, 128):
        # Convert to unsigned representation for Verilog
        addr_unsigned = to_unsigned(addr_signed, 8)

        # Set input
        dut.addr.value = addr_unsigned

        # Wait for combinational logic to settle
        await Timer(1, unit="ns")

        # Read output
        data_hw = int(dut.data.value)
        data_ref = int(lut_ref[addr_unsigned])

        if data_hw != data_ref:
            mismatches += 1
            diff = abs(data_hw - data_ref)
            max_diff = max(max_diff, diff)

            # Convert to float for debugging
            input_val = fixed_to_float(addr_signed, Q3_5)
            hw_val = fixed_to_float(data_hw, Q0_8)
            ref_val = fixed_to_float(data_ref, Q0_8)

            dut._log.error(f"addr={addr_signed} ({input_val:.3f}): HW={data_hw} ({hw_val:.4f}), "
                          f"Ref={data_ref} ({ref_val:.4f}), diff={diff}")

    assert mismatches == 0, f"{mismatches}/256 entries mismatched (max diff: {max_diff})"
    dut._log.info("✓ Sigmoid LUT sweep passed - all 256 entries match!")


@cocotb.test()
async def test_sigmoid_lut_key_points(dut):
    """Test sigmoid LUT at important points"""

    dut._log.info("Testing Sigmoid LUT key points")

    test_cases = [
        (-4.0, "Large negative"),
        (-2.0, "Moderate negative"),
        (-1.0, "Small negative"),
        (0.0, "Zero"),
        (1.0, "Small positive"),
        (2.0, "Moderate positive"),
        (3.96875, "Large positive"),  # Max representable in Q3.5
    ]

    lut_ref = load_lut_file("rtl/data/sigmoid.hex")

    for input_float, description in test_cases:
        # Quantize input
        addr_signed = float_to_fixed(input_float, Q3_5)
        addr_unsigned = to_unsigned(addr_signed, 8)

        # Set input
        dut.addr.value = addr_unsigned
        await Timer(1, unit="ns")

        # Read output
        data_hw = int(dut.data.value)
        data_ref = int(lut_ref[addr_unsigned])

        # Convert to float
        hw_val = fixed_to_float(data_hw, Q0_8)
        expected_sigmoid = 1 / (1 + np.exp(-input_float))

        dut._log.info(f"{description:20s}: input={input_float:6.3f}, sigmoid(x)≈{expected_sigmoid:.4f}, "
                     f"HW={data_hw} ({hw_val:.4f})")

        assert data_hw == data_ref, f"Mismatch at {description}"

    dut._log.info("✓ Sigmoid key points test passed")


@cocotb.test()
async def test_tanh_lut_sweep(dut):
    """Test tanh LUT across full input range"""

    # Load reference LUT
    lut_ref = load_lut_file("rtl/data/tanh.hex")
    dut._log.info("Testing Tanh LUT")

    mismatches = 0
    max_diff = 0

    # Test all 256 possible input values
    for addr_signed in range(-128, 128):
        # Convert to unsigned representation for Verilog
        addr_unsigned = to_unsigned(addr_signed, 8)

        # Set input
        dut.addr.value = addr_unsigned

        # Wait for combinational logic to settle
        await Timer(1, unit="ns")

        # Read output (signed)
        data_hw_unsigned = int(dut.data.value)
        data_hw = to_signed(data_hw_unsigned, 8)

        # Reference (also signed)
        data_ref_unsigned = int(lut_ref[addr_unsigned])
        data_ref = to_signed(data_ref_unsigned, 8)

        if data_hw != data_ref:
            mismatches += 1
            diff = abs(data_hw - data_ref)
            max_diff = max(max_diff, diff)

            # Convert to float for debugging
            input_val = fixed_to_float(addr_signed, Q3_5)
            hw_val = fixed_to_float(data_hw, Q1_7)
            ref_val = fixed_to_float(data_ref, Q1_7)

            dut._log.error(f"addr={addr_signed} ({input_val:.3f}): HW={data_hw} ({hw_val:.4f}), "
                          f"Ref={data_ref} ({ref_val:.4f}), diff={diff}")

    assert mismatches == 0, f"{mismatches}/256 entries mismatched (max diff: {max_diff})"
    dut._log.info("✓ Tanh LUT sweep passed - all 256 entries match!")


@cocotb.test()
async def test_tanh_lut_key_points(dut):
    """Test tanh LUT at important points"""

    dut._log.info("Testing Tanh LUT key points")

    test_cases = [
        (-4.0, "Large negative"),
        (-2.0, "Moderate negative"),
        (-1.0, "Small negative"),
        (0.0, "Zero"),
        (1.0, "Small positive"),
        (2.0, "Moderate positive"),
        (3.96875, "Large positive"),  # Max representable in Q3.5
    ]

    lut_ref = load_lut_file("rtl/data/tanh.hex")

    for input_float, description in test_cases:
        # Quantize input
        addr_signed = float_to_fixed(input_float, Q3_5)
        addr_unsigned = to_unsigned(addr_signed, 8)

        # Set input
        dut.addr.value = addr_unsigned
        await Timer(1, unit="ns")

        # Read output (signed)
        data_hw_unsigned = int(dut.data.value)
        data_hw = to_signed(data_hw_unsigned, 8)

        # Reference (signed)
        data_ref_unsigned = int(lut_ref[addr_unsigned])
        data_ref = to_signed(data_ref_unsigned, 8)

        # Convert to float
        hw_val = fixed_to_float(data_hw, Q1_7)
        expected_tanh = np.tanh(input_float)

        dut._log.info(f"{description:20s}: input={input_float:6.3f}, tanh(x)≈{expected_tanh:6.3f}, "
                     f"HW={data_hw} ({hw_val:.4f})")

        assert data_hw == data_ref, f"Mismatch at {description}"

    dut._log.info("✓ Tanh key points test passed")


@cocotb.test()
async def test_tanh_lut_symmetry(dut):
    """Test that tanh LUT is approximately symmetric (tanh(-x) ≈ -tanh(x))"""

    dut._log.info("Testing Tanh LUT approximate symmetry")

    max_asymmetry = 0

    # Test symmetry for all positive values
    # Note: Due to asymmetric signed representation (Q1.7: -128 to +127),
    # perfect symmetry is not always achievable. We check for ±1 tolerance.
    for addr_signed in range(1, 128):  # Skip 0 (always symmetric)
        # Test positive input
        addr_pos = to_unsigned(addr_signed, 8)
        dut.addr.value = addr_pos
        await Timer(1, unit="ns")
        data_pos_unsigned = int(dut.data.value)
        data_pos = to_signed(data_pos_unsigned, 8)

        # Test negative input
        addr_neg = to_unsigned(-addr_signed, 8)
        dut.addr.value = addr_neg
        await Timer(1, unit="ns")
        data_neg_unsigned = int(dut.data.value)
        data_neg = to_signed(data_neg_unsigned, 8)

        # Check symmetry: tanh(-x) should equal -tanh(x) within ±1 (quantization tolerance)
        asymmetry = abs(data_neg + data_pos)
        max_asymmetry = max(max_asymmetry, asymmetry)

    # Allow up to 1 LSB of asymmetry due to quantization
    assert max_asymmetry <= 1, f"Max asymmetry {max_asymmetry} exceeds tolerance (1 LSB)"
    dut._log.info(f"✓ Tanh symmetry test passed (max asymmetry: {max_asymmetry} LSB)")
