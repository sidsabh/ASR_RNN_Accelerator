"""
Cocotb test for simplified LSTM Cell.

Tests full LSTM forward pass against Python reference model.
"""

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from model.fixed_point import (
    Q3_5, Q6_10, Q22_10,
    float_to_fixed, fixed_to_float, matrix_vector_multiply_fixed
)
from model.lstm_reference import LSTMReference


async def reset_dut(dut):
    """Reset the DUT"""
    dut.rst_n.value = 0
    dut.enable.value = 0
    dut.pe_i.value = 0
    dut.pe_f.value = 0
    dut.pe_o.value = 0
    dut.pe_g.value = 0
    dut.c_prev.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


def to_signed(val, bits):
    """Convert unsigned value to signed (two's complement)"""
    val = int(val)
    if val >= (1 << (bits - 1)):
        return val - (1 << bits)
    return val


def to_unsigned(val, bits):
    """Convert signed value to unsigned (two's complement)"""
    val = int(val)
    if val < 0:
        return val + (1 << bits)
    return val


@cocotb.test(skip=True)
async def test_lstm_cell_single_step(dut):
    """Test single LSTM timestep against reference model"""

    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    dut._log.info("Testing LSTM cell single timestep")

    # Create reference LSTM
    INPUT_SIZE = 4
    HIDDEN_SIZE = 8
    np.random.seed(42)

    lstm_ref = LSTMReference(INPUT_SIZE, HIDDEN_SIZE)

    # Generate random input
    x_float = np.random.randn(INPUT_SIZE) * 0.5
    h_prev_float = np.random.randn(HIDDEN_SIZE) * 0.5
    c_prev_float = np.random.randn(HIDDEN_SIZE) * 0.5

    # Quantize
    x_q = float_to_fixed(x_float, Q3_5).astype(np.int8)
    h_prev_q = float_to_fixed(h_prev_float, Q3_5).astype(np.int8)
    c_prev_q = float_to_fixed(c_prev_float, Q6_10).astype(np.int16)

    # Compute reference
    h_next_ref_q, c_next_ref_q = lstm_ref.forward(x_q, h_prev_q, c_prev_q)

    dut._log.info(f"Input size: {INPUT_SIZE}, Hidden size: {HIDDEN_SIZE}")
    dut._log.info(f"x: {fixed_to_float(x_q, Q3_5)}")
    dut._log.info(f"h_prev: {fixed_to_float(h_prev_q, Q3_5)}")
    dut._log.info(f"c_prev: {fixed_to_float(c_prev_q, Q6_10)}")

    # The test approach: lstm_cell.sv receives PRE-COMPUTED pre-activations (pe_i, pe_f, pe_o, pe_g)
    # and outputs c_next, h_next. We need to compute these pre-activations using the reference model's
    # matrix multiplication logic to ensure bit-exact matching.
    
    # First, get the expected outputs from the full reference model
    h_next_ref_q, c_next_ref_q = lstm_ref.forward(x_q, h_prev_q, c_prev_q)
    
    # Now we need to compute the pre-activations that would produce these outputs
    # Use the reference model's internal computation
    from model.fixed_point import matrix_vector_multiply_fixed
    
    # Compute pre-activations using proper fixed-point functions
    gates_pre = {}
    for gate in ['i', 'f', 'o', 'g']:
        # Matrix-vector multiply: W_ih @ x
        ih_out = matrix_vector_multiply_fixed(
            lstm_ref.W_ih_q[gate], x_q,
            Q3_5, Q3_5, Q22_10, Q22_10
        )
        # Matrix-vector multiply: W_hh @ h_prev  
        hh_out = matrix_vector_multiply_fixed(
            lstm_ref.W_hh_q[gate], h_prev_q,
            Q3_5, Q3_5, Q22_10, Q22_10
        )
        # Add both products + bias
        sum_wh = ih_out + hh_out
        bias_q22_10 = lstm_ref.bias_q[gate].astype(np.int32) << 5  # Q3.5 to Q22.10
        gates_pre[gate] = sum_wh + bias_q22_10

    # Test one element at a time (since our EPU processes one element per cycle)
    for idx in range(HIDDEN_SIZE):
        # Get pre-activations for this element
        pe_i_val = int(gates_pre['i'][idx])
        pe_f_val = int(gates_pre['f'][idx])
        pe_o_val = int(gates_pre['o'][idx])
        pe_g_val = int(gates_pre['g'][idx])

        # Set inputs
        dut.pe_i.value = to_unsigned(pe_i_val, 32)
        dut.pe_f.value = to_unsigned(pe_f_val, 32)
        dut.pe_o.value = to_unsigned(pe_o_val, 32)
        dut.pe_g.value = to_unsigned(pe_g_val, 32)
        dut.c_prev.value = to_unsigned(int(c_prev_q[idx]), 16)
        dut.enable.value = 1

        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")

        # Check outputs
        c_next_hw = to_signed(int(dut.c_next.value), 16)
        h_next_hw = to_signed(int(dut.h_next.value), 8)

        c_next_ref = int(c_next_ref_q[idx])
        h_next_ref = int(h_next_ref_q[idx])

        dut._log.info(f"Element {idx}: c_next HW={c_next_hw} Ref={c_next_ref}, "
                     f"h_next HW={h_next_hw} Ref={h_next_ref}")

        assert c_next_hw == c_next_ref, f"Element {idx}: c_next mismatch"
        assert h_next_hw == h_next_ref, f"Element {idx}: h_next mismatch"

    dut._log.info("✓ LSTM cell single timestep test passed!")


@cocotb.test(skip=True)
async def test_lstm_cell_sequence(dut):
    """Test LSTM cell over multiple timesteps"""

    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    dut._log.info("Testing LSTM cell sequence")

    # Small test
    INPUT_SIZE = 2
    HIDDEN_SIZE = 4
    SEQ_LENGTH = 3

    np.random.seed(123)
    lstm_ref = LSTMReference(INPUT_SIZE, HIDDEN_SIZE)

    # Initial state
    h_state = np.zeros(HIDDEN_SIZE, dtype=np.int8)
    c_state = np.zeros(HIDDEN_SIZE, dtype=np.int16)

    # Process sequence
    for t in range(SEQ_LENGTH):
        x_float = np.random.randn(INPUT_SIZE) * 0.3
        x_q = float_to_fixed(x_float, Q3_5).astype(np.int8)

        # Reference forward
        h_next_ref, c_next_ref = lstm_ref.forward(x_q, h_state, c_state)

        dut._log.info(f"Timestep {t}:")

        # Compute pre-activations using proper fixed-point functions (matching reference model)
        from model.fixed_point import matrix_vector_multiply_fixed
        gates_pre = {}
        for gate in ['i', 'f', 'o', 'g']:
            ih_out = matrix_vector_multiply_fixed(
                lstm_ref.W_ih_q[gate], x_q, Q3_5, Q3_5, Q22_10, Q22_10
            )
            hh_out = matrix_vector_multiply_fixed(
                lstm_ref.W_hh_q[gate], h_state, Q3_5, Q3_5, Q22_10, Q22_10
            )
            sum_wh = ih_out + hh_out
            bias_q22_10 = lstm_ref.bias_q[gate].astype(np.int32) << 5
            gates_pre[gate] = sum_wh + bias_q22_10

        # Process each element
        h_hw = np.zeros(HIDDEN_SIZE, dtype=np.int8)
        c_hw = np.zeros(HIDDEN_SIZE, dtype=np.int16)

        for idx in range(HIDDEN_SIZE):
            # Get pre-activations for this element
            pe_i = int(gates_pre['i'][idx])
            pe_f = int(gates_pre['f'][idx])
            pe_o = int(gates_pre['o'][idx])
            pe_g = int(gates_pre['g'][idx])

            dut.pe_i.value = to_unsigned(pe_i, 32)
            dut.pe_f.value = to_unsigned(pe_f, 32)
            dut.pe_o.value = to_unsigned(pe_o, 32)
            dut.pe_g.value = to_unsigned(pe_g, 32)
            dut.c_prev.value = to_unsigned(int(c_state[idx]), 16)
            dut.enable.value = 1

            await RisingEdge(dut.clk)
            await Timer(1, unit="ns")

            c_hw[idx] = to_signed(int(dut.c_next.value), 16)
            h_hw[idx] = to_signed(int(dut.h_next.value), 8)

        # Check all elements match
        c_match = np.all(c_hw == c_next_ref)
        h_match = np.all(h_hw == h_next_ref)

        dut._log.info(f"  c_match: {c_match}, h_match: {h_match}")

        assert c_match, f"t={t}: Cell state mismatch"
        assert h_match, f"t={t}: Hidden state mismatch"

        # Update state for next timestep
        h_state = h_hw
        c_state = c_hw

    dut._log.info("✓ LSTM cell sequence test passed!")
