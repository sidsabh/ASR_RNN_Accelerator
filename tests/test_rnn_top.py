"""
Integration test for rnn_top (simulation-friendly, no BRAM).

Loads weights/bias from the Python reference model, feeds x/h_prev/c_prev,
and checks that h_out/c_out match the reference outputs exactly.
"""

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from model.lstm_reference import LSTMReference
from model.fixed_point import (
    Q3_5, Q6_10,
    float_to_fixed, fixed_to_float
)


def to_unsigned(val, bits):
    val = int(val)
    if val < 0:
        return val + (1 << bits)
    return val


def to_signed(val, bits):
    val = int(val)
    if val >= (1 << (bits - 1)):
        return val - (1 << bits)
    return val


@cocotb.test()
async def test_rnn_top_small(dut):
    """Run one LSTM step and compare to Python reference (small dims)."""

    # Only meaningful when DUT is built with small params; otherwise skip
    if int(dut.INPUT_SIZE) != 4 or int(dut.HIDDEN_SIZE) != 4:
        dut._log.info("Skipping small test because DUT params are not 4x4")
        return

    INPUT_SIZE = 4
    HIDDEN_SIZE = 4

    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    # Reset
    dut.rst_n.value = 0
    dut.start.value = 0
    dut.load_en.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    # Build reference model
    np.random.seed(123)
    lstm_ref = LSTMReference(INPUT_SIZE, HIDDEN_SIZE)

    # Random inputs
    x_float = np.random.randn(INPUT_SIZE) * 0.3
    h_prev_float = np.random.randn(HIDDEN_SIZE) * 0.3
    c_prev_float = np.random.randn(HIDDEN_SIZE) * 0.3

    x_q = float_to_fixed(x_float, Q3_5).astype(np.int8)
    h_prev_q = float_to_fixed(h_prev_float, Q3_5).astype(np.int8)
    c_prev_q = float_to_fixed(c_prev_float, Q6_10).astype(np.int16)

    # Expected outputs
    h_exp, c_exp = lstm_ref.forward(x_q, h_prev_q, c_prev_q)

    # Map gate order: 0:i,1:f,2:o,3:g
    gate_names = ['i', 'f', 'o', 'g']

    async def write_weight(g_idx, is_h, is_bias, row, col, data):
        dut.load_gate.value = g_idx
        dut.load_is_h.value = 1 if is_h else 0
        dut.load_is_bias.value = 1 if is_bias else 0
        dut.load_row.value = row
        dut.load_col.value = col
        dut.load_data.value = to_unsigned(data, 8)
        dut.load_en.value = 1
        await RisingEdge(dut.clk)
        dut.load_en.value = 0
        await RisingEdge(dut.clk)

    # Load W_x, W_h, bias
    for g_idx, g_name in enumerate(gate_names):
        W_ih = lstm_ref.W_ih_q[g_name]
        W_hh = lstm_ref.W_hh_q[g_name]
        b_q  = lstm_ref.bias_q[g_name]

        for r in range(HIDDEN_SIZE):
            # Bias
            await write_weight(g_idx, False, True, r, 0, int(b_q[r]))
            # W_x
            for c in range(INPUT_SIZE):
                await write_weight(g_idx, False, False, r, c, int(W_ih[r, c]))
            # W_h
            for c in range(HIDDEN_SIZE):
                await write_weight(g_idx, True, False, r, c, int(W_hh[r, c]))

    # Drive x, h_prev, c_prev vectors
    for i in range(INPUT_SIZE):
        dut.x_vec[i].value = to_unsigned(x_q[i], 8)
    for i in range(HIDDEN_SIZE):
        dut.h_prev[i].value = to_unsigned(h_prev_q[i], 8)
        dut.c_prev[i].value = to_unsigned(c_prev_q[i], 16)

    # Start
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0

    # Wait for done
    for _ in range(500):  # plenty of cycles
        await RisingEdge(dut.clk)
        if dut.done.value:
            break
    else:
        assert False, "Timeout waiting for done"

    # Read outputs
    h_hw = np.zeros(HIDDEN_SIZE, dtype=np.int8)
    c_hw = np.zeros(HIDDEN_SIZE, dtype=np.int16)
    for i in range(HIDDEN_SIZE):
        h_hw[i] = to_signed(int(dut.h_out[i].value), 8)
        c_hw[i] = to_signed(int(dut.c_out[i].value), 16)

    dut._log.info(f"h_hw={h_hw}, h_ref={h_exp}")
    dut._log.info(f"c_hw={c_hw}, c_ref={c_exp}")

    # Compare
    assert np.array_equal(h_hw, h_exp), f"h mismatch: HW={h_hw}, REF={h_exp}"
    assert np.array_equal(c_hw, c_exp), f"c mismatch: HW={c_hw}, REF={c_exp}"

    dut._log.info("✓ rnn_top small test passed (bit-exact)")


@cocotb.test()
async def test_rnn_top_large(dut):
    """Run one LSTM step at 123x256 dims to match paper (may be slow)."""

    # Only meaningful when DUT is built with large params; otherwise skip
    if int(dut.INPUT_SIZE) != 123 or int(dut.HIDDEN_SIZE) != 256:
        dut._log.info("Skipping large test because DUT params are not 123x256")
        return

    INPUT_SIZE = 123
    HIDDEN_SIZE = 256

    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    # Reset
    dut.rst_n.value = 0
    dut.start.value = 0
    dut.load_en.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    # Reference model with small weights to avoid saturation
    np.random.seed(321)
    lstm_ref = LSTMReference(INPUT_SIZE, HIDDEN_SIZE)
    for g in ['i', 'f', 'o', 'g']:
        # scale down weights to keep products small
        lstm_ref.W_ih[g] *= 0.25
        lstm_ref.W_hh[g] *= 0.25
    lstm_ref.quantize_weights()

    # Random inputs
    x_float = np.random.randn(INPUT_SIZE) * 0.2
    h_prev_float = np.random.randn(HIDDEN_SIZE) * 0.2
    c_prev_float = np.random.randn(HIDDEN_SIZE) * 0.2

    x_q = float_to_fixed(x_float, Q3_5).astype(np.int8)
    h_prev_q = float_to_fixed(h_prev_float, Q3_5).astype(np.int8)
    c_prev_q = float_to_fixed(c_prev_float, Q6_10).astype(np.int16)

    # Expected outputs
    h_exp, c_exp = lstm_ref.forward(x_q, h_prev_q, c_prev_q)

    gate_names = ['i', 'f', 'o', 'g']

    async def write_weight(g_idx, is_h, is_bias, row, col, data):
        dut.load_gate.value = g_idx
        dut.load_is_h.value = 1 if is_h else 0
        dut.load_is_bias.value = 1 if is_bias else 0
        dut.load_row.value = row
        dut.load_col.value = col
        dut.load_data.value = to_unsigned(data, 8)
        dut.load_en.value = 1
        await RisingEdge(dut.clk)
        dut.load_en.value = 0
        await RisingEdge(dut.clk)

    # Load weights/bias (this is large and slow but needed for exactness)
    for g_idx, g_name in enumerate(gate_names):
        W_ih = lstm_ref.W_ih_q[g_name]
        W_hh = lstm_ref.W_hh_q[g_name]
        b_q  = lstm_ref.bias_q[g_name]

        for r in range(HIDDEN_SIZE):
            await write_weight(g_idx, False, True, r, 0, int(b_q[r]))
            for c in range(INPUT_SIZE):
                await write_weight(g_idx, False, False, r, c, int(W_ih[r, c]))
            for c in range(HIDDEN_SIZE):
                await write_weight(g_idx, True, False, r, c, int(W_hh[r, c]))

    # Drive vectors
    for i in range(INPUT_SIZE):
        dut.x_vec[i].value = to_unsigned(x_q[i], 8)
    for i in range(HIDDEN_SIZE):
        dut.h_prev[i].value = to_unsigned(h_prev_q[i], 8)
        dut.c_prev[i].value = to_unsigned(c_prev_q[i], 16)

    # Start
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0

    # Wait for done (allow plenty of cycles)
    for _ in range(500000):  # generous for large dims
        await RisingEdge(dut.clk)
        if dut.done.value:
            break
    else:
        assert False, "Timeout waiting for done on large test"

    # Read outputs
    h_hw = np.zeros(HIDDEN_SIZE, dtype=np.int8)
    c_hw = np.zeros(HIDDEN_SIZE, dtype=np.int16)
    for i in range(HIDDEN_SIZE):
        h_hw[i] = to_signed(int(dut.h_out[i].value), 8)
        c_hw[i] = to_signed(int(dut.c_out[i].value), 16)

    dut._log.info("Large test complete")
    assert np.array_equal(h_hw, h_exp), "h mismatch (large)"
    assert np.array_equal(c_hw, c_exp), "c mismatch (large)"


@cocotb.test()
async def test_rnn_top_real_weights(dut):
    """Run LSTM step with real weights from data/lstm_layer0 or am_epoch20.pt."""
    
    # Check for text weights directory
    text_weights_dir = os.path.join(os.path.dirname(__file__), '../data/lstm_layer0')
    
    use_text_weights = os.path.exists(text_weights_dir) and os.path.isdir(text_weights_dir)
    
    if not use_text_weights:
        dut._log.info(f"Skipping real weights test: neither {text_weights_dir} found")
        return

    INPUT_SIZE = 123
    HIDDEN_SIZE = 256
    
    # Check DUT dims
    if int(dut.INPUT_SIZE) != INPUT_SIZE or int(dut.HIDDEN_SIZE) != HIDDEN_SIZE:
        dut._log.info("Skipping real weights test because DUT params are not 123x256")
        return

    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    
    # Reset
    dut.rst_n.value = 0
    dut.start.value = 0
    dut.load_en.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)
    
    # Initialize reference with real weights
    lstm_ref = LSTMReference(INPUT_SIZE, HIDDEN_SIZE)
    
    if use_text_weights:
        dut._log.info(f"Loading weights from directory: {text_weights_dir}")
        lstm_ref.load_text_weights(text_weights_dir)
    
    # Random inputs (or we could load inputs too if available, but random is fine for checking equivalence)
    np.random.seed(42)
    x_float = np.random.randn(INPUT_SIZE) * 0.5
    h_prev_float = np.random.randn(HIDDEN_SIZE) * 0.5
    c_prev_float = np.random.randn(HIDDEN_SIZE) * 0.5
    
    x_q = float_to_fixed(x_float, Q3_5).astype(np.int8)
    h_prev_q = float_to_fixed(h_prev_float, Q3_5).astype(np.int8)
    c_prev_q = float_to_fixed(c_prev_float, Q6_10).astype(np.int16)
    
    # Expected outputs
    h_exp, c_exp = lstm_ref.forward(x_q, h_prev_q, c_prev_q)
    
    gate_names = ['i', 'f', 'o', 'g']

    async def write_weight(g_idx, is_h, is_bias, row, col, data):
        dut.load_gate.value = g_idx
        dut.load_is_h.value = 1 if is_h else 0
        dut.load_is_bias.value = 1 if is_bias else 0
        dut.load_row.value = row
        dut.load_col.value = col
        dut.load_data.value = to_unsigned(data, 8)
        dut.load_en.value = 1
        await RisingEdge(dut.clk)
        dut.load_en.value = 0
        await RisingEdge(dut.clk)

    # Load weights/bias
    dut._log.info("Loading weights into DUT (this may take a while)...")
    for g_idx, g_name in enumerate(gate_names):
        W_ih = lstm_ref.W_ih_q[g_name]
        W_hh = lstm_ref.W_hh_q[g_name]
        b_q  = lstm_ref.bias_q[g_name]

        for r in range(HIDDEN_SIZE):
            await write_weight(g_idx, False, True, r, 0, int(b_q[r]))
            for c in range(INPUT_SIZE):
                await write_weight(g_idx, False, False, r, c, int(W_ih[r, c]))
            for c in range(HIDDEN_SIZE):
                await write_weight(g_idx, True, False, r, c, int(W_hh[r, c]))

    dut._log.info("Weights loaded. Starting execution...")

    # Drive vectors
    for i in range(INPUT_SIZE):
        dut.x_vec[i].value = to_unsigned(x_q[i], 8)
    for i in range(HIDDEN_SIZE):
        dut.h_prev[i].value = to_unsigned(h_prev_q[i], 8)
        dut.c_prev[i].value = to_unsigned(c_prev_q[i], 16)

    # Start
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0

    # Wait for done
    for _ in range(1000000):  # Generous timeout
        await RisingEdge(dut.clk)
        if dut.done.value:
            break
    else:
        assert False, "Timeout waiting for done"

    # Read outputs
    h_hw = np.zeros(HIDDEN_SIZE, dtype=np.int8)
    c_hw = np.zeros(HIDDEN_SIZE, dtype=np.int16)
    for i in range(HIDDEN_SIZE):
        h_hw[i] = to_signed(int(dut.h_out[i].value), 8)
        c_hw[i] = to_signed(int(dut.c_out[i].value), 16)

    dut._log.info("Real weights test complete")
    
    # Check for mismatches
    h_diff = np.abs(h_hw - h_exp)
    c_diff = np.abs(c_hw - c_exp)
    
    if np.any(h_diff > 0) or np.any(c_diff > 0):
        dut._log.error(f"Max h diff: {np.max(h_diff)}")
        dut._log.error(f"Max c diff: {np.max(c_diff)}")
        dut._log.error(f"h_hw sample: {h_hw[:10]}")
        dut._log.error(f"h_exp sample: {h_exp[:10]}")
    
    assert np.array_equal(h_hw, h_exp), "h mismatch with real weights"
    assert np.array_equal(c_hw, c_exp), "c mismatch with real weights"

