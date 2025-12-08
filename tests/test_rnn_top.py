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

    dut._log.info("rnn_top small test passed (bit-exact)")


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
    """
    Run LSTM with real FP32 weights from am_fp32_weights.
    
    Tests all 10 examples from lstm_input_output directory and
    verifies bit-exact match with reference model. Measures cycle
    counts for performance analysis.
    """
    
    # Check for FP32 weights directory
    weights_dir = os.path.join(os.path.dirname(__file__), '../data/am_fp32_weights')
    data_dir = os.path.join(os.path.dirname(__file__), '../data/lstm_input_output')
    
    if not os.path.exists(weights_dir):
        dut._log.info(f"Skipping test: weights directory not found: {weights_dir}")
        return
    
    if not os.path.exists(data_dir):
        dut._log.info(f"Skipping test: test data directory not found: {data_dir}")
        return

    INPUT_SIZE = 123
    HIDDEN_SIZE = 256
    LAYER_IDX = 0  # Test layer 0
    
    # Check DUT dims
    if int(dut.INPUT_SIZE) != INPUT_SIZE or int(dut.HIDDEN_SIZE) != HIDDEN_SIZE:
        dut._log.info(f"Skipping test: DUT has INPUT_SIZE={int(dut.INPUT_SIZE)}, "
                      f"HIDDEN_SIZE={int(dut.HIDDEN_SIZE)}, expected {INPUT_SIZE}x{HIDDEN_SIZE}")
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
    
    # Initialize reference with FP32 weights
    dut._log.info(f"Initializing reference model for layer {LAYER_IDX}...")
    lstm_ref = LSTMReference(INPUT_SIZE, HIDDEN_SIZE)
    lstm_ref.load_fp32_weights(LAYER_IDX, weights_dir)
    
    # Helper function to load test data
    def load_test_example(example_idx):
        """Load test inputs and outputs for given example."""
        x_fp32 = np.loadtxt(
            os.path.join(data_dir, f"{LAYER_IDX}_x_in_{example_idx}.txt"),
            dtype=np.float32
        )
        h_in_fp32 = np.loadtxt(
            os.path.join(data_dir, f"{LAYER_IDX}_h_in_{example_idx}.txt"),
            dtype=np.float32
        )
        c_in_fp32 = np.loadtxt(
            os.path.join(data_dir, f"{LAYER_IDX}_c_in_{example_idx}.txt"),
            dtype=np.float32
        )
        h_out_fp32 = np.loadtxt(
            os.path.join(data_dir, f"{LAYER_IDX}_h_out_{example_idx}.txt"),
            dtype=np.float32
        )
        c_out_fp32 = np.loadtxt(
            os.path.join(data_dir, f"{LAYER_IDX}_c_out_{example_idx}.txt"),
            dtype=np.float32
        )
        return x_fp32, h_in_fp32, c_in_fp32, h_out_fp32, c_out_fp32
    
    gate_names = ['i', 'f', 'o', 'g']

    async def write_weight(g_idx, is_h, is_bias, row, col, data):
        """Write a single weight value to DUT."""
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

    # Load weights into DUT (this is slow but only done once)
    dut._log.info("Loading weights into DUT (this will take a while)...")
    weight_load_start = cocotb.utils.get_sim_time('ns')
    
    for g_idx, g_name in enumerate(gate_names):
        W_ih = lstm_ref.W_ih_q[g_name]
        W_hh = lstm_ref.W_hh_q[g_name]
        b_q  = lstm_ref.bias_q[g_name]

        for r in range(HIDDEN_SIZE):
            # Load bias
            await write_weight(g_idx, False, True, r, 0, int(b_q[r]))
            # Load W_ih (input weights)
            for c in range(INPUT_SIZE):
                await write_weight(g_idx, False, False, r, c, int(W_ih[r, c]))
            # Load W_hh (hidden weights)
            for c in range(HIDDEN_SIZE):
                await write_weight(g_idx, True, False, r, c, int(W_hh[r, c]))

    weight_load_end = cocotb.utils.get_sim_time('ns')
    weight_load_time_ns = weight_load_end - weight_load_start
    dut._log.info(f"Weights loaded in {weight_load_time_ns:,} ns")

    # Run all 10 test examples
    num_examples = 10
    results = []
    
    dut._log.info(f"\nRunning {num_examples} test examples...")
    
    for example_idx in range(num_examples):
        dut._log.info(f"\n{'='*60}")
        dut._log.info(f"Example {example_idx}")
        dut._log.info(f"{'='*60}")
        
        # Load test data
        x_fp32, h_in_fp32, c_in_fp32, h_out_fp32_expected, c_out_fp32_expected = \
            load_test_example(example_idx)
        
        # Quantize inputs
        x_q = float_to_fixed(x_fp32, Q3_5).astype(np.int8)
        h_prev_q = float_to_fixed(h_in_fp32, Q3_5).astype(np.int8)
        c_prev_q = float_to_fixed(c_in_fp32, Q6_10).astype(np.int16)
        
        # Get expected outputs from reference model
        h_exp, c_exp = lstm_ref.forward(x_q, h_prev_q, c_prev_q)
        
        # Drive input vectors
        for i in range(INPUT_SIZE):
            dut.x_vec[i].value = to_unsigned(x_q[i], 8)
        for i in range(HIDDEN_SIZE):
            dut.h_prev[i].value = to_unsigned(h_prev_q[i], 8)
            dut.c_prev[i].value = to_unsigned(c_prev_q[i], 16)

        # Start computation and measure cycles
        cycle_start = 0
        dut.start.value = 1
        await RisingEdge(dut.clk)
        cycle_start = 1
        dut.start.value = 0

        # Wait for done
        cycle_count = cycle_start
        timeout = 1000000
        for _ in range(timeout):
            await RisingEdge(dut.clk)
            cycle_count += 1
            if dut.done.value:
                break
        else:
            assert False, f"Timeout waiting for done on example {example_idx}"

        dut._log.info(f"  Computation complete in {cycle_count} cycles")

        # Read outputs
        h_hw = np.zeros(HIDDEN_SIZE, dtype=np.int8)
        c_hw = np.zeros(HIDDEN_SIZE, dtype=np.int16)
        for i in range(HIDDEN_SIZE):
            h_hw[i] = to_signed(int(dut.h_out[i].value), 8)
            c_hw[i] = to_signed(int(dut.c_out[i].value), 16)

        # Compare with reference
        h_match = np.array_equal(h_hw, h_exp)
        c_match = np.array_equal(c_hw, c_exp)
        
        if h_match and c_match:
            dut._log.info(f"  Bit-exact match with reference model")
        else:
            h_diff = np.abs(h_hw.astype(np.int32) - h_exp.astype(np.int32))
            c_diff = np.abs(c_hw.astype(np.int32) - c_exp.astype(np.int32))
            dut._log.error(f"  ✗ MISMATCH!")
            
            # Print h mismatches
            h_err_indices = np.where(h_diff > 0)[0]
            dut._log.error(f"    h: {len(h_err_indices)} errors, max_diff={np.max(h_diff)}")
            for idx in h_err_indices:
                dut._log.error(f"      h[{idx}]: HW={h_hw[idx]}, REF={h_exp[idx]}, Diff={h_diff[idx]}")
                
            # Print c mismatches
            c_err_indices = np.where(c_diff > 0)[0]
            dut._log.error(f"    c: {len(c_err_indices)} errors, max_diff={np.max(c_diff)}")
            for idx in c_err_indices:
                dut._log.error(f"      c[{idx}]: HW={c_hw[idx]}, REF={c_exp[idx]}, Diff={c_diff[idx]}")
        
        results.append({
            'example': example_idx,
            'cycles': cycle_count,
            'h_match': h_match,
            'c_match': c_match
        })
        
        # Assert on first failure
        assert h_match, f"Example {example_idx}: h output mismatch"
        assert c_match, f"Example {example_idx}: c output mismatch"

    # Summary
    dut._log.info(f"\n{'='*60}")
    dut._log.info("TEST SUMMARY")
    dut._log.info(f"{'='*60}")
    dut._log.info(f"Total examples: {num_examples}")
    dut._log.info(f"All passed: {all(r['h_match'] and r['c_match'] for r in results)}")
    
    cycle_counts = [r['cycles'] for r in results]
    dut._log.info(f"\nCycle Counts:")
    dut._log.info(f"  Min:  {min(cycle_counts):,} cycles")
    dut._log.info(f"  Max:  {max(cycle_counts):,} cycles")
    dut._log.info(f"  Mean: {np.mean(cycle_counts):,.1f} cycles")
    
    dut._log.info(f"\nALL {num_examples} TESTS PASSED - Bit-exact match!")
