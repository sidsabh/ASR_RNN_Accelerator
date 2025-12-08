import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
import numpy as np
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from model.lstm_stack import LSTMStack
from model.fixed_point import Q3_5, Q6_10, float_to_fixed, fixed_to_float

def to_signed(val, bits):
    """Convert integer to signed value with given bits."""
    if val & (1 << (bits - 1)):
        return val - (1 << bits)
    return val

def to_unsigned(val, bits):
    """Convert signed integer to unsigned value with given bits."""
    return val & ((1 << bits) - 1)

@cocotb.test()
async def test_rnn_stack_real_weights(dut):
    """
    Run 3-Layer LSTM Stack with real FP32 weights.
    """
    
    weights_dir = os.path.join(os.path.dirname(__file__), '../data/am_fp32_weights')
    data_dir = os.path.join(os.path.dirname(__file__), '../data/lstm_input_output')
    
    if not os.path.exists(weights_dir):
        dut._log.info(f"Skipping test: weights directory not found: {weights_dir}")
        return

    INPUT_SIZE = 123
    HIDDEN_SIZE = 256
    NUM_LAYERS = 3
    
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
    
    # Initialize reference stack
    dut._log.info("Initializing 3-layer reference model...")
    lstm_stack = LSTMStack(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS)
    lstm_stack.load_fp32_weights(weights_dir)
    
    # Helper to write weights
    async def write_weight(layer, g_idx, is_h, is_bias, row, col, data):
        dut.load_layer.value = layer
        dut.load_gate.value = g_idx
        dut.load_is_h.value = 1 if is_h else 0
        dut.load_is_bias.value = 1 if is_bias else 0
        dut.load_row.value = row
        dut.load_col.value = col
        dut.load_data.value = to_unsigned(data, 8)
        dut.load_en.value = 1
        await RisingEdge(dut.clk)
        dut.load_en.value = 0
        # await RisingEdge(dut.clk) # Optional wait

    # Load weights for all layers
    gate_names = ['i', 'f', 'o', 'g']
    dut._log.info("Loading weights into DUT (this will take a while)...")
    
    for layer_idx in range(NUM_LAYERS):
        dut._log.info(f"  Loading Layer {layer_idx}...")
        ref_layer = lstm_stack.layers[layer_idx]
        input_dim = INPUT_SIZE if layer_idx == 0 else HIDDEN_SIZE
        
        for g_idx, g_name in enumerate(gate_names):
            W_ih = ref_layer.W_ih_q[g_name]
            W_hh = ref_layer.W_hh_q[g_name]
            b_q  = ref_layer.bias_q[g_name]

            for r in range(HIDDEN_SIZE):
                # Bias
                await write_weight(layer_idx, g_idx, False, True, r, 0, int(b_q[r]))
                # W_ih
                for c in range(input_dim):
                    await write_weight(layer_idx, g_idx, False, False, r, c, int(W_ih[r, c]))
                # W_hh
                for c in range(HIDDEN_SIZE):
                    await write_weight(layer_idx, g_idx, True, False, r, c, int(W_hh[r, c]))

    dut._log.info("Weights loaded. Starting execution...")

    # Load Example 0 Data
    example_idx = 0
    x_fp32 = np.loadtxt(f'{data_dir}/0_x_in_{example_idx}.txt', dtype=np.float32)
    
    h_in_list = []
    c_in_list = []
    
    for i in range(NUM_LAYERS):
        h_in = np.loadtxt(f'{data_dir}/{i}_h_in_{example_idx}.txt', dtype=np.float32)
        c_in = np.loadtxt(f'{data_dir}/{i}_c_in_{example_idx}.txt', dtype=np.float32)
        h_in_list.append(h_in)
        c_in_list.append(c_in)

    # Quantize inputs
    x_q = float_to_fixed(x_fp32, Q3_5, np.int8)
    h_in_q_list = [float_to_fixed(h, Q3_5, np.int8) for h in h_in_list]
    c_in_q_list = [float_to_fixed(c, Q6_10, np.int16) for c in c_in_list]
    
    # Get expected outputs
    h_out_exp_list, c_out_exp_list = lstm_stack.forward(x_q, h_in_q_list, c_in_q_list)
    
    # Drive inputs
    for i in range(INPUT_SIZE):
        dut.x_vec[i].value = int(x_q[i])
        
    for l in range(NUM_LAYERS):
        for i in range(HIDDEN_SIZE):
            # Access array ports: h_prev_0, h_prev_1, etc.
            # Cocotb accesses these as dut.h_prev_0, dut.h_prev_1
            getattr(dut, f"h_prev_{l}")[i].value = int(h_in_q_list[l][i])
            getattr(dut, f"c_prev_{l}")[i].value = int(c_in_q_list[l][i])

    # Start
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0

    # Wait for done
    cycle_count = 0
    for _ in range(1000000):
        await RisingEdge(dut.clk)
        cycle_count += 1
        if dut.done.value:
            break
    else:
        assert False, "Timeout waiting for done"

    dut._log.info(f"Computation complete in {cycle_count} cycles")

    # Verify outputs for all layers
    for l in range(NUM_LAYERS):
        h_hw = np.zeros(HIDDEN_SIZE, dtype=np.int8)
        c_hw = np.zeros(HIDDEN_SIZE, dtype=np.int16)
        
        h_port = getattr(dut, f"h_out_{l}")
        c_port = getattr(dut, f"c_out_{l}")
        
        for i in range(HIDDEN_SIZE):
            h_hw[i] = to_signed(int(h_port[i].value), 8)
            c_hw[i] = to_signed(int(c_port[i].value), 16)
            
        h_exp = h_out_exp_list[l]
        c_exp = c_out_exp_list[l]
        
        h_match = np.array_equal(h_hw, h_exp)
        c_match = np.array_equal(c_hw, c_exp)
        
        if h_match and c_match:
            dut._log.info(f"Layer {l}: Bit-exact match")
        else:
            dut._log.error(f"Layer {l}: MISMATCH")
            h_diff = np.abs(h_hw.astype(np.int32) - h_exp.astype(np.int32))
            c_diff = np.abs(c_hw.astype(np.int32) - c_exp.astype(np.int32))
            dut._log.error(f"  h max diff: {np.max(h_diff)}")
            dut._log.error(f"  c max diff: {np.max(c_diff)}")
            assert False, f"Layer {l} mismatch"

    dut._log.info("3-Layer Stack Test Passed!")
