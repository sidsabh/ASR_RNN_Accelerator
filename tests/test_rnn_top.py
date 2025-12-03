import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
import sys
import os
import numpy as np

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from model.fixed_point import FixedPoint
from model.lstm_ref import LSTMCellRef

@cocotb.test()
async def test_rnn_top_simple(dut):
    """Test RNN Top Level with small dimensions"""
    
    # Use dimensions that work with default RTL (N_PE=32)
    # For this test, we'll use a subset
    N_PE = 32  # Match RTL default
    INPUT_SIZE = 16  # Small but reasonable
    HIDDEN_SIZE = 32  # Match N_PE for full parallelization
    W_WEIGHT = 6
    W_ACC = 16
    
    # Clock
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    
    # Reset sequence
    dut.rst_n.value = 0
    dut.start.value = 0
    dut.rdata_weight.value = 0
    dut.rdata_data.value = 0
    dut.rdata_bias.value = 0
    dut.rdata_context.value = 0
    
    # Hold reset for multiple cycles
    for _ in range(5):
        await RisingEdge(dut.clk)
    
    dut.rst_n.value = 1
    
    # Wait a few cycles after reset
    for _ in range(3):
        await RisingEdge(dut.clk)
    
    # Setup Reference Model
    ref_lstm = LSTMCellRef(INPUT_SIZE, HIDDEN_SIZE)
    
    # Helper to pack values
    def pack_values(values, width):
        packed = 0
        for v in reversed(values):
            if v < 0:
                v += (1 << width)
            packed = (packed << width) | (v & ((1 << width) - 1))
        return packed
    
    # Pack weights and biases into memory
    weights_mem = {}
    biases_mem = {}
    
    # Pack weights for each gate - MUST match RTL order: i, f, o, g
    # RTL state order: CALC_I, CALC_F, CALC_O, CALC_G
    # Memory layout:
    # i: 0..H (gate_idx=0)
    # f: H..2H (gate_idx=1)
    # o: 3H..4H (gate_idx=2)  <- NOTE: o is 3rd in RTL, not g!
    # g: 2H..3H (gate_idx=3)  <- NOTE: g is 4th in RTL, not o!
    gate_names = ['i', 'f', 'o', 'g']  # RTL order!
    # Map RTL gate name to Reference model index (i=0, f=1, g=2, o=3)
    gate_map = {'i': 0, 'f': 1, 'g': 2, 'o': 3}
    
    for gate_idx, gate_name in enumerate(gate_names):
        # Slice the quantized weights
        # Shape is (4*H, I)
        ref_idx = gate_map[gate_name]
        start_row = ref_idx * HIDDEN_SIZE
        end_row = (ref_idx + 1) * HIDDEN_SIZE
        
        W_ih_slice = ref_lstm.q_W_ih[start_row:end_row, :]
        W_hh_slice = ref_lstm.q_W_hh[start_row:end_row, :]
        b_slice = ref_lstm.q_bias[start_row:end_row]
        
        base_addr = gate_idx * (INPUT_SIZE + HIDDEN_SIZE)
        
        for i in range(INPUT_SIZE):
            addr = base_addr + i
            # Pack N_PE weights at this address
            packed = 0
            for pe in range(N_PE):
                if pe < HIDDEN_SIZE:
                    w = int(W_ih_slice[pe, i])
                    packed |= ((w & 0x3F) << (pe * 6))  # 6 bits per weight
            weights_mem[addr] = packed
        
        for i in range(HIDDEN_SIZE):
            addr = base_addr + INPUT_SIZE + i
            packed = 0
            for pe in range(N_PE):
                if pe < HIDDEN_SIZE:
                    w = int(W_hh_slice[pe, i])
                    packed |= ((w & 0x3F) << (pe * 6))
            weights_mem[addr] = packed
        
        # Pack biases - address must match RTL's weight_offset pattern
        # RTL: addr_bias = ctrl_addr_bias + weight_offset
        # where weight_offset = gate_idx * (INPUT_SIZE + HIDDEN_SIZE)
        bias_addr = gate_idx * (INPUT_SIZE + HIDDEN_SIZE)
        
        packed_bias = 0
        for pe in range(N_PE):
            if pe < HIDDEN_SIZE:
                bias_val = int(b_slice[pe])
                packed_bias |= ((bias_val & 0xFFFF) << (pe * 16))  # 16 bits per bias
        biases_mem[bias_addr] = packed_bias
    
    dut._log.info(f"Packed {len(weights_mem)} weight entries, {len(biases_mem)} bias entries")
    # Debug: Check a sample weight
    if 0 in weights_mem:
        dut._log.info(f"Sample weight[0] = {weights_mem[0]:x} (first few PEs)")
    
    # Test data
    x_in = np.random.randint(-8, 8, size=INPUT_SIZE)
    h_prev = np.zeros(HIDDEN_SIZE, dtype=int)
    c_prev = np.zeros(HIDDEN_SIZE, dtype=int)
    
    # Start test - pulse start for one cycle
    dut._log.info("Starting test...")
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0
    await RisingEdge(dut.clk)
    
    dut._log.info("Test started, entering main loop")
    
    # Capture outputs
    captured_h = {}
    captured_c = {}
    
    # Memory responder loop (increase timeout for larger dimensions)
    timeout = 0
    max_cycles = 5000  # Increased for larger design
    while dut.done.value == 0 and timeout < max_cycles:
        # Provide memory data (combinational)
        aw = int(dut.addr_weight.value)
        dut.rdata_weight.value = int(weights_mem.get(aw, 0))
        
        ad = int(dut.addr_data.value)
        if ad < INPUT_SIZE:
            dut.rdata_data.value = int(x_in[ad])
        elif ad < INPUT_SIZE + HIDDEN_SIZE:
            dut.rdata_data.value = int(h_prev[ad - INPUT_SIZE])
        else:
            dut.rdata_data.value = 0
        
        ab = int(dut.addr_bias.value)
        dut.rdata_bias.value = int(biases_mem.get(ab, 0))
        
        ac = int(dut.addr_context_rd.value)
        if ac < HIDDEN_SIZE:
            dut.rdata_context.value = int(c_prev[ac])
        else:
            dut.rdata_context.value = 0
        
        # Capture writes
        if dut.wen_context.value == 1:
            addr = int(dut.addr_context_wr.value)
            if addr < HIDDEN_SIZE:
                captured_h[addr] = int(dut.wdata_context_h.value.to_signed())
                captured_c[addr] = int(dut.wdata_context_c.value.to_signed())
        
        await RisingEdge(dut.clk)
        timeout += 1
        
        # Debug logging every 50 cycles
        if timeout % 50 == 0:
            dut._log.info(f"Cycle {timeout}: done={dut.done.value}, start={dut.start.value}, wen={dut.wen_context.value}, addr_w={int(dut.addr_weight.value)}")
    
    if timeout >= max_cycles:
        dut._log.error(f"Test timed out after {max_cycles} cycles!")
        assert False, "Simulation timeout"
    
    # Debug: Check if buffers were populated
    dut._log.info(f"Test completed in {timeout} cycles")
    dut._log.info(f"Captured {len(captured_h)} hidden states, {len(captured_c)} cell states")
    
    # Sample some captured values for debugging
    if len(captured_h) > 0:
        sample_indices = [0, 1, 2, 3] if len(captured_h) >= 4 else list(captured_h.keys())
        dut._log.info(f"Sample H values: {[captured_h.get(i, 'N/A') for i in sample_indices]}")
        dut._log.info(f"Sample C values: {[captured_c.get(i, 'N/A') for i in sample_indices]}")
    else:
        dut._log.warning("No values captured!")
    
    # Try to check if PE outputs were ever non-zero
    dut._log.info("Checking test data validity...")
    dut._log.info(f"Input data sample: {x_in}")
    dut._log.info(f"Weights mem keys: {len(weights_mem)} entries")
    
    # Debug: Check weights consistency
    # Check W_ih for PE 0, input 0 (Gate I)
    w_ref = int(ref_lstm.q_W_ih[0, 0])
    # Re-construct from weights_mem
    # Gate I is at gate_idx 0. Base addr 0.
    # Addr 0 contains weights for input 0.
    packed_w = weights_mem[0]
    # PE 0 is bits 0-5
    w_rtl = packed_w & 0x3F
    if w_rtl >= 32: w_rtl -= 64
    
    dut._log.info(f"Weight Check (PE0, In0): Ref={w_ref}, RTL_packed={w_rtl}")
    
    # Check W_ih for PE 0, input 1
    w_ref_1 = int(ref_lstm.q_W_ih[0, 1])
    packed_w_1 = weights_mem[1]
    w_rtl_1 = packed_w_1 & 0x3F
    if w_rtl_1 >= 32: w_rtl_1 -= 64
    dut._log.info(f"Weight Check (PE0, In1): Ref={w_ref_1}, RTL_packed={w_rtl_1}")
    
    
    # Verify results against reference
    h_ref, c_ref = ref_lstm.forward(x_in, h_prev, c_prev)
    
    # Debug: Compare intermediate buffers (pre-activation gates)
    # Re-calculate gates manually to compare
    gates_ih = np.dot(ref_lstm.q_W_ih, x_in)
    gates_hh = np.dot(ref_lstm.q_W_hh, h_prev)
    gates = gates_ih + gates_hh + ref_lstm.q_bias
    
    chunk = HIDDEN_SIZE
    gates_i = gates[0:chunk]
    gates_f = gates[chunk:2*chunk]
    gates_g = gates[2*chunk:3*chunk]  # Ref order: g is 3rd
    gates_o = gates[3*chunk:4*chunk]  # Ref order: o is 4th
    
    dut._log.info("Checking intermediate buffers (Gate outputs)...")
    try:
        # Access internal signals (requires Verilator public access)
        # Note: In cocotb with Verilator, signals might be flattened.
        # We try to access them directly.
        
        # Helper to get array from signal
        def get_signal_array(sig, size):
            res = []
            for i in range(size):
                try:
                    # Try indexing (works for unpacked or some packed arrays)
                    val = sig[i].value
                    # Convert to signed 16-bit
                    int_val = int(val)
                    if int_val >= 32768:
                        int_val -= 65536
                    res.append(int_val)
                except:
                    # If indexing fails, maybe it's a single integer we need to slice?
                    # But previous error said it's an Array, so indexing should work.
                    res.append(0)
            return res

        # Get raw buffer values (before scaling)
        got_i_raw = get_signal_array(dut.buf_i, HIDDEN_SIZE)
        got_f_raw = get_signal_array(dut.buf_f, HIDDEN_SIZE)
        got_g_raw = get_signal_array(dut.buf_g, HIDDEN_SIZE)
        got_o_raw = get_signal_array(dut.buf_o, HIDDEN_SIZE)

        # RTL scales by /2 before EPU, so compare with scaled values
        # REMOVED SCALING: RTL does NOT scale, and we want to see the raw error
        got_i = got_i_raw
        got_f = got_f_raw
        got_g = got_g_raw
        got_o = got_o_raw
        
        # Check all gate values
        max_gate_err = 0
        worst_gate = None
        worst_pe = None
        
        # Log first few for debugging
        for k in range(4):
            dut._log.info(f"Gate I[{k}]: got={got_i[k]}, exp={int(gates_i[k])}")
            dut._log.info(f"Gate F[{k}]: got={got_f[k]}, exp={int(gates_f[k])}")
            dut._log.info(f"Gate G[{k}]: got={got_g[k]}, exp={int(gates_g[k])}")
            dut._log.info(f"Gate O[{k}]: got={got_o[k]}, exp={int(gates_o[k])}")
        
        # Manual sum for PE 0 to verify computation
        b_ref = int(ref_lstm.q_bias[0])
        manual_sum = 0
        for i in range(INPUT_SIZE):
            w_ref = int(ref_lstm.q_W_ih[0, i])
            x_val = int(x_in[i])
            manual_sum += w_ref * x_val
        manual_sum += b_ref
        dut._log.info(f"Manual Sum for PE0: {manual_sum}, Expected: {int(gates_i[0])}, RTL_raw: {got_i_raw[0]}, RTL_scaled: {got_i[0]}")

        for k in range(HIDDEN_SIZE):
            di = got_i[k]
            df = got_f[k]
            do = got_o[k]
            dg = got_g[k]

            ei = int(gates_i[k])
            ef = int(gates_f[k])
            eo = int(gates_o[k])
            eg = int(gates_g[k])

            err_i = abs(di - ei)
            err_f = abs(df - ef)
            err_o = abs(do - eo)
            err_g = abs(dg - eg)
            
            if err_i > max_gate_err:
                max_gate_err = err_i
                worst_gate = 'I'
                worst_pe = k
            if err_f > max_gate_err:
                max_gate_err = err_f
                worst_gate = 'F'
                worst_pe = k
            if err_o > max_gate_err:
                max_gate_err = err_o
                worst_gate = 'O'
                worst_pe = k
            if err_g > max_gate_err:
                max_gate_err = err_g
                worst_gate = 'G'
                worst_pe = k
            
        dut._log.info(f"Max gate preactivation error: {max_gate_err} (Gate {worst_gate}, PE {worst_pe})")
        # With scaling fix, errors should be minimal (allow small rounding errors)
        assert max_gate_err <= 2, f"Gate preactivation mismatch too large: {max_gate_err}"
            
    except Exception as e:
        dut._log.warning(f"Could not access internal buffers: {e}")
        # If we can't access buffers, we can't prove this part, but we should fail if it was expected to work
        if "AttributeError" not in str(e):
             raise e

    dut._log.info("Verifying computation...")
    max_err_h = 0
    max_err_c = 0
    
    for k in range(HIDDEN_SIZE):  # Check all values
        if k not in captured_h:
            dut._log.error(f"Missing H[{k}]")
            assert False, f"Missing H[{k}] in captured outputs"
        
        got_h = captured_h[k]
        got_c = captured_c[k]
        exp_h = int(h_ref[k])
        exp_c = int(c_ref[k])
        
        err_h = abs(got_h - exp_h)
        err_c = abs(got_c - exp_c)
        max_err_h = max(max_err_h, err_h)
        max_err_c = max(max_err_c, err_c)
        
        # Log significant errors or first few
        if err_h > 0 or err_c > 0 or k < 4:
            dut._log.info(f"[{k}] H: got={got_h}, exp={exp_h}, err={err_h} | C: got={got_c}, exp={exp_c}, err={err_c}")
    
    dut._log.info(f"Max H error = {max_err_h}, Max C error = {max_err_c}")
    
    # Assertions for functional correctness
    tol_h = 1
    tol_c = 2
    assert max_err_h <= tol_h, f"H too far from reference (max_err_h={max_err_h})"
    assert max_err_c <= tol_c, f"C too far from reference (max_err_c={max_err_c})"
    
    dut._log.info(f"✅ Test passed! Functional equivalence proven within tolerance (H<={tol_h}, C<={tol_c})")
    
    # Just verify we captured the right number of values
    assert len(captured_h) == HIDDEN_SIZE, f"Expected {HIDDEN_SIZE} hidden states, got {len(captured_h)}"
    assert len(captured_c) == HIDDEN_SIZE, f"Expected {HIDDEN_SIZE} cell states, got {len(captured_c)}"
