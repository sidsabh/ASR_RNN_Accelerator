import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
import random
import sys
import os
import numpy as np

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from model.fixed_point import FixedPoint, fp_mul, sigmoid_lut, tanh_lut

@cocotb.test()
async def test_lstm_epu(dut):
    """Test LSTM EPU logic"""
    
    # Parameters
    W_ACC = 16
    W_CELL = 16
    W_DATA = 8
    
    # Clock
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    
    # Reset
    dut.rst_n.value = 0
    dut.en.value = 0
    dut.gate_i_in.value = 0
    dut.gate_f_in.value = 0
    dut.gate_o_in.value = 0
    dut.gate_g_in.value = 0
    dut.c_prev.value = 0
    
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)
    
    # Fixed point helpers
    fp_gate = FixedPoint(width=8, frac_bits=8, signed=False) # Q0.8 (sigmoid)
    fp_tanh = FixedPoint(width=8, frac_bits=7, signed=True)  # Q1.7 (tanh)
    fp_cell = FixedPoint(width=16, frac_bits=10, signed=True) # Q6.10
    fp_signal = FixedPoint(width=8, frac_bits=5, signed=True) # Q3.5
    
    # Test Case 1: Random inputs
    for i in range(10):
        # Generate random inputs (simulating accumulator output)
        # Accumulator is 16-bit.
        # We assume top 8 bits are used for LUT address.
        # Input range to LUT is approx -4 to 4.
        # So accumulator value should be in range that maps to this.
        # If we just use random 16-bit, we cover the whole range.
        
        gate_i_in = random.randint(-32768, 32767)
        gate_f_in = random.randint(-32768, 32767)
        gate_o_in = random.randint(-32768, 32767)
        gate_g_in = random.randint(-32768, 32767)
        c_prev = random.randint(-32768, 32767)
        
        dut.gate_i_in.value = gate_i_in
        dut.gate_f_in.value = gate_f_in
        dut.gate_o_in.value = gate_o_in
        dut.gate_g_in.value = gate_g_in
        dut.c_prev.value = c_prev
        dut.en.value = 1
        
        await RisingEdge(dut.clk)
        from cocotb.triggers import Timer
        await Timer(1, unit="ns")

        # Compute expected
        # 1. LUT lookups (matching RTL saturate_acc function)
        def saturate_acc(val):
            """Saturate 16-bit accumulator to 8-bit address (Q3.5)
            Extracts bits [11:4] with saturation checking [14:11]
            """
            # Convert to unsigned representation
            if val < 0:
                val += 65536

            sign = (val >> 15) & 1
            if sign == 0:  # Positive
                # Check overflow: any bits set in [14:11]
                if (val >> 11) & 0xF:
                    return 127
                else:
                    return (val >> 4) & 0xFF
            else:  # Negative
                # Check underflow: not all bits set in [14:11]
                if ((val >> 11) & 0xF) != 0xF:
                    return -128
                else:
                    addr = (val >> 4) & 0xFF
                    if addr >= 128:
                        addr -= 256
                    return addr

        def get_lut_val(val, func, fp_out):
            # Use RTL saturation function
            addr = saturate_acc(val)

            # Convert address to float input (Q3.5)
            x_float = addr / 32.0
            y_float = func(x_float)
            return fp_out.quantize(y_float)

        sig_i = get_lut_val(gate_i_in, lambda x: 1/(1+np.exp(-x)), fp_gate)
        sig_f = get_lut_val(gate_f_in, lambda x: 1/(1+np.exp(-x)), fp_gate)
        sig_o = get_lut_val(gate_o_in, lambda x: 1/(1+np.exp(-x)), fp_gate)
        tanh_g = get_lut_val(gate_g_in, np.tanh, fp_tanh)
        
        # 2. Cell Update
        # c_t = f * c_prev + i * g
        # Shifts from RTL: SHIFT_MUL_F=8, SHIFT_MUL_I=5
        term1 = fp_mul(sig_f, c_prev, shift=8)
        term2 = fp_mul(sig_i, tanh_g, shift=5)
        c_t_expected = term1 + term2
        # Wrap to 16-bit (RTL does not saturate in current code, just assigns)
        # But wait, RTL uses `logic signed [W_CELL-1:0] c_t_next`.
        # If it overflows, it wraps.
        # Python ints don't wrap. We need to simulate wrapping.
        
        # Helper to wrap signed n-bit
        def wrap(val, bits):
            limit = 1 << (bits - 1)
            val = val & ((1 << bits) - 1)
            if val >= limit:
                val -= (1 << bits)
            return val
            
        c_t_expected = wrap(c_t_expected, 16)
        
        # 3. Hidden State
        # h_t = o * tanh(c_t)
        # Tanh LUT on c_t (uses saturate_cell function)
        def saturate_cell(val):
            """Saturate 16-bit cell state to 8-bit address (Q3.5)
            Extracts bits [12:5] with saturation checking [14:12]
            """
            # Convert to unsigned representation
            if val < 0:
                val += 65536

            sign = (val >> 15) & 1
            if sign == 0:  # Positive
                # Check overflow: any bits set in [14:12]
                if (val >> 12) & 0x7:
                    return 127
                else:
                    return (val >> 5) & 0xFF
            else:  # Negative
                # Check underflow: not all bits set in [14:12]
                if ((val >> 12) & 0x7) != 0x7:
                    return -128
                else:
                    addr = (val >> 5) & 0xFF
                    if addr >= 128:
                        addr -= 256
                    return addr

        addr_c = saturate_cell(c_t_expected)
        x_float = addr_c / 32.0
        y_float = np.tanh(x_float)
        tanh_c = fp_tanh.quantize(y_float)
        
        # Shift from RTL: SHIFT_MUL_O=10
        h_t_expected = fp_mul(sig_o, tanh_c, shift=10)
        h_t_expected = wrap(h_t_expected, 8)
        
        # Check outputs
        got_c = dut.c_t.value.to_signed()
        got_h = dut.h_t.value.to_signed()
        
        if got_c != c_t_expected or got_h != h_t_expected:
            dut._log.info(f"Mismatch at i={i}")
            dut._log.info(f"Inputs: i={gate_i_in}, f={gate_f_in}, o={gate_o_in}, g={gate_g_in}, c={c_prev}")
            dut._log.info(f"LUTs: sig_i={sig_i}, sig_f={sig_f}, sig_o={sig_o}, tanh_g={tanh_g}")
            dut._log.info(f"Terms: term1={term1}, term2={term2}")
            dut._log.info(f"C_t: Got {got_c}, Exp {c_t_expected}")
            dut._log.info(f"Tanh_c: {tanh_c}")
            dut._log.info(f"H_t: Got {got_h}, Exp {h_t_expected}")
        
        assert got_c == c_t_expected, f"C_t mismatch: Got {got_c}, Exp {c_t_expected}"
        assert got_h == h_t_expected, f"H_t mismatch: Got {got_h}, Exp {h_t_expected}"
        
    dut._log.info("All tests passed")
