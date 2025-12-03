import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
import random

@cocotb.test()
async def test_pe_array(dut):
    """Test PE Array parallel operation"""
    
    # Parameters
    N_PE = 32 # Default
    W_WEIGHT = 6
    W_DATA = 8
    W_ACC = 16
    
    # Clock
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    
    # Reset
    dut.rst_n.value = 0
    dut.en.value = 0
    dut.load_bias.value = 0
    dut.data_in.value = 0
    dut.weights.value = 0
    dut.biases.value = 0
    
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)
    
    # Helper to pack list of integers into a single integer
    def pack_values(values, width):
        packed = 0
        for v in reversed(values): # Index 0 is LSB? No, usually [N-1:0] means index N-1 is MSB.
            # But here [N_PE-1:0][W-1:0]. Element 0 is at bits [W-1:0].
            # So element 0 is LSB.
            # Verilator/SystemVerilog packed array: index 0 is LSB if defined as [N-1:0].
            # Wait, [N-1:0] means N-1 is MSB index.
            # logic [1:0][7:0] a; a[0] is bits 7:0. a[1] is bits 15:8.
            # So packed = (v1 << 8) | v0.
            # So we iterate 0 to N-1.
            
            # Handle negative values (2's complement)
            if v < 0:
                v = (1 << width) + v
            packed = (packed << width) | (v & ((1 << width) - 1))
            
        # Wait, if I shift left, the first element added becomes MSB?
        # packed = (packed << width) | v
        # If I do:
        # for v in values: packed = (packed << width) | v
        # Then values[0] is MSB?
        # If values = [v0, v1], packed = (v0 << w) | v1.
        # Then packed[2w-1:w] is v0. packed[w-1:0] is v1.
        # So v0 is at higher bits (index 1).
        # But in SV: a[0] is LSB.
        # So we want v0 at LSB.
        # So we should process reversed(values)?
        # If values = [v0, v1].
        # reversed -> v1, v0.
        # packed = v1.
        # packed = (v1 << w) | v0.
        # Then v0 is LSB. Correct.
        return packed

    def unpack_values(packed_int, count, width):
        values = []
        mask = (1 << width) - 1
        for _ in range(count):
            val = packed_int & mask
            # Sign extend
            if val & (1 << (width - 1)):
                val -= (1 << width)
            values.append(val)
            packed_int >>= width
        return values

    # Test Case 1: Parallel Load Bias (pure bias load, ignores weight*data)
    data = 5
    weights = [random.randint(-10, 10) for _ in range(N_PE)]
    biases = [random.randint(0, 100) for _ in range(N_PE)]

    dut.data_in.value = data
    dut.weights.value = pack_values(weights, W_WEIGHT)
    dut.biases.value = pack_values(biases, W_ACC)
    dut.load_bias.value = 1
    dut.en.value = 1

    await RisingEdge(dut.clk)
    from cocotb.triggers import Timer
    await Timer(1, unit="ns")

    # Check outputs
    # Read as single integer
    try:
        out_int = dut.data_out.value.to_unsigned()
    except ValueError:
        # Handle X/Z
        out_int = 0  # Fail

    got_values = unpack_values(out_int, N_PE, W_ACC)

    for i in range(N_PE):
        expected = biases[i]  # RTL now does pure bias load: acc <= bias (ignores product)
        got = got_values[i]
        assert got == expected, f"PE {i} Failed: Got {got}, Expected {expected}"

    dut._log.info("Case 1 Pass")
    
    # Test Case 2: Accumulate with new data
    data2 = -2
    weights2 = [random.randint(-10, 10) for _ in range(N_PE)]

    dut.data_in.value = data2
    dut.weights.value = pack_values(weights2, W_WEIGHT)
    dut.load_bias.value = 0

    # Update expected (bias was loaded in case 1, now accumulate products)
    expected_accs = [biases[i] + (weights2[i] * data2) for i in range(N_PE)]

    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")

    out_int = dut.data_out.value.to_unsigned()
    got_values = unpack_values(out_int, N_PE, W_ACC)

    for i in range(N_PE):
        got = got_values[i]
        assert got == expected_accs[i], f"PE {i} Accumulate Failed: Got {got}, Expected {expected_accs[i]}"

    dut._log.info("Case 2 Pass")
