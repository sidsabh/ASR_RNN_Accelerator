import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
import random

@cocotb.test()
async def test_pe(dut):
    """Test Processing Element MAC operation"""
    
    # Parameters (must match RTL default or overridden)
    W_WEIGHT = 6
    W_DATA = 8
    W_ACC = 16
    
    # Clock
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    
    # Reset
    dut.rst_n.value = 0
    dut.en.value = 0
    dut.load_bias.value = 0
    dut.weight.value = 0
    dut.data_in.value = 0
    dut.bias.value = 0
    
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)
    
    # Test Case 1: Load Bias (pure bias load, ignores weight*data)
    weight = 10
    data = 5
    bias = 100
    expected_acc = bias  # RTL now does pure bias load: acc <= bias (ignores product)

    dut.weight.value = weight
    dut.data_in.value = data
    dut.bias.value = bias
    dut.load_bias.value = 1
    dut.en.value = 1

    await RisingEdge(dut.clk)

    from cocotb.triggers import Timer
    await Timer(1, unit="ns")

    got = dut.data_out.value.to_signed()
    assert got == expected_acc, f"Case 1 Failed: Got {got}, Expected {expected_acc}"
    dut._log.info(f"Case 1 Pass: {got}")
    
    # Test Case 2: Accumulate (now adds weight*data to accumulator)
    weight2 = -3
    data2 = 4
    expected_acc += (weight2 * data2)

    dut.weight.value = weight2
    dut.data_in.value = data2
    dut.load_bias.value = 0  # Accumulate

    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")

    got = dut.data_out.value.to_signed()
    assert got == expected_acc, f"Case 2 Failed: Got {got}, Expected {expected_acc}"
    dut._log.info(f"Case 2 Pass: {got}")
    
    # Test Case 3: Random Sequence
    for i in range(10):
        w = random.randint(-(2**(W_WEIGHT-1)), (2**(W_WEIGHT-1))-1)
        d = random.randint(-(2**(W_DATA-1)), (2**(W_DATA-1))-1)

        expected_acc += (w * d)
        # Check for overflow in python model to warn?
        # RTL will wrap around if overflow.
        # Let's keep expected_acc within 16-bit range for this test or handle wrap.
        # Python ints are arbitrary precision.
        # We should simulate 16-bit wrapping if we want exact match.

        # Simple wrap simulation
        expected_acc = expected_acc & 0xFFFF
        if expected_acc >= 0x8000:
            expected_acc -= 0x10000

        dut.weight.value = w
        dut.data_in.value = d

        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")

        got = dut.data_out.value.to_signed()
        assert got == expected_acc, f"Random {i} Failed: Got {got}, Expected {expected_acc}"

    dut._log.info("All tests passed!")
