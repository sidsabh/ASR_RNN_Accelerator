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
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    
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
    
    # Test Case 1: Load Bias + First Product
    weight = 10
    data = 5
    bias = 100
    expected_acc = bias + (weight * data)
    
    dut.weight.value = weight
    dut.data_in.value = data
    dut.bias.value = bias
    dut.load_bias.value = 1
    dut.en.value = 1
    
    await RisingEdge(dut.clk)
    # Check output (registered)
    # Wait for propagation? No, output is assign data_out = acc, acc is registered.
    # So output should be available after the clock edge we just waited for?
    # cocotb RisingEdge returns *after* the edge.
    # But values sampled are pre-edge? No, values read are current values.
    # In synchronous logic, we drive inputs, wait for edge, then check outputs?
    # Usually: drive inputs, wait edge (design captures), wait edge (to let design update outputs?), check.
    # Or: drive inputs, wait edge. The `acc` updates at this edge.
    # If we read immediately after await RisingEdge, we read the updated value (in delta cycle).
    
    # Let's wait a tiny bit to be safe or just read.
    from cocotb.triggers import Timer
    await Timer(1, units="ns") 
    
    got = dut.data_out.value.signed_integer
    assert got == expected_acc, f"Case 1 Failed: Got {got}, Expected {expected_acc}"
    dut._log.info(f"Case 1 Pass: {got}")
    
    # Test Case 2: Accumulate
    weight2 = -3
    data2 = 4
    expected_acc += (weight2 * data2)
    
    dut.weight.value = weight2
    dut.data_in.value = data2
    dut.load_bias.value = 0 # Accumulate
    
    await RisingEdge(dut.clk)
    await Timer(1, units="ns")
    
    got = dut.data_out.value.signed_integer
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
        await Timer(1, units="ns")
        
        got = dut.data_out.value.signed_integer
        assert got == expected_acc, f"Random {i} Failed: Got {got}, Expected {expected_acc}"

    dut._log.info("All tests passed!")
