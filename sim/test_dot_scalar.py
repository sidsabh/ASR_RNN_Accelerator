from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
import cocotb
import random

N = 8
W = 16

@cocotb.test()
async def test_dot_scalar(dut):
    # Start a 100 MHz clock (10 ns period)
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())

    # Reset
    dut.rst.value = 1
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst.value = 0

    # random inputs
    a = [random.randint(-5, 5) for _ in range(N)]
    b = [random.randint(-5, 5) for _ in range(N)]
    scalar = 3  # matches parameter

    # drive arrays
    for i in range(N):
        getattr(dut, f"a{i}").value = a[i]
        getattr(dut, f"b{i}").value = b[i]

    # compute expected
    expected = sum(ai * bi for ai, bi in zip(a, b)) + scalar

    # start
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0

    # wait a few cycles
    for _ in range(5): await RisingEdge(dut.clk)
    got = dut.y.value.signed_integer

    assert got == expected, f"Got {got}, expected {expected}"
    dut._log.info(f"PASS: {got} == {expected}")
