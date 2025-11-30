import numpy as np

class FixedPoint:
    def __init__(self, width, frac_bits, signed=True):
        self.width = width
        self.frac_bits = frac_bits
        self.signed = signed
        if signed:
            self.min_val = -(2**(width - 1))
            self.max_val = (2**(width - 1)) - 1
        else:
            self.min_val = 0
            self.max_val = (2**width) - 1
        self.scale = 2**frac_bits

    def quantize(self, float_val):
        """Quantize a float value to the fixed-point integer representation."""
        scaled = float_val * self.scale
        rounded = np.round(scaled)
        clipped = np.clip(rounded, self.min_val, self.max_val)
        return clipped.astype(np.int64)

    def dequantize(self, int_val):
        """Dequantize a fixed-point integer to float."""
        return int_val / self.scale

def fp_mul(a, b, shift):
    """
    Fixed-point multiplication.
    a, b: integer representations
    shift: number of bits to right shift the result (usually sum of frac_bits of a and b minus desired frac_bits)
    """
    res = a * b
    return res >> shift

def fp_add(a, b):
    """Fixed-point addition."""
    return a + b

def sigmoid_lut(x, lut_size=256, input_range=(-8, 8)):
    """
    Approximation of sigmoid using a LUT.
    x: input float
    """
    # This is a placeholder for the actual hardware LUT behavior
    return 1 / (1 + np.exp(-x))

def tanh_lut(x, lut_size=256, input_range=(-4, 4)):
    """
    Approximation of tanh using a LUT.
    x: input float
    """
    # This is a placeholder for the actual hardware LUT behavior
    return np.tanh(x)
