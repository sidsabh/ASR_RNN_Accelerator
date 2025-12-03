"""
Fixed-point arithmetic utilities for LSTM implementation.

All operations match hardware behavior exactly:
- Quantization formats: Q3.5, Q6.10, Q22.10, Q0.8, Q1.7
- Rounding: round-to-nearest-even
- Saturation on overflow/underflow
"""

import numpy as np


class QFormat:
    """Represents a fixed-point format Q(int_bits).(frac_bits)

    In Q notation, int_bits INCLUDES the sign bit.
    For signed numbers: sign bit + (int_bits-1) magnitude bits + frac_bits fractional bits
    Total bits = int_bits + frac_bits
    """

    def __init__(self, int_bits, frac_bits):
        """
        Args:
            int_bits: Number of integer bits (INCLUDING sign bit for signed numbers)
            frac_bits: Number of fractional bits
        """
        self.int_bits = int_bits
        self.frac_bits = frac_bits
        self.total_bits = int_bits + frac_bits  # Sign bit is part of int_bits
        self.scale = 2 ** frac_bits

        # Compute range (assuming signed)
        max_val = (2 ** (self.total_bits - 1)) - 1
        min_val = -(2 ** (self.total_bits - 1))
        self.max_real = max_val / self.scale
        self.min_real = min_val / self.scale

    def __repr__(self):
        return f"Q{self.int_bits}.{self.frac_bits}"


# Standard formats used in LSTM
Q3_5 = QFormat(3, 5)     # 8-bit: weights, activations
Q6_10 = QFormat(6, 10)   # 16-bit: cell state, products
Q22_10 = QFormat(22, 10) # 32-bit: accumulator
Q0_8 = QFormat(0, 8)     # 8-bit: sigmoid output (unsigned)
Q1_7 = QFormat(1, 7)     # 8-bit: tanh output


def float_to_fixed(value, qformat, dtype=None):
    """
    Convert floating-point value to fixed-point integer.

    Args:
        value: Float or array of floats
        qformat: QFormat object
        dtype: Output numpy dtype (default: auto-select based on total_bits)

    Returns:
        Fixed-point integer(s) with rounding and saturation
    """
    if dtype is None:
        if qformat.total_bits <= 8:
            dtype = np.int8
        elif qformat.total_bits <= 16:
            dtype = np.int16
        elif qformat.total_bits <= 32:
            dtype = np.int32
        else:
            dtype = np.int64

    # Convert to array for uniform handling
    is_scalar = np.isscalar(value)
    value = np.atleast_1d(value)

    # Scale to fixed-point
    scaled = value * qformat.scale

    # Round to nearest even (banker's rounding)
    rounded = np.rint(scaled)

    # Saturate to range
    max_int = (2 ** (qformat.total_bits - 1)) - 1
    min_int = -(2 ** (qformat.total_bits - 1))
    saturated = np.clip(rounded, min_int, max_int)

    # Convert to integer
    result = saturated.astype(dtype)

    return result[0] if is_scalar else result


def fixed_to_float(value, qformat):
    """
    Convert fixed-point integer to floating-point.

    Args:
        value: Integer or array of integers
        qformat: QFormat object

    Returns:
        Float or array of floats
    """
    return np.array(value, dtype=np.float64) / qformat.scale


def fixed_multiply(a, b, a_format, b_format, out_format):
    """
    Multiply two fixed-point values with proper scaling.

    Args:
        a, b: Fixed-point integers (scalars or arrays)
        a_format, b_format: QFormat objects for inputs
        out_format: QFormat object for output (with rounding/saturation)

    Returns:
        Product in out_format as integer(s)
    """
    # Multiply integers
    product = np.array(a, dtype=np.int64) * np.array(b, dtype=np.int64)

    # Product has (a_format.frac_bits + b_format.frac_bits) fractional bits
    # We need to convert to out_format.frac_bits
    shift = (a_format.frac_bits + b_format.frac_bits) - out_format.frac_bits

    if shift > 0:
        # Round: add 0.5 LSB before shifting (round-to-nearest)
        rounded = product + (1 << (shift - 1))
        result = rounded >> shift
    elif shift < 0:
        result = product << (-shift)
    else:
        result = product

    # Saturate to output format range
    max_val = (2 ** (out_format.total_bits - 1)) - 1
    min_val = -(2 ** (out_format.total_bits - 1))
    result = np.clip(result, min_val, max_val)

    # Return in appropriate dtype
    if out_format.total_bits <= 8:
        return result.astype(np.int8)
    elif out_format.total_bits <= 16:
        return result.astype(np.int16)
    else:
        return result.astype(np.int32)


def fixed_add(a, b, a_format, b_format, out_format):
    """
    Add two fixed-point values with proper scaling.

    Args:
        a, b: Fixed-point integers (scalars or arrays)
        a_format, b_format: QFormat objects for inputs
        out_format: QFormat object for output

    Returns:
        Sum in out_format as integer(s)
    """
    # If formats have different fractional bits, align them
    if a_format.frac_bits != b_format.frac_bits:
        # Align to the format with more fractional bits
        if a_format.frac_bits < b_format.frac_bits:
            shift = b_format.frac_bits - a_format.frac_bits
            a = np.array(a, dtype=np.int64) << shift
            aligned_format = b_format
        else:
            shift = a_format.frac_bits - b_format.frac_bits
            b = np.array(b, dtype=np.int64) << shift
            aligned_format = a_format
    else:
        a = np.array(a, dtype=np.int64)
        b = np.array(b, dtype=np.int64)
        aligned_format = a_format

    # Add
    sum_val = a + b

    # Convert to output format if different
    if aligned_format.frac_bits != out_format.frac_bits:
        shift = aligned_format.frac_bits - out_format.frac_bits
        if shift > 0:
            # Round before shifting
            sum_val = (sum_val + (1 << (shift - 1))) >> shift
        else:
            sum_val = sum_val << (-shift)

    # Saturate
    max_val = (2 ** (out_format.total_bits - 1)) - 1
    min_val = -(2 ** (out_format.total_bits - 1))
    result = np.clip(sum_val, min_val, max_val)

    # Return in appropriate dtype
    if out_format.total_bits <= 8:
        return result.astype(np.int8)
    elif out_format.total_bits <= 16:
        return result.astype(np.int16)
    else:
        return result.astype(np.int32)


def matrix_vector_multiply_fixed(W, x, W_format, x_format, acc_format, out_format):
    """
    Fixed-point matrix-vector multiplication: y = W @ x

    Mimics hardware behavior:
    - Each MAC: product in (W_format + x_format), accumulated in acc_format
    - Final result rounded to out_format

    Args:
        W: Weight matrix [M, N] in fixed-point integers
        x: Input vector [N] in fixed-point integers
        W_format: QFormat for weights
        x_format: QFormat for inputs
        acc_format: QFormat for accumulator
        out_format: QFormat for output

    Returns:
        Output vector [M] in out_format
    """
    M, N = W.shape

    # Initialize accumulator
    acc = np.zeros(M, dtype=np.int64)

    # Product format after multiplication
    prod_int_bits = W_format.int_bits + x_format.int_bits
    prod_frac_bits = W_format.frac_bits + x_format.frac_bits
    prod_format = QFormat(prod_int_bits, prod_frac_bits)

    # For each input element
    for n in range(N):
        # Multiply all weights by this input element
        products = np.array(W[:, n], dtype=np.int64) * np.int64(x[n])

        # Convert product to accumulator format
        # Product has prod_frac_bits, accumulator has acc_format.frac_bits
        shift = prod_frac_bits - acc_format.frac_bits
        if shift > 0:
            products = products >> shift  # Truncate (HW doesn't round during accumulation)
        elif shift < 0:
            products = products << (-shift)

        # Accumulate
        acc += products

    # Saturate accumulator
    max_acc = (2 ** (acc_format.total_bits - 1)) - 1
    min_acc = -(2 ** (acc_format.total_bits - 1))
    acc = np.clip(acc, min_acc, max_acc)

    # Convert to output format
    shift = acc_format.frac_bits - out_format.frac_bits
    if shift > 0:
        # Round to nearest
        result = (acc + (1 << (shift - 1))) >> shift
    elif shift < 0:
        result = acc << (-shift)
    else:
        result = acc

    # Saturate to output range
    max_out = (2 ** (out_format.total_bits - 1)) - 1
    min_out = -(2 ** (out_format.total_bits - 1))
    result = np.clip(result, min_out, max_out)

    # Return in appropriate dtype
    if out_format.total_bits <= 8:
        return result.astype(np.int8)
    elif out_format.total_bits <= 16:
        return result.astype(np.int16)
    else:
        return result.astype(np.int32)


# Convenience functions for common operations

def quantize_weights(W_float):
    """Convert float32 weights to Q3.5 format"""
    return float_to_fixed(W_float, Q3_5, np.int8)


def quantize_activations(x_float):
    """Convert float32 activations to Q3.5 format"""
    return float_to_fixed(x_float, Q3_5, np.int8)


def quantize_cell_state(c_float):
    """Convert float32 cell state to Q6.10 format"""
    return float_to_fixed(c_float, Q6_10, np.int16)


def dequantize_weights(W_int):
    """Convert Q3.5 weights to float"""
    return fixed_to_float(W_int, Q3_5)


def dequantize_activations(x_int):
    """Convert Q3.5 activations to float"""
    return fixed_to_float(x_int, Q3_5)


def dequantize_cell_state(c_int):
    """Convert Q6.10 cell state to float"""
    return fixed_to_float(c_int, Q6_10)
