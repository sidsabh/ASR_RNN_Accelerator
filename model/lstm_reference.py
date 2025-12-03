"""
LSTM Reference Model with Fixed-Point Arithmetic.

This implementation serves as the golden reference for RTL verification.
All operations use fixed-point arithmetic matching hardware behavior exactly.
"""

import numpy as np
from .fixed_point import (
    Q3_5, Q6_10, Q22_10, Q0_8, Q1_7,
    float_to_fixed, fixed_to_float,
    matrix_vector_multiply_fixed, fixed_multiply, fixed_add
)
from .activation_luts import sigmoid_lut_lookup, tanh_lut_lookup


class LSTMReference:
    """
    Fixed-point LSTM cell reference implementation.

    Dimensions:
        input_size: 123
        hidden_size: 256

    Fixed-point formats:
        Weights/activations: Q3.5 (8-bit signed)
        Cell state: Q6.10 (16-bit signed)
        Accumulator: Q22.10 (32-bit signed)
    """

    def __init__(self, input_size=123, hidden_size=256):
        """
        Initialize LSTM with random quantized weights.

        Args:
            input_size: Input vector dimension
            hidden_size: Hidden state dimension
        """
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Initialize weights (will be replaced by ML team's weights)
        self.initialize_weights()

    def initialize_weights(self):
        """Initialize random weights and quantize to Q3.5"""
        # Generate random float weights (small values to avoid saturation)
        np.random.seed(42)  # For reproducibility

        # Per-gate weights: 4 gates (i, f, o, g)
        # W_ih: input-to-hidden [hidden_size, input_size] per gate
        # W_hh: hidden-to-hidden [hidden_size, hidden_size] per gate
        # bias: [hidden_size] per gate

        self.W_ih = {}
        self.W_hh = {}
        self.bias = {}

        for gate in ['i', 'f', 'o', 'g']:
            # Scale down to fit in Q3.5 range [-4, 4)
            scale = 0.5 / np.sqrt(self.input_size)
            self.W_ih[gate] = np.random.randn(self.hidden_size, self.input_size) * scale

            scale = 0.5 / np.sqrt(self.hidden_size)
            self.W_hh[gate] = np.random.randn(self.hidden_size, self.hidden_size) * scale

            self.bias[gate] = np.zeros(self.hidden_size)

        # Quantize all weights to Q3.5
        self.quantize_weights()

    def quantize_weights(self):
        """Quantize all weights from float to Q3.5 fixed-point"""
        self.W_ih_q = {}
        self.W_hh_q = {}
        self.bias_q = {}

        for gate in ['i', 'f', 'o', 'g']:
            self.W_ih_q[gate] = float_to_fixed(self.W_ih[gate], Q3_5, np.int8)
            self.W_hh_q[gate] = float_to_fixed(self.W_hh[gate], Q3_5, np.int8)
            # Bias is also Q3.5 (will be converted to accumulator format during computation)
            self.bias_q[gate] = float_to_fixed(self.bias[gate], Q3_5, np.int8)
        
    def load_weights(self, W_ih_dict, W_hh_dict, bias_dict):
        """
        Load quantized weights from ML team.

        Args:
            W_ih_dict: Dict of {gate: W_ih array [hidden_size, input_size]} as int8 Q3.5
            W_hh_dict: Dict of {gate: W_hh array [hidden_size, hidden_size]} as int8 Q3.5
            bias_dict: Dict of {gate: bias array [hidden_size]} as int8 Q3.5
        """
        self.W_ih_q = W_ih_dict
        self.W_hh_q = W_hh_dict
        self.bias_q = bias_dict
        
        # Store float versions for inspection (optional)
        self.W_ih = {g: fixed_to_float(w, Q3_5) for g, w in W_ih_dict.items()}
        self.W_hh = {g: fixed_to_float(w, Q3_5) for g, w in W_hh_dict.items()}
        self.bias = {g: fixed_to_float(b, Q3_5) for g, b in bias_dict.items()}

    def forward(self, x_q, h_prev_q, c_prev_q):
        """
        LSTM forward pass with fixed-point arithmetic.

        Args:
            x_q: Input vector [input_size] as int8 Q3.5
            h_prev_q: Previous hidden state [hidden_size] as int8 Q3.5
            c_prev_q: Previous cell state [hidden_size] as int16 Q6.10

        Returns:
            h_t_q: New hidden state [hidden_size] as int8 Q3.5
            c_t_q: New cell state [hidden_size] as int16 Q6.10
        """
        # Compute pre-activation for each gate
        gates_pre = {}

        for gate in ['i', 'f', 'o', 'g']:
            # Matrix-vector multiply: W_ih @ x
            ih_out = matrix_vector_multiply_fixed(
                self.W_ih_q[gate], x_q,
                Q3_5, Q3_5, Q22_10, Q22_10
            )

            # Matrix-vector multiply: W_hh @ h_prev
            hh_out = matrix_vector_multiply_fixed(
                self.W_hh_q[gate], h_prev_q,
                Q3_5, Q3_5, Q22_10, Q22_10
            )

            # Add both products (already in Q22.10)
            sum_wh = ih_out + hh_out

            # Add bias (convert from Q3.5 to Q22.10)
            bias_q22_10 = self.bias_q[gate].astype(np.int32) << (10 - 5)  # Scale up fractional bits

            gates_pre[gate] = sum_wh + bias_q22_10

            # Saturate to Q22.10 range
            max_val = (2**31) - 1
            min_val = -(2**31)
            gates_pre[gate] = np.clip(gates_pre[gate], min_val, max_val)

        # Convert pre-activations to Q3.5 for LUT indexing
        # Q22.10 → Q3.5: shift right by 5, round and saturate
        gates_pre_q3_5 = {}
        for gate in ['i', 'f', 'o', 'g']:
            # Round to nearest
            rounded = (gates_pre[gate] + (1 << 4)) >> 5  # Shift by (10-5) = 5

            # Saturate to Q3.5 range
            max_val = 127  # 8-bit signed max
            min_val = -128
            gates_pre_q3_5[gate] = np.clip(rounded, min_val, max_val).astype(np.int8)

        # Apply activation functions via LUTs
        i_gate = sigmoid_lut_lookup(gates_pre_q3_5['i'])  # Q0.8 unsigned
        f_gate = sigmoid_lut_lookup(gates_pre_q3_5['f'])  # Q0.8 unsigned
        o_gate = sigmoid_lut_lookup(gates_pre_q3_5['o'])  # Q0.8 unsigned
        g_gate = tanh_lut_lookup(gates_pre_q3_5['g'])     # Q1.7 signed

        # Cell state update: c_t = f ⊙ c_prev + i ⊙ g
        # Element-wise multiplication with format conversions

        # f (Q0.8 unsigned) × c_prev (Q6.10) → Q6.18
        # Need to convert to Q6.10 for cell state
        f_c_prod = self._elementwise_multiply_u8_s16(f_gate, c_prev_q, Q0_8, Q6_10, Q6_10)

        # i (Q0.8 unsigned) × g (Q1.7 signed) → Q1.15
        # Need to convert to Q6.10 for cell state
        i_g_prod = self._elementwise_multiply_u8_s8(i_gate, g_gate, Q0_8, Q1_7, Q6_10)

        # Add both terms (both in Q6.10)
        c_t_q = f_c_prod + i_g_prod

        # Saturate to 16-bit Q6.10
        max_val = 32767
        min_val = -32768
        c_t_q = np.clip(c_t_q, min_val, max_val).astype(np.int16)

        # Hidden state update: h_t = o ⊙ tanh(c_t)
        # Apply tanh to cell state
        c_t_tanh = tanh_lut_lookup(self._convert_q6_10_to_q3_5(c_t_q))  # Q1.7

        # o (Q0.8 unsigned) × tanh(c_t) (Q1.7 signed) → Q1.15
        # Need to convert to Q3.5 for hidden state
        h_t_q = self._elementwise_multiply_u8_s8(o_gate, c_t_tanh, Q0_8, Q1_7, Q3_5)

        # Saturate to 8-bit Q3.5
        max_val = 127
        min_val = -128
        h_t_q = np.clip(h_t_q, min_val, max_val).astype(np.int8)

        return h_t_q, c_t_q

    def _elementwise_multiply_u8_s16(self, a_u8, b_s16, a_format, b_format, out_format):
        """
        Element-wise multiply: unsigned 8-bit × signed 16-bit

        Args:
            a_u8: Array of uint8 (Q0.8)
            b_s16: Array of int16 (Q6.10)
            a_format, b_format, out_format: QFormat objects

        Returns:
            Product in out_format
        """
        # Convert to signed for arithmetic
        a_s32 = a_u8.astype(np.int32)
        b_s32 = b_s16.astype(np.int32)

        # Multiply
        prod = a_s32 * b_s32

        # Convert format: (a_format.frac_bits + b_format.frac_bits) → out_format.frac_bits
        shift = (a_format.frac_bits + b_format.frac_bits) - out_format.frac_bits

        if shift > 0:
            # Round to nearest
            prod = (prod + (1 << (shift - 1))) >> shift
        elif shift < 0:
            prod = prod << (-shift)

        # Saturate to output range
        max_val = (2 ** (out_format.total_bits - 1)) - 1
        min_val = -(2 ** (out_format.total_bits - 1))
        prod = np.clip(prod, min_val, max_val)

        return prod.astype(np.int16 if out_format.total_bits <= 16 else np.int32)

    def _elementwise_multiply_u8_s8(self, a_u8, b_s8, a_format, b_format, out_format):
        """
        Element-wise multiply: unsigned 8-bit × signed 8-bit

        Args:
            a_u8: Array of uint8 (Q0.8)
            b_s8: Array of int8 (Q1.7)
            a_format, b_format, out_format: QFormat objects

        Returns:
            Product in out_format
        """
        # Convert to signed for arithmetic
        a_s32 = a_u8.astype(np.int32)
        b_s32 = b_s8.astype(np.int32)

        # Multiply
        prod = a_s32 * b_s32

        # Convert format
        shift = (a_format.frac_bits + b_format.frac_bits) - out_format.frac_bits

        if shift > 0:
            # Round to nearest
            prod = (prod + (1 << (shift - 1))) >> shift
        elif shift < 0:
            prod = prod << (-shift)

        # Saturate to output range
        max_val = (2 ** (out_format.total_bits - 1)) - 1
        min_val = -(2 ** (out_format.total_bits - 1))
        prod = np.clip(prod, min_val, max_val)

        return prod.astype(np.int8 if out_format.total_bits <= 8 else np.int16)

    def _convert_q6_10_to_q3_5(self, x_q6_10):
        """
        Convert Q6.10 (16-bit) to Q3.5 (8-bit) for LUT addressing.

        Args:
            x_q6_10: Array of int16 in Q6.10 format

        Returns:
            Array of int8 in Q3.5 format
        """
        # Shift right by 5 bits (10-5 = 5)
        # Round to nearest
        x_s32 = x_q6_10.astype(np.int32)
        rounded = (x_s32 + (1 << 4)) >> 5

        # Saturate to 8-bit signed range
        saturated = np.clip(rounded, -128, 127)

        return saturated.astype(np.int8)

    def forward_sequence(self, x_seq_q, h_init_q=None, c_init_q=None):
        """
        Run LSTM over a sequence of inputs.

        Args:
            x_seq_q: Sequence of inputs [seq_len, input_size] as int8 Q3.5
            h_init_q: Initial hidden state [hidden_size] as int8 Q3.5 (default: zeros)
            c_init_q: Initial cell state [hidden_size] as int16 Q6.10 (default: zeros)

        Returns:
            h_seq_q: Sequence of hidden states [seq_len, hidden_size] as int8 Q3.5
            c_seq_q: Sequence of cell states [seq_len, hidden_size] as int16 Q6.10
        """
        seq_len = x_seq_q.shape[0]

        # Initialize states
        if h_init_q is None:
            h_t_q = np.zeros(self.hidden_size, dtype=np.int8)
        else:
            h_t_q = h_init_q.copy()

        if c_init_q is None:
            c_t_q = np.zeros(self.hidden_size, dtype=np.int16)
        else:
            c_t_q = c_init_q.copy()

        # Allocate output arrays
        h_seq_q = np.zeros((seq_len, self.hidden_size), dtype=np.int8)
        c_seq_q = np.zeros((seq_len, self.hidden_size), dtype=np.int16)

        # Process sequence
        for t in range(seq_len):
            h_t_q, c_t_q = self.forward(x_seq_q[t], h_t_q, c_t_q)
            h_seq_q[t] = h_t_q
            c_seq_q[t] = c_t_q

        return h_seq_q, c_seq_q


# Alias for backward compatibility
LSTMCell = LSTMReference
