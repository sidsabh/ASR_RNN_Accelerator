import numpy as np
from .fixed_point import FixedPoint, fp_mul, fp_add, sigmoid_lut, tanh_lut

class LSTMCellRef:
    def __init__(self, input_size, hidden_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # Fixed-point configurations (based on paper)
        self.fp_weight = FixedPoint(width=6, frac_bits=4, signed=True) # Range [-2, 2) approx
        self.fp_signal = FixedPoint(width=8, frac_bits=5, signed=True) # Range [-4, 4) approx
        self.fp_cell = FixedPoint(width=16, frac_bits=10, signed=True) # Higher precision for cell state
        self.fp_gate = FixedPoint(width=8, frac_bits=7, signed=False) # Range [0, 1) for sigmoid
        self.fp_tanh = FixedPoint(width=8, frac_bits=6, signed=True)  # Range [-1, 1) approx for tanh

        # Weights (initialized to random for now, should be loaded)
        self.W_ih = np.random.randn(4 * hidden_size, input_size)
        self.W_hh = np.random.randn(4 * hidden_size, hidden_size)
        self.bias = np.zeros(4 * hidden_size)
        
        # Quantized weights
        self.q_W_ih = self.fp_weight.quantize(self.W_ih)
        self.q_W_hh = self.fp_weight.quantize(self.W_hh)
        self.q_bias = self.fp_cell.quantize(self.bias) # Bias usually has higher precision or matches accumulator

    def forward(self, x, h_prev, c_prev):
        """
        x: input vector (quantized)
        h_prev: previous hidden state (quantized)
        c_prev: previous cell state (quantized)
        """
        # Matrix multiplications
        # W_ih * x
        # Result of 6-bit * 8-bit -> 14-bit. Accumulator should be larger.
        # We assume the dot product returns a large integer, then we scale it.
        
        # In hardware:
        # 1. Dot product: sum(w * x) -> 32-bit accumulator
        # 2. Add bias -> 32-bit
        # 3. Scale/Shift to match activation function input range
        
        # Let's simulate the dot product
        gates_ih = np.dot(self.q_W_ih, x) # Integer matrix mul
        gates_hh = np.dot(self.q_W_hh, h_prev)
        
        gates = gates_ih + gates_hh + self.q_bias
        
        # Split gates
        chunk_size = self.hidden_size
        i_gate_pre = gates[0:chunk_size]
        f_gate_pre = gates[chunk_size:2*chunk_size]
        g_gate_pre = gates[2*chunk_size:3*chunk_size] # cell candidate
        o_gate_pre = gates[3*chunk_size:4*chunk_size]
        
        # Activation functions (LUT simulation)
        # We need to dequantize to float to use the LUT function (which simulates the LUT content)
        # then quantize back. In hardware, this is just an address lookup.
        
        # Input to LUT: The integer 'gates' represents a fixed-point number.
        # We need to know where the binary point is.
        # W (frac=4) * x (frac=5) -> frac=9
        # Bias (frac=10) -> mismatch? Usually bias matches accumulator or is shifted.
        # Let's assume accumulator has frac=9.
        
        # Sigmoid LUT
        i_gate = self.apply_sigmoid(i_gate_pre, 9)
        f_gate = self.apply_sigmoid(f_gate_pre, 9)
        o_gate = self.apply_sigmoid(o_gate_pre, 9)
        
        # Tanh LUT
        g_gate = self.apply_tanh(g_gate_pre, 9)
        
        # Cell update
        # c_t = f_t * c_{t-1} + i_t * g_t
        # f_t (frac=7), c_{t-1} (frac=10) -> prod (frac=17)
        # i_t (frac=7), g_t (frac=6) -> prod (frac=13)
        # We need to align these to c_t (frac=10)
        
        term1 = fp_mul(f_gate, c_prev, shift=7) # 17 - 7 = 10
        term2 = fp_mul(i_gate, g_gate, shift=3) # 13 - 3 = 10
        
        c_t = term1 + term2
        # Saturate c_t to 16-bit
        c_t = np.clip(c_t, self.fp_cell.min_val, self.fp_cell.max_val)
        
        # Hidden state
        # h_t = o_t * tanh(c_t)
        c_t_tanh = self.apply_tanh(c_t, 10) # c_t has frac=10
        
        # o_t (frac=7), c_t_tanh (frac=6) -> prod (frac=13)
        # h_t target (frac=5)
        h_t = fp_mul(o_gate, c_t_tanh, shift=8) # 13 - 8 = 5
        
        # Saturate h_t to 8-bit
        h_t = np.clip(h_t, self.fp_signal.min_val, self.fp_signal.max_val)
        
        return h_t, c_t

    def apply_sigmoid(self, x_int, current_frac):
        # Simulate LUT: convert int to float, apply func, convert back
        x_float = x_int / (2**current_frac)
        y_float = sigmoid_lut(x_float)
        return self.fp_gate.quantize(y_float)

    def apply_tanh(self, x_int, current_frac):
        x_float = x_int / (2**current_frac)
        y_float = tanh_lut(x_float)
        return self.fp_tanh.quantize(y_float)
