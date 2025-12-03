import numpy as np
from .fixed_point import FixedPoint, fp_mul, fp_add, sigmoid_lut, tanh_lut

class LSTMCellRef:
    def __init__(self, input_size, hidden_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # Fixed-point configurations (based on paper)
        self.fp_weight = FixedPoint(width=6, frac_bits=4, signed=True) # Range [-2, 2) approx, Q2.4
        self.fp_signal = FixedPoint(width=8, frac_bits=5, signed=True) # Range [-4, 4) approx, Q3.5
        self.fp_cell = FixedPoint(width=16, frac_bits=10, signed=True) # Higher precision for cell state, Q6.10
        self.fp_gate = FixedPoint(width=8, frac_bits=7, signed=False) # Range [0, 1) for sigmoid, Q0.7
        self.fp_tanh = FixedPoint(width=8, frac_bits=6, signed=True)  # Range [-1, 1) for tanh, Q1.6
        self.fp_acc = FixedPoint(width=16, frac_bits=9, signed=True) # Accumulator format, Q7.9

        # Weights (initialized to random for now, should be loaded)
        self.W_ih = np.random.randn(4 * hidden_size, input_size)
        self.W_hh = np.random.randn(4 * hidden_size, hidden_size)
        self.bias = np.zeros(4 * hidden_size)
        
        # Quantized weights
        self.q_W_ih = self.fp_weight.quantize(self.W_ih)
        self.q_W_hh = self.fp_weight.quantize(self.W_hh)
        self.q_bias = self.fp_acc.quantize(self.bias) # Bias must match accumulator format (Q7.9)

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
        
        # Split gates - NOTE: lstm_ref uses canonical i,f,g,o order internally
        # But when we slice q_W_ih/q_W_hh in the test, we must use RTL order: i,f,o,g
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
        # f_t (Q0.7) * c_{t-1} (Q5.10) -> prod has 7+10=17 frac bits
        # i_t (Q0.7) * g_t (Q1.6) -> prod has 7+6=13 frac bits
        # We need to align both to c_t (Q5.10, 10 frac bits)

        term1 = fp_mul(f_gate, c_prev, shift=7) # CORRECTED: 17 - 10 = 7
        term2 = fp_mul(i_gate, g_gate, shift=3) # CORRECTED: 13 - 10 = 3
        
        c_t = term1 + term2
        # Saturate c_t to 16-bit
        c_t = np.clip(c_t, self.fp_cell.min_val, self.fp_cell.max_val)
        
        # Hidden state
        # h_t = o_t * tanh(c_t)
        c_t_tanh = self.apply_tanh(c_t, 10, is_cell=True) # c_t has frac=10

        # o_t (Q0.7) * c_t_tanh (Q1.6) -> prod has 7+6=13 frac bits
        # h_t target (Q3.5, 5 frac bits)
        h_t = fp_mul(o_gate, c_t_tanh, shift=8) # CORRECTED: 13 - 8 = 5
        
        # Saturate h_t to 8-bit
        h_t = np.clip(h_t, self.fp_signal.min_val, self.fp_signal.max_val)
        
        return h_t, c_t

    def saturate_acc(self, val):
        # Vectorized version
        return np.vectorize(self._saturate_acc_scalar)(val)

    def _saturate_acc_scalar(self, val):
        # Hardware logic:
        # Input: 16-bit signed (Q7.9)
        # Output: 8-bit signed (Q3.5)
        
        val = int(val)
        if val >= 32768: val -= 65536
        
        val_16 = val & 0xFFFF
        sign = (val_16 >> 15) & 1
        bits_14_11 = (val_16 >> 11) & 0xF
        
        if sign == 0:
            if bits_14_11 != 0:
                return 127
            else:
                return (val_16 >> 4) & 0xFF
        else:
            if bits_14_11 != 0xF:
                return -128 # 0x80
            else:
                return (val_16 >> 4) & 0xFF

    def saturate_cell(self, val):
        return np.vectorize(self._saturate_cell_scalar)(val)

    def _saturate_cell_scalar(self, val):
        # Hardware logic:
        # Input: 16-bit signed (Q5.10)
        # Output: 8-bit signed (Q3.5)
        
        val = int(val)
        if val >= 32768: val -= 65536
        
        val_16 = val & 0xFFFF
        sign = (val_16 >> 15) & 1
        bits_14_12 = (val_16 >> 12) & 0x7
        
        if sign == 0:
            if bits_14_12 != 0:
                return 127
            else:
                return (val_16 >> 5) & 0xFF
        else:
            if bits_14_12 != 0x7:
                return -128
            else:
                return (val_16 >> 5) & 0xFF

    def apply_sigmoid(self, x_int, current_frac):
        # Hardware: saturate_acc(x_int) -> 8-bit addr -> LUT
        # x_int is the raw accumulator value
        
        
        addr = self.saturate_acc(x_int)
        
        # Convert 8-bit signed address to float for LUT simulation
        # Address is Q3.5
        # Handle array input
        addr = np.array(addr) # Ensure it's an array
        addr = np.where(addr >= 128, addr - 256, addr)
        
        x_float = addr / (2**5) 
        
        y_float = sigmoid_lut(x_float)
        return self.fp_gate.quantize(y_float)

    def apply_tanh(self, x_int, current_frac, is_cell=False):
        # Hardware: saturate(x_int) -> 8-bit addr -> LUT
        
        if is_cell:
            addr = self.saturate_cell(x_int)
        else:
            addr = self.saturate_acc(x_int)
            
        addr = np.array(addr)
        addr = np.where(addr >= 128, addr - 256, addr)
        
        x_float = addr / (2**5)
        
        y_float = tanh_lut(x_float)
        return self.fp_tanh.quantize(y_float)
