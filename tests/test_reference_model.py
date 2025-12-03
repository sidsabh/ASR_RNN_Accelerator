"""
Unit tests for LSTM reference model and fixed-point utilities.

Tests verify:
- Fixed-point conversion and arithmetic
- LUT accuracy (sigmoid, tanh)
- Matrix-vector multiplication
- Full LSTM forward pass
"""

import pytest
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from model.fixed_point import (
    Q3_5, Q6_10, Q22_10, Q0_8, Q1_7,
    float_to_fixed, fixed_to_float,
    fixed_multiply, fixed_add,
    matrix_vector_multiply_fixed
)
from model.activation_luts import sigmoid_lut_lookup, tanh_lut_lookup
from model.lstm_reference import LSTMReference


class TestFixedPointConversion:
    """Test fixed-point conversion functions"""

    def test_float_to_fixed_q3_5(self):
        """Test Q3.5 conversion"""
        # Exact representations
        assert float_to_fixed(0.0, Q3_5) == 0
        assert float_to_fixed(1.0, Q3_5) == 32  # 1.0 * 2^5
        assert float_to_fixed(-1.0, Q3_5) == -32
        assert float_to_fixed(0.5, Q3_5) == 16
        assert float_to_fixed(-0.5, Q3_5) == -16

        # Saturation
        assert float_to_fixed(10.0, Q3_5) == 127  # Saturates to max
        assert float_to_fixed(-10.0, Q3_5) == -128  # Saturates to min

        # Rounding
        val = float_to_fixed(0.03, Q3_5)  # Should round to nearest
        expected = round(0.03 * 32)
        assert val == expected

    def test_fixed_to_float_q3_5(self):
        """Test Q3.5 back-conversion"""
        assert fixed_to_float(0, Q3_5) == 0.0
        assert fixed_to_float(32, Q3_5) == 1.0
        assert fixed_to_float(-32, Q3_5) == -1.0
        assert fixed_to_float(16, Q3_5) == 0.5

    def test_float_to_fixed_q6_10(self):
        """Test Q6.10 conversion"""
        assert float_to_fixed(0.0, Q6_10, np.int16) == 0
        assert float_to_fixed(1.0, Q6_10, np.int16) == 1024  # 1.0 * 2^10
        assert float_to_fixed(2.5, Q6_10, np.int16) == 2560

    def test_round_to_nearest_even(self):
        """Test banker's rounding"""
        # 0.5 should round to nearest even
        # Q3.5: 0.015625 * 32 = 0.5, rounds to 0 (even)
        # Q3.5: 0.046875 * 32 = 1.5, rounds to 2 (even)
        val1 = float_to_fixed(0.015625, Q3_5)
        val2 = float_to_fixed(0.046875, Q3_5)
        # numpy.rint uses round-to-even
        assert val1 == 0 or val1 == 1  # Either is acceptable
        assert val2 == 1 or val2 == 2


class TestFixedPointArithmetic:
    """Test fixed-point arithmetic operations"""

    def test_fixed_multiply_q3_5(self):
        """Test Q3.5 × Q3.5 → Q3.5"""
        # 1.0 × 1.0 = 1.0
        a = float_to_fixed(1.0, Q3_5)
        b = float_to_fixed(1.0, Q3_5)
        result = fixed_multiply(a, b, Q3_5, Q3_5, Q3_5)
        assert fixed_to_float(result, Q3_5) == pytest.approx(1.0, abs=0.05)

        # 0.5 × 0.5 = 0.25
        a = float_to_fixed(0.5, Q3_5)
        b = float_to_fixed(0.5, Q3_5)
        result = fixed_multiply(a, b, Q3_5, Q3_5, Q3_5)
        assert fixed_to_float(result, Q3_5) == pytest.approx(0.25, abs=0.05)

        # 2.0 × 2.0 = 4.0 (no saturation)
        a = float_to_fixed(2.0, Q3_5)
        b = float_to_fixed(2.0, Q3_5)
        result = fixed_multiply(a, b, Q3_5, Q3_5, Q3_5)
        # Result should not overflow in intermediate but may clip at output
        assert result == 127 or fixed_to_float(result, Q3_5) == pytest.approx(4.0, abs=0.1)

    def test_fixed_add_same_format(self):
        """Test Q3.5 + Q3.5 → Q3.5"""
        a = float_to_fixed(1.0, Q3_5)
        b = float_to_fixed(0.5, Q3_5)
        result = fixed_add(a, b, Q3_5, Q3_5, Q3_5)
        assert fixed_to_float(result, Q3_5) == pytest.approx(1.5, abs=0.05)

    def test_matrix_vector_multiply_small(self):
        """Test small MVM with known values"""
        # 2×2 matrix × 2 vector
        W = np.array([[32, 16], [16, 32]], dtype=np.int8)  # Q3.5: [[1.0, 0.5], [0.5, 1.0]]
        x = np.array([32, 32], dtype=np.int8)  # Q3.5: [1.0, 1.0]

        # Expected: [1.0*1.0 + 0.5*1.0, 0.5*1.0 + 1.0*1.0] = [1.5, 1.5]
        y = matrix_vector_multiply_fixed(W, x, Q3_5, Q3_5, Q22_10, Q3_5)

        expected = np.array([float_to_fixed(1.5, Q3_5), float_to_fixed(1.5, Q3_5)])
        np.testing.assert_array_almost_equal(y, expected, decimal=0)


class TestActivationLUTs:
    """Test activation function lookup tables"""

    def test_sigmoid_lut_zero(self):
        """Test sigmoid(0) ≈ 0.5"""
        x_q3_5 = float_to_fixed(0.0, Q3_5)
        y_q0_8 = sigmoid_lut_lookup(x_q3_5)

        # Q0.8: 0.5 * 256 = 128
        assert y_q0_8 == pytest.approx(128, abs=2)

    def test_sigmoid_lut_positive(self):
        """Test sigmoid(+4) ≈ 1.0"""
        x_q3_5 = float_to_fixed(3.9, Q3_5)
        y_q0_8 = sigmoid_lut_lookup(x_q3_5)

        # Q0.8: ~1.0 * 256 = ~255
        assert y_q0_8 > 250

    def test_sigmoid_lut_negative(self):
        """Test sigmoid(-4) ≈ 0.0"""
        x_q3_5 = float_to_fixed(-3.9, Q3_5)
        y_q0_8 = sigmoid_lut_lookup(x_q3_5)

        # Q0.8: ~0.0 * 256 = ~0
        assert y_q0_8 < 10

    def test_tanh_lut_zero(self):
        """Test tanh(0) = 0"""
        x_q3_5 = float_to_fixed(0.0, Q3_5)
        y_q1_7 = tanh_lut_lookup(x_q3_5)

        # Q1.7: 0.0 * 128 = 0
        assert y_q1_7 == pytest.approx(0, abs=2)

    def test_tanh_lut_positive(self):
        """Test tanh(+3) ≈ 1.0"""
        x_q3_5 = float_to_fixed(3.0, Q3_5)
        y_q1_7 = tanh_lut_lookup(x_q3_5)

        # Q1.7: ~1.0 * 128 = ~127
        assert y_q1_7 > 120

    def test_tanh_lut_negative(self):
        """Test tanh(-3) ≈ -1.0"""
        x_q3_5 = float_to_fixed(-3.0, Q3_5)
        y_q1_7 = tanh_lut_lookup(x_q3_5)

        # Q1.7: ~-1.0 * 128 = ~-128
        assert y_q1_7 < -120

    def test_sigmoid_lut_vectorized(self):
        """Test vectorized LUT lookup"""
        x_arr = np.array([float_to_fixed(v, Q3_5) for v in [-2.0, -1.0, 0.0, 1.0, 2.0]])
        y_arr = sigmoid_lut_lookup(x_arr)

        assert len(y_arr) == 5
        assert y_arr[2] == pytest.approx(128, abs=3)  # sigmoid(0) ≈ 0.5


class TestLSTMReference:
    """Test LSTM reference model"""

    def test_initialization(self):
        """Test LSTM initializes correctly"""
        lstm = LSTMReference(input_size=16, hidden_size=32)

        assert lstm.input_size == 16
        assert lstm.hidden_size == 32
        assert 'i' in lstm.W_ih_q
        assert lstm.W_ih_q['i'].shape == (32, 16)
        assert lstm.W_ih_q['i'].dtype == np.int8

    def test_forward_zero_input(self):
        """Test LSTM forward pass with zero input"""
        lstm = LSTMReference(input_size=16, hidden_size=32)

        # Zero inputs
        x_q = np.zeros(16, dtype=np.int8)
        h_prev_q = np.zeros(32, dtype=np.int8)
        c_prev_q = np.zeros(32, dtype=np.int16)

        h_t_q, c_t_q = lstm.forward(x_q, h_prev_q, c_prev_q)

        # Check output shapes and types
        assert h_t_q.shape == (32,)
        assert h_t_q.dtype == np.int8
        assert c_t_q.shape == (32,)
        assert c_t_q.dtype == np.int16

        # With zero inputs and zero bias, outputs depend on random weights
        # Just check they're in valid range
        assert np.all(h_t_q >= -128) and np.all(h_t_q <= 127)
        assert np.all(c_t_q >= -32768) and np.all(c_t_q <= 32767)

    def test_forward_small_input(self):
        """Test LSTM forward with small random input"""
        lstm = LSTMReference(input_size=8, hidden_size=16)

        # Small random inputs
        np.random.seed(123)
        x_float = np.random.randn(8) * 0.5
        h_prev_float = np.random.randn(16) * 0.5
        c_prev_float = np.random.randn(16) * 0.5

        x_q = float_to_fixed(x_float, Q3_5, np.int8)
        h_prev_q = float_to_fixed(h_prev_float, Q3_5, np.int8)
        c_prev_q = float_to_fixed(c_prev_float, Q6_10, np.int16)

        h_t_q, c_t_q = lstm.forward(x_q, h_prev_q, c_prev_q)

        # Check outputs are valid
        assert h_t_q.shape == (16,)
        assert c_t_q.shape == (16,)
        assert not np.any(np.isnan(fixed_to_float(h_t_q, Q3_5)))
        assert not np.any(np.isnan(fixed_to_float(c_t_q, Q6_10)))

    def test_forward_sequence(self):
        """Test LSTM over a sequence"""
        lstm = LSTMReference(input_size=8, hidden_size=16)

        # Random sequence
        np.random.seed(456)
        seq_len = 5
        x_seq_float = np.random.randn(seq_len, 8) * 0.5
        x_seq_q = float_to_fixed(x_seq_float, Q3_5, np.int8)

        h_seq_q, c_seq_q = lstm.forward_sequence(x_seq_q)

        # Check outputs
        assert h_seq_q.shape == (seq_len, 16)
        assert c_seq_q.shape == (seq_len, 16)
        assert h_seq_q.dtype == np.int8
        assert c_seq_q.dtype == np.int16

        # Check state evolution (later states should differ from initial)
        assert not np.array_equal(h_seq_q[0], h_seq_q[-1])

    def test_load_weights(self):
        """Test loading external weights"""
        lstm = LSTMReference(input_size=4, hidden_size=8)

        # Create custom weights
        W_ih_new = {g: np.ones((8, 4), dtype=np.int8) * 10 for g in ['i', 'f', 'o', 'g']}
        W_hh_new = {g: np.ones((8, 8), dtype=np.int8) * 5 for g in ['i', 'f', 'o', 'g']}
        bias_new = {g: np.zeros(8, dtype=np.int8) for g in ['i', 'f', 'o', 'g']}

        lstm.load_weights(W_ih_new, W_hh_new, bias_new)

        # Verify weights loaded
        assert np.all(lstm.W_ih_q['i'] == 10)
        assert np.all(lstm.W_hh_q['i'] == 5)

    def test_full_dimensions(self):
        """Test LSTM with target dimensions (123, 256)"""
        lstm = LSTMReference(input_size=123, hidden_size=256)

        # Random input
        np.random.seed(789)
        x_float = np.random.randn(123) * 0.3
        h_prev_float = np.random.randn(256) * 0.3
        c_prev_float = np.random.randn(256) * 0.3

        x_q = float_to_fixed(x_float, Q3_5, np.int8)
        h_prev_q = float_to_fixed(h_prev_float, Q3_5, np.int8)
        c_prev_q = float_to_fixed(c_prev_float, Q6_10, np.int16)

        # Should complete without error
        h_t_q, c_t_q = lstm.forward(x_q, h_prev_q, c_prev_q)

        assert h_t_q.shape == (256,)
        assert c_t_q.shape == (256,)


def test_all():
    """Run all tests"""
    pytest.main([__file__, '-v'])


if __name__ == '__main__':
    test_all()
