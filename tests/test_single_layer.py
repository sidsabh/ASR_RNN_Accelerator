#!/usr/bin/env python3
"""
Test single-layer LSTM with real FP32 weights from am_fp32_weights.

This test:
1. Loads layer 0 weights and quantizes to Q3.5
2. Loads test examples from lstm_input_output
3. Runs reference model forward pass
4. Compares outputs with expected values
5. Generates golden reference for RTL verification
"""

import sys
import os
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from model.lstm_reference import LSTMReference
from model.fixed_point import Q3_5, Q6_10, float_to_fixed, fixed_to_float


def load_test_data(data_dir, layer_idx, example_idx):
    """
    Load test input/output data for a specific layer and example.
    
    Args:
        data_dir: Path to lstm_input_output directory
        layer_idx: Layer index (0, 1, or 2)
        example_idx: Example index (0-9)
        
    Returns:
        x_fp32, h_in_fp32, c_in_fp32, h_out_fp32, c_out_fp32
    """
    # Input x (layer 0: actual input, layers 1-2: previous layer's h output)
    x_file = os.path.join(data_dir, f"{layer_idx}_x_in_{example_idx}.txt")
    x_fp32 = np.loadtxt(x_file, dtype=np.float32)
    
    # Hidden state input
    h_in_file = os.path.join(data_dir, f"{layer_idx}_h_in_{example_idx}.txt")
    h_in_fp32 = np.loadtxt(h_in_file, dtype=np.float32)
    
    # Cell state input
    c_in_file = os.path.join(data_dir, f"{layer_idx}_c_in_{example_idx}.txt")
    c_in_fp32 = np.loadtxt(c_in_file, dtype=np.float32)
    
    # Expected outputs
    h_out_file = os.path.join(data_dir, f"{layer_idx}_h_out_{example_idx}.txt")
    h_out_fp32 = np.loadtxt(h_out_file, dtype=np.float32)
    
    c_out_file = os.path.join(data_dir, f"{layer_idx}_c_out_{example_idx}.txt")
    c_out_fp32 = np.loadtxt(c_out_file, dtype=np.float32)
    
    return x_fp32, h_in_fp32, c_in_fp32, h_out_fp32, c_out_fp32


def test_single_layer_real_weights():
    """Test layer 0 with real weights."""
    
    print("="*80)
    print("Single Layer LSTM Test - Layer 0 with Real Weights")
    print("="*80)
    
    # Paths
    weights_dir = os.path.join(os.path.dirname(__file__), '../data/am_fp32_weights')
    data_dir = os.path.join(os.path.dirname(__file__), '../data/lstm_input_output')
    
    # Create LSTM model
    layer_idx = 0
    input_size = 123
    hidden_size = 256
    
    print(f"\nCreating LSTM: input_size={input_size}, hidden_size={hidden_size}")
    lstm = LSTMReference(input_size=input_size, hidden_size=hidden_size)
    
    # Load weights
    print(f"\nLoading layer {layer_idx} weights...")
    lstm.load_fp32_weights(layer_idx, weights_dir)
    
    # Test parameters
    num_examples = 10
    results = []
    
    print(f"\n{'='*80}")
    print(f"Running {num_examples} test examples")
    print(f"{'='*80}\n")
    
    for example_idx in range(num_examples):
        print(f"Example {example_idx}:")
        
        # Load test data
        x_fp32, h_in_fp32, c_in_fp32, h_out_fp32_expected, c_out_fp32_expected = \
            load_test_data(data_dir, layer_idx, example_idx)
        
        print(f"  Loaded inputs: x={x_fp32.shape}, h={h_in_fp32.shape}, c={c_in_fp32.shape}")
        
        # Quantize inputs
        x_q = float_to_fixed(x_fp32, Q3_5, np.int8)
        h_in_q = float_to_fixed(h_in_fp32, Q3_5, np.int8)
        c_in_q = float_to_fixed(c_in_fp32, Q6_10, np.int16)
        
        # Run forward pass
        h_out_q, c_out_q = lstm.forward(x_q, h_in_q, c_in_q)
        
        # Dequantize outputs for comparison
        h_out_fp32 = fixed_to_float(h_out_q, Q3_5)
        c_out_fp32 = fixed_to_float(c_out_q, Q6_10)
        
        # Compute errors
        h_mae = np.mean(np.abs(h_out_fp32 - h_out_fp32_expected))
        h_max_err = np.max(np.abs(h_out_fp32 - h_out_fp32_expected))
        c_mae = np.mean(np.abs(c_out_fp32 - c_out_fp32_expected))
        c_max_err = np.max(np.abs(c_out_fp32 - c_out_fp32_expected))
        
        # Compute relative errors (avoid div by zero)
        h_mean_mag = np.mean(np.abs(h_out_fp32_expected)) + 1e-8
        c_mean_mag = np.mean(np.abs(c_out_fp32_expected)) + 1e-8
        h_rel_err = h_mae / h_mean_mag * 100
        c_rel_err = c_mae / c_mean_mag * 100
        
        print(f"  h_out: MAE={h_mae:.6f}, Max={h_max_err:.6f}, Rel={h_rel_err:.2f}%")
        print(f"  c_out: MAE={c_mae:.6f}, Max={c_max_err:.6f}, Rel={c_rel_err:.2f}%")
        
        # Save results
        results.append({
            'example': example_idx,
            'h_mae': h_mae,
            'h_max_err': h_max_err,
            'h_rel_err': h_rel_err,
            'c_mae': c_mae,
            'c_max_err': c_max_err,
            'c_rel_err': c_rel_err,
            'h_out_q': h_out_q,
            'c_out_q': c_out_q
        })
    
    # Summary statistics
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    
    h_maes = [r['h_mae'] for r in results]
    h_max_errs = [r['h_max_err'] for r in results]
    c_maes = [r['c_mae'] for r in results]
    c_max_errs = [r['c_max_err'] for r in results]
    
    print(f"\nHidden State (h) Errors:")
    print(f"  Mean MAE: {np.mean(h_maes):.6f}")
    print(f"  Max MAE: {np.max(h_maes):.6f}")
    print(f"  Mean Max Error: {np.mean(h_max_errs):.6f}")
    print(f"  Worst Max Error: {np.max(h_max_errs):.6f}")
    
    print(f"\nCell State (c) Errors:")
    print(f"  Mean MAE: {np.mean(c_maes):.6f}")
    print(f"  Max MAE: {np.max(c_maes):.6f}")
    print(f"  Mean Max Error: {np.mean(c_max_errs):.6f}")
    print(f"  Worst Max Error: {np.max(c_max_errs):.6f}")
    
    # Check if errors are acceptable
    # Tolerance: 5% relative error or 0.1 absolute error
    TOLERANCE_REL = 5.0  # 5%
    TOLERANCE_ABS = 0.1
    
    all_passed = True
    for r in results:
        if r['h_rel_err'] > TOLERANCE_REL and r['h_mae'] > TOLERANCE_ABS:
            print(f"\n Example {r['example']}: h error too high!")
            all_passed = False
        if r['c_rel_err'] > TOLERANCE_REL and r['c_mae'] > TOLERANCE_ABS:
            print(f"\n Example {r['example']}: c error too high!")
            all_passed = False
    
    if all_passed:
        print(f"\n{'='*80}")
        print("ALL TESTS PASSED - Quantization errors within tolerance")
        print(f"{'='*80}")
        return True
    else:
        print(f"\n{'='*80}")
        print("SOME TESTS FAILED - Review errors above")
        print(f"{'='*80}")
        return False


if __name__ == '__main__':
    success = test_single_layer_real_weights()
    sys.exit(0 if success else 1)
