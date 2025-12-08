import numpy as np
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from model.lstm_reference import LSTMReference
from model.fixed_point import Q3_5, Q6_10, float_to_fixed, fixed_to_float

def compare_values():
    layer_idx = 0
    example_idx = 0
    weights_dir = 'data/am_fp32_weights'
    data_dir = 'data/lstm_input_output'
    
    print(f"Comparing Example {example_idx} for Layer {layer_idx}")
    
    # Load inputs
    x_fp32 = np.loadtxt(f'{data_dir}/{layer_idx}_x_in_{example_idx}.txt', dtype=np.float32)
    h_in_fp32 = np.loadtxt(f'{data_dir}/{layer_idx}_h_in_{example_idx}.txt', dtype=np.float32)
    c_in_fp32 = np.loadtxt(f'{data_dir}/{layer_idx}_c_in_{example_idx}.txt', dtype=np.float32)
    
    # Load expected outputs
    h_out_fp32 = np.loadtxt(f'{data_dir}/{layer_idx}_h_out_{example_idx}.txt', dtype=np.float32)
    c_out_fp32 = np.loadtxt(f'{data_dir}/{layer_idx}_c_out_{example_idx}.txt', dtype=np.float32)
    
    # Initialize model
    lstm = LSTMReference(input_size=123, hidden_size=256)
    lstm.load_fp32_weights(layer_idx, weights_dir)
    
    # Quantize inputs
    x_q = float_to_fixed(x_fp32, Q3_5, np.int8)
    h_in_q = float_to_fixed(h_in_fp32, Q3_5, np.int8)
    c_in_q = float_to_fixed(c_in_fp32, Q6_10, np.int16)
    
    # Run forward pass
    h_out_q, c_out_q = lstm.forward(x_q, h_in_q, c_in_q)
    
    # Dequantize outputs
    h_out_deq = fixed_to_float(h_out_q, Q3_5)
    c_out_deq = fixed_to_float(c_out_q, Q6_10)
    
    # Print comparison
    print("\nComparison of first 10 elements:")
    print(f"{'Index':<5} | {'h_FP32':<10} | {'h_Quant':<10} | {'h_Diff':<10} || {'c_FP32':<10} | {'c_Quant':<10} | {'c_Diff':<10}")
    print("-" * 85)
    
    for i in range(10):
        h_diff = h_out_fp32[i] - h_out_deq[i]
        c_diff = c_out_fp32[i] - c_out_deq[i]
        print(f"{i:<5} | {h_out_fp32[i]:<10.6f} | {h_out_deq[i]:<10.6f} | {h_diff:<10.6f} || {c_out_fp32[i]:<10.6f} | {c_out_deq[i]:<10.6f} | {c_diff:<10.6f}")

    print("\nStatistics:")
    print(f"h Max Diff: {np.max(np.abs(h_out_fp32 - h_out_deq)):.6f}")
    print(f"c Max Diff: {np.max(np.abs(c_out_fp32 - c_out_deq)):.6f}")

if __name__ == "__main__":
    compare_values()
