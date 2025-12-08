import numpy as np
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from model.lstm_stack import LSTMStack
from model.fixed_point import Q3_5, Q6_10, float_to_fixed, fixed_to_float

def test_three_layer_stack():
    print("Three Layer LSTM Stack Test")
    
    weights_dir = os.path.join(os.path.dirname(__file__), '../data/am_fp32_weights')
    data_dir = os.path.join(os.path.dirname(__file__), '../data/lstm_input_output')
    
    input_size = 123
    hidden_size = 256
    num_layers = 3
    
    # Initialize stack
    print(f"Creating LSTM Stack: {num_layers} layers")
    lstm_stack = LSTMStack(input_size, hidden_size, num_layers)
    
    # Load weights
    if os.path.exists(weights_dir):
        lstm_stack.load_fp32_weights(weights_dir)
    else:
        print(f"Error: Weights directory {weights_dir} not found")
        return

    # Test with Example 0
    example_idx = 0
    print(f"\nRunning Example {example_idx}...")
    
    # Load inputs for Layer 0
    x_fp32 = np.loadtxt(f'{data_dir}/0_x_in_{example_idx}.txt', dtype=np.float32)
    
    # Load initial states for all layers
    h_in_list = []
    c_in_list = []
    h_out_exp_list = []
    c_out_exp_list = []
    
    for i in range(num_layers):
        h_in = np.loadtxt(f'{data_dir}/{i}_h_in_{example_idx}.txt', dtype=np.float32)
        c_in = np.loadtxt(f'{data_dir}/{i}_c_in_{example_idx}.txt', dtype=np.float32)
        h_out = np.loadtxt(f'{data_dir}/{i}_h_out_{example_idx}.txt', dtype=np.float32)
        c_out = np.loadtxt(f'{data_dir}/{i}_c_out_{example_idx}.txt', dtype=np.float32)
        
        h_in_list.append(h_in)
        c_in_list.append(c_in)
        h_out_exp_list.append(h_out)
        c_out_exp_list.append(c_out)

    # Quantize inputs
    x_q = float_to_fixed(x_fp32, Q3_5, np.int8)
    h_in_q_list = [float_to_fixed(h, Q3_5, np.int8) for h in h_in_list]
    c_in_q_list = [float_to_fixed(c, Q6_10, np.int16) for c in c_in_list]
    
    # Run forward pass
    h_out_q_list, c_out_q_list = lstm_stack.forward(x_q, h_in_q_list, c_in_q_list)
    
    # Verify each layer
    all_passed = True
    for i in range(num_layers):
        h_out_deq = fixed_to_float(h_out_q_list[i], Q3_5)
        c_out_deq = fixed_to_float(c_out_q_list[i], Q6_10)
        
        h_err = np.abs(h_out_deq - h_out_exp_list[i])
        c_err = np.abs(c_out_deq - c_out_exp_list[i])
        
        h_mae = np.mean(h_err)
        c_mae = np.mean(c_err)
        
        print(f"Layer {i}:")
        print(f"  h_out: MAE={h_mae:.6f}, Max={np.max(h_err):.6f}")
        print(f"  c_out: MAE={c_mae:.6f}, Max={np.max(c_err):.6f}")
        
        if h_mae > 0.02 or c_mae > 0.03:
            print("High error detected!")
            all_passed = False
        else:
            print("Passed")
            
    if all_passed:
        print("\ All layers passed verification!")
    else:
        print("\ Verification failed")

if __name__ == "__main__":
    test_three_layer_stack()
