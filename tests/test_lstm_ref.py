import torch
import torch.nn as nn
import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model.lstm_ref import LSTMCellRef

def test_lstm_match():
    input_size = 16
    hidden_size = 16
    
    # PyTorch LSTM
    pt_lstm = nn.LSTMCell(input_size, hidden_size)
    
    # Reference LSTM
    ref_lstm = LSTMCellRef(input_size, hidden_size)
    
    # Copy weights
    # PyTorch weights are (4*hidden, input)
    # Order: W_ii, W_if, W_ig, W_io (Input, Forget, Cell, Output)
    # My ref implementation assumes the same order for now in 'gates' calculation
    # But wait, PyTorch order is: Input, Forget, Cell, Output.
    # My ref code: i, f, g, o. Matches.
    
    with torch.no_grad():
        ref_lstm.W_ih = pt_lstm.weight_ih.numpy()
        ref_lstm.W_hh = pt_lstm.weight_hh.numpy()
        ref_lstm.bias = (pt_lstm.bias_ih + pt_lstm.bias_hh).numpy()
        
        # Re-quantize weights in ref model
        ref_lstm.q_W_ih = ref_lstm.fp_weight.quantize(ref_lstm.W_ih)
        ref_lstm.q_W_hh = ref_lstm.fp_weight.quantize(ref_lstm.W_hh)
        ref_lstm.q_bias = ref_lstm.fp_cell.quantize(ref_lstm.bias)

    # Input
    x_numpy = np.random.randn(input_size).astype(np.float32)
    x_torch = torch.from_numpy(x_numpy).unsqueeze(0) # Batch size 1
    
    # Quantize input for ref model
    x_int = ref_lstm.fp_signal.quantize(x_numpy)
    
    # Initial state
    h_prev_numpy = np.zeros(hidden_size, dtype=np.float32)
    c_prev_numpy = np.zeros(hidden_size, dtype=np.float32)
    
    h_prev_torch = torch.from_numpy(h_prev_numpy).unsqueeze(0)
    c_prev_torch = torch.from_numpy(c_prev_numpy).unsqueeze(0)
    
    h_prev_int = ref_lstm.fp_signal.quantize(h_prev_numpy)
    c_prev_int = ref_lstm.fp_cell.quantize(c_prev_numpy)
    
    # Forward
    # PyTorch
    h_pt, c_pt = pt_lstm(x_torch, (h_prev_torch, c_prev_torch))
    
    # Ref
    h_ref_int, c_ref_int = ref_lstm.forward(x_int, h_prev_int, c_prev_int)
    
    # Dequantize ref output
    h_ref = ref_lstm.fp_signal.dequantize(h_ref_int)
    c_ref = ref_lstm.fp_cell.dequantize(c_ref_int)
    
    # Compare
    h_pt_np = h_pt.detach().numpy().flatten()
    c_pt_np = c_pt.detach().numpy().flatten()
    
    print("Hidden State Comparison:")
    print("PyTorch:", h_pt_np[:5])
    print("Ref    :", h_ref[:5])
    
    print("\nCell State Comparison:")
    print("PyTorch:", c_pt_np[:5])
    print("Ref    :", c_ref[:5])
    
    h_err = np.abs(h_pt_np - h_ref).mean()
    c_err = np.abs(c_pt_np - c_ref).mean()
    
    print(f"\nMean Absolute Error - H: {h_err:.6f}, C: {c_err:.6f}")
    
    # Threshold is tricky because of 6-bit weights.
    # If error is massive (> 0.5), something is wrong.
    # If error is small (< 0.1), it's likely just quantization noise.
    if h_err < 0.2 and c_err < 0.2:
        print("PASS: Error within acceptable range.")
    else:
        print("FAIL: Error too high.")

if __name__ == "__main__":
    test_lstm_match()
