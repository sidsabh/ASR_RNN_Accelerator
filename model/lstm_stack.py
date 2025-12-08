import numpy as np
import os
from .lstm_reference import LSTMReference

class LSTMStack:
    def __init__(self, input_size, hidden_size, num_layers=3):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.layers = []
        
        # Create layers
        # Layer 0: input_size -> hidden_size
        # Layer 1..N: hidden_size -> hidden_size
        for i in range(num_layers):
            ins = input_size if i == 0 else hidden_size
            self.layers.append(LSTMReference(input_size=ins, hidden_size=hidden_size))

    def load_fp32_weights(self, weights_dir):
        """Load weights for all layers from directory."""
        for i in range(self.num_layers):
            print(f"Loading weights for layer {i}...")
            self.layers[i].load_fp32_weights(i, weights_dir)

    def forward(self, x_q, h_prev_q_list, c_prev_q_list):
        """
        Forward pass for the stack.
        
        Args:
            x_q: Input vector (Q3.5)
            h_prev_q_list: List of previous hidden states (Q3.5) for each layer
            c_prev_q_list: List of previous cell states (Q6.10) for each layer
            
        Returns:
            h_out_list: List of new hidden states
            c_out_list: List of new cell states
        """
        h_out_list = []
        c_out_list = []
        
        current_input = x_q
        
        for i in range(self.num_layers):
            h_prev = h_prev_q_list[i]
            c_prev = c_prev_q_list[i]
            
            # Run layer
            h_next, c_next = self.layers[i].forward(current_input, h_prev, c_prev)
            
            h_out_list.append(h_next)
            c_out_list.append(c_next)
            
            # Output of this layer is input to next
            current_input = h_next
            
        return h_out_list, c_out_list
