`ifndef TYPES_SVH
`define TYPES_SVH

//==============================================================================
// Fixed-Point Type Definitions for LSTM Accelerator
//==============================================================================
//
// Format notation: Q(int_bits).(frac_bits)
// - int_bits includes the sign bit
// - Total width = int_bits + frac_bits
//
// Example: Q3.5 = 3+5 = 8 bits total
//   - Range: [-4, 3.96875]
//   - Resolution: 1/32 = 0.03125
//
//==============================================================================

// Q3.5: 8-bit signed fixed-point
// Range: [-4, 3.96875]
// Used for: weights, activations (x, h)
typedef logic signed [7:0] q3_5_t;

localparam int Q3_5_FRAC_BITS = 5;
localparam int Q3_5_INT_BITS = 3;
localparam int Q3_5_TOTAL_BITS = 8;

// Q6.10: 16-bit signed fixed-point
// Range: [-32, 31.999]
// Used for: cell state (c), products
typedef logic signed [15:0] q6_10_t;

localparam int Q6_10_FRAC_BITS = 10;
localparam int Q6_10_INT_BITS = 6;
localparam int Q6_10_TOTAL_BITS = 16;

// Q22.10: 32-bit signed fixed-point
// Range: [-2M, 2M)
// Used for: accumulator during matrix-vector multiply
typedef logic signed [31:0] q22_10_t;

localparam int Q22_10_FRAC_BITS = 10;
localparam int Q22_10_INT_BITS = 22;
localparam int Q22_10_TOTAL_BITS = 32;

// Q0.8: 8-bit unsigned fixed-point
// Range: [0, 0.996]
// Used for: sigmoid output (always positive)
typedef logic [7:0] q0_8_t;

localparam int Q0_8_FRAC_BITS = 8;
localparam int Q0_8_INT_BITS = 0;
localparam int Q0_8_TOTAL_BITS = 8;

// Q1.7: 8-bit signed fixed-point
// Range: [-1, 0.992]
// Used for: tanh output
typedef logic signed [7:0] q1_7_t;

localparam int Q1_7_FRAC_BITS = 7;
localparam int Q1_7_INT_BITS = 1;
localparam int Q1_7_TOTAL_BITS = 8;

//==============================================================================
// Convenient Aliases
//==============================================================================

typedef q3_5_t weight_t;     // Weight matrix elements
typedef q3_5_t act_t;         // Activation values (input, hidden state)
typedef q6_10_t cell_t;       // Cell state
typedef q22_10_t acc_t;       // Accumulator
typedef q0_8_t sigmoid_t;     // Sigmoid LUT output
typedef q1_7_t tanh_t;        // Tanh LUT output

//==============================================================================
// LSTM Dimensions
//==============================================================================

// Default dimensions (can be overridden via parameters)
localparam int DEFAULT_INPUT_SIZE = 123;
localparam int DEFAULT_HIDDEN_SIZE = 256;
localparam int DEFAULT_N_PE = 32;  // Number of parallel PEs

//==============================================================================
// Conversion Macros (for testbench/debugging)
//==============================================================================

// Convert fixed-point to real (for display/debug only)
`define Q3_5_TO_REAL(x)   ($itor($signed(x)) / 32.0)
`define Q6_10_TO_REAL(x)  ($itor($signed(x)) / 1024.0)
`define Q22_10_TO_REAL(x) ($itor($signed(x)) / 1024.0)
`define Q0_8_TO_REAL(x)   ($itor(x) / 256.0)
`define Q1_7_TO_REAL(x)   ($itor($signed(x)) / 128.0)

// Convert real to fixed-point (for testbench initialization)
`define REAL_TO_Q3_5(r)   (q3_5_t'($rtoi((r) * 32.0)))
`define REAL_TO_Q6_10(r)  (q6_10_t'($rtoi((r) * 1024.0)))
`define REAL_TO_Q0_8(r)   (q0_8_t'($rtoi((r) * 256.0)))
`define REAL_TO_Q1_7(r)   (q1_7_t'($rtoi((r) * 128.0)))

`endif // TYPES_SVH
