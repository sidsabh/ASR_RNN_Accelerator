`include "types.svh"

//==============================================================================
// LSTM Element-wise Processing Unit (EPU)
//==============================================================================

module lstm_epu (
    input  logic     clk,
    input  logic     rst_n,
    input  logic     enable,      // Enable computation

    // Pre-activation inputs from PE array (Q22.10)
    input  acc_t     pe_i,        // Input gate pre-activation
    input  acc_t     pe_f,        // Forget gate pre-activation
    input  acc_t     pe_o,        // Output gate pre-activation
    input  acc_t     pe_g,        // Cell gate pre-activation

    // Previous cell state (Q6.10)
    input  cell_t    c_prev,

    // Outputs
    output cell_t    c_next,      // New cell state (Q6.10)
    output act_t     h_next       // New hidden state (Q3.5)
);

    //==========================================================================
    // Internal Signals
    //==========================================================================

    // Converted inputs for LUTs (Q3.5)
    act_t pe_i_q3_5, pe_f_q3_5, pe_o_q3_5, pe_g_q3_5;

    // Gate activations
    q0_8_t i_gate;    // Input gate (sigmoid output)
    q0_8_t f_gate;    // Forget gate (sigmoid output)
    q0_8_t o_gate;    // Output gate (sigmoid output)
    q1_7_t g_gate;    // Cell gate (tanh output)

    // Element-wise products
    logic signed [23:0] f_mul_c_prev;  // Q6.18: f × c_prev
    logic signed [15:0] i_mul_g;       // Q1.15: i × g
    cell_t f_mul_c_q6_10;              // Q6.10: converted
    cell_t i_mul_g_q6_10;              // Q6.10: converted

    // Cell state update
    cell_t c_next_comb;

    // Cell state through tanh
    act_t c_next_q3_5;
    q1_7_t tanh_c;

    // Hidden state
    logic signed [16:0] h_next_prod;   // Q1.15: o × tanh(c)
    logic signed [16:0] h_next_rounded; // Q1.15 after rounding
    logic signed [16:0] h_next_shifted; // After shift, before cast
    act_t h_next_comb;

    // FIX 1 & 2 intermediates (declared locally for safety)
    logic signed [31:0] f_mul_c_wide;
    logic signed [31:0] i_mul_g_wide;
    
    // FIX 3 intermediate
    logic signed [31:0] c_next_q22_10;


    //==========================================================================
    // Format Conversion: Q22.10 → Q3.5
    //==========================================================================
    // Convert PE outputs from Q22.10 (32-bit) to Q3.5 (8-bit) for LUT input
    // Shift right by 5 bits (10 - 5 = 5) with rounding

    function automatic logic signed [7:0] q22_10_to_q3_5(logic signed [31:0] val);
        logic signed [31:0] rounded;
        logic signed [31:0] shifted;
        
        rounded = val + 16;  // Add 0.5 LSB for rounding (2^4 = 16)
        shifted = rounded >>> 5; // Arithmetic shift right
        
        // Saturate to 8-bit signed range [-128, 127]
        if (shifted > 127) begin
            return 8'sd127;
        end else if (shifted < -128) begin
            return -8'sd128; // 0x80
        end else begin
            return shifted[7:0];
        end
    endfunction

    assign pe_i_q3_5 = q22_10_to_q3_5(pe_i);
    assign pe_f_q3_5 = q22_10_to_q3_5(pe_f);
    assign pe_o_q3_5 = q22_10_to_q3_5(pe_o);
    assign pe_g_q3_5 = q22_10_to_q3_5(pe_g);

    //==========================================================================
    // Activation Functions (LUTs)
    //==========================================================================

    sigmoid_lut sigmoid_i (
        .addr(pe_i_q3_5),
        .data(i_gate)
    );

    sigmoid_lut sigmoid_f (
        .addr(pe_f_q3_5),
        .data(f_gate)
    );

    sigmoid_lut sigmoid_o (
        .addr(pe_o_q3_5),
        .data(o_gate)
    );

    tanh_lut tanh_g (
        .addr(pe_g_q3_5),
        .data(g_gate)
    );

    //==========================================================================
    // Cell State Update: ct = ft ⊙ ct-1 + it ⊙ gt
    //==========================================================================

    // f × c_prev: Q0.8 (unsigned) × Q6.10 (signed) → Q6.18 (24-bit)
    assign f_mul_c_prev = $signed({1'b0, f_gate}) * c_prev;

    // Convert Q6.18 → Q6.10 by shifting right 8 bits with rounding
    // FIX 1: Explicitly sign-extend 24-bit f_mul_c_prev to 32 bits.
    assign f_mul_c_wide = {{8{f_mul_c_prev[23]}}, f_mul_c_prev}; // 8 repetition of MSB (24+8=32)
    assign f_mul_c_q6_10 = cell_t'((f_mul_c_wide + 32'd128) >>> 8);

    // i × g: Q0.8 (unsigned) × Q1.7 (signed) → Q1.15 (16-bit)
    assign i_mul_g = $signed({1'b0, i_gate}) * $signed(g_gate);

    // Convert Q1.15 → Q6.10 by shifting right 5 bits with rounding
    // FIX 2: Explicitly sign-extend 16-bit i_mul_g to 32 bits.
    assign i_mul_g_wide = {{16{i_mul_g[15]}}, i_mul_g}; // 16 repetition of MSB (16+16=32)
    assign i_mul_g_q6_10 = cell_t'((i_mul_g_wide + 32'd16) >>> 5);

    // Sum: ct = (f ⊙ ct-1) + (i ⊙ g)
    assign c_next_comb = f_mul_c_q6_10 + i_mul_g_q6_10;

    //==========================================================================
    // Hidden State: ht = ot ⊙ tanh(ct)
    //==========================================================================

    // Convert ct from Q6.10 to Q3.5 for tanh LUT
    // FIX 3: Explicitly create Q22.10 from Q6.10 before calling the converter function.
    assign c_next_q22_10 = {{16{c_next_comb[15]}}, c_next_comb};
    assign c_next_q3_5 = q22_10_to_q3_5(c_next_q22_10);

    tanh_lut tanh_c_inst (
        .addr(c_next_q3_5),
        .data(tanh_c)
    );

    // o × tanh(c): Q0.8 (unsigned) × Q1.7 (signed) → Q1.15 (17-bit)
    assign h_next_prod = $signed({1'b0, o_gate}) * $signed(tanh_c);

    // Convert Q1.15 → Q3.5 by shifting right 10 bits with rounding
    assign h_next_rounded = h_next_prod + 17'sd512;  // Add 2^9 for rounding
    assign h_next_shifted = h_next_rounded >>> 10;   // Arithmetic shift right
    assign h_next_comb = act_t'(h_next_shifted[7:0]); // Take lower 8 bits

    //==========================================================================
    // Output Registers
    //==========================================================================

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            c_next <= '0;
            h_next <= '0;
        end else if (enable) begin
            c_next <= c_next_comb;
            h_next <= h_next_comb;
        end
    end

    //==========================================================================
    // Assertions (for simulation)
    //==========================================================================

    // `ifdef SIMULATION
    //     // Check for overflow in cell state
    //     always_ff @(posedge clk) begin
    //         if (enable) begin
    //             if (c_next_comb > 16'sd32767 || c_next_comb < -16'sd32768) begin
    //                 $warning("[EPU] Cell state overflow/underflow at time %t: c_next=%d", $time, c_next_comb);
    //             end
    //         end
    //     end
    // `endif

    // always_ff @(posedge clk) begin
    //     if (enable) begin
    //         $warning("DEBUG: time=%t enable=%b c_next=%d c_next_q3_5=%d tanh_c=%d o_gate=%d prod=%d comb=%d", 
    //                  $time, enable, c_next_comb, c_next_q3_5, tanh_c, o_gate, h_next_prod, h_next_comb);
    //     end
    // end

endmodule