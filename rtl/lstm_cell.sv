`include "types.svh"

//==============================================================================
// Simplified LSTM Cell
//==============================================================================
//
// Computes one LSTM timestep given pre-activation values.
// Implements: it, ft, ot, gt → ct, ht
//
// This is a simplified version that accepts pre-computed gate pre-activations
// (the results of matrix-vector multiplies). A full implementation would
// include weight storage and PE array integration.
//
// Inputs:
//   - pe_i, pe_f, pe_o, pe_g: Gate pre-activations (Q22.10) from external MVM
//   - c_prev: Previous cell state (Q6.10)
//
// Outputs:
//   - c_next: New cell state (Q6.10)
//   - h_next: New hidden state (Q3.5)
//
//==============================================================================

module lstm_cell (
    input  logic     clk,
    input  logic     rst_n,
    input  logic     enable,      // Start computation

    // Gate pre-activations (Q22.10) - from matrix-vector multiply
    input  acc_t     pe_i,        // Input gate: W_ih @ x + W_hh @ h + b_i
    input  acc_t     pe_f,        // Forget gate: W_fh @ x + W_hh @ h + b_f
    input  acc_t     pe_o,        // Output gate: W_oh @ x + W_hh @ h + b_o
    input  acc_t     pe_g,        // Cell gate: W_gh @ x + W_hh @ h + b_g

    // Previous state
    input  cell_t    c_prev,      // Previous cell state (Q6.10)

    // Outputs
    output cell_t    c_next,      // New cell state (Q6.10)
    output act_t     h_next,      // New hidden state (Q3.5)
    output logic     valid        // Output valid flag
);

    //==========================================================================
    // Instantiate EPU
    //==========================================================================

    logic epu_valid;

    lstm_epu epu_inst (
        .clk     (clk),
        .rst_n   (rst_n),
        .enable  (enable),
        .pe_i    (pe_i),
        .pe_f    (pe_f),
        .pe_o    (pe_o),
        .pe_g    (pe_g),
        .c_prev  (c_prev),
        .c_next  (c_next),
        .h_next  (h_next)
    );

    //==========================================================================
    // Valid Signal Generation
    //==========================================================================
    // EPU has 1 cycle latency (registered outputs)

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            epu_valid <= 1'b0;
        end else begin
            epu_valid <= enable;
        end
    end

    assign valid = epu_valid;

endmodule
