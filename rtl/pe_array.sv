`include "types.svh"

//==============================================================================
// PE Array - Parallel Processing Elements
//==============================================================================
//
// Instantiates N_PE processing elements to compute matrix-vector multiply
// in parallel. All PEs operate simultaneously on the same input data but
// with different weights.
//
// Usage:
//   - Stream input data one element at a time (broadcast to all PEs)
//   - Provide N_PE weights in parallel (one per PE)
//   - All PEs accumulate simultaneously
//   - After processing all inputs, read N_PE accumulated results
//
// Example: Computing y = W @ x where W is [256, 123]
//   - With N_PE=32, compute 32 outputs in parallel
//   - Need 8 rounds to compute all 256 outputs
//   - Each round: 123 cycles (one per input element)
//
//==============================================================================

module pe_array #(
    parameter int N_PE = 32  // Number of parallel PEs
)(
    input  logic     clk,
    input  logic     rst_n,

    // Control (broadcast to all PEs)
    input  logic     enable,     // Enable MAC operation
    input  logic     clear,      // Clear all accumulators

    // Data inputs
    input  weight_t  weights [N_PE],  // One weight per PE
    input  act_t     data,            // Single data value (broadcast)

    // Outputs
    output acc_t     acc_out [N_PE]   // One accumulator per PE
);

    //==========================================================================
    // PE Instantiation
    //==========================================================================

    genvar i;
    generate
        for (i = 0; i < N_PE; i++) begin : gen_pe
            pe pe_inst (
                .clk     (clk),
                .rst_n   (rst_n),
                .enable  (enable),
                .clear   (clear),
                .weight  (weights[i]),
                .data    (data),
                .acc_out (acc_out[i])
            );
        end
    endgenerate

endmodule
