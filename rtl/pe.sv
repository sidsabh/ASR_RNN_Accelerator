`include "types.svh"

//==============================================================================
// Processing Element (PE)
//==============================================================================
//
// Performs one multiply-accumulate (MAC) operation per cycle:
//   acc_out = acc_in + (weight × data)
//
// Arithmetic:
//   - weight (Q3.5) × data (Q3.5) → product (Q6.10, 16-bit)
//   - product sign-extended to Q22.10 (32-bit)
//   - accumulated in Q22.10 format
//
// Usage:
//   - Assert 'clear' to reset accumulator to 0
//   - Each cycle: provide weight, data, and previous acc value
//   - Output: new accumulator value
//
//==============================================================================

module pe (
    input  logic     clk,
    input  logic     rst_n,

    // Control
    input  logic     enable,     // Enable MAC operation
    input  logic     clear,      // Clear accumulator (synchronous)

    // Data inputs
    input  weight_t  weight,     // Q3.5 weight
    input  act_t     data,       // Q3.5 activation

    // Accumulator (Q22.10)
    output acc_t     acc_out     // Accumulated result
);

    //==========================================================================
    // Internal Signals
    //==========================================================================

    // Product: Q3.5 × Q3.5 = Q6.10 (16-bit)
    logic signed [15:0] product_q6_10;

    // Product extended to Q22.10 (32-bit)
    logic signed [31:0] product_q22_10;

    // Accumulator register
    acc_t acc_reg;

    //==========================================================================
    // Multiply
    //==========================================================================

    // Q3.5 × Q3.5 → Q6.10
    // Both inputs are 8-bit signed, product is 16-bit signed
    // Fractional bits: 5 + 5 = 10 ✓
    assign product_q6_10 = weight * data;

    //==========================================================================
    // Format Conversion: Q6.10 → Q22.10
    //==========================================================================

    // Sign-extend 16-bit Q6.10 to 32-bit Q22.10
    // Both have 10 fractional bits, so just sign-extend the upper bits
    assign product_q22_10 = {{16{product_q6_10[15]}}, product_q6_10};

    //==========================================================================
    // Accumulate
    //==========================================================================

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_reg <= '0;
        end else if (clear) begin
            acc_reg <= '0;
        end else if (enable) begin
            acc_reg <= acc_reg + product_q22_10;
        end
        // else: hold current value
    end

    // Output
    assign acc_out = acc_reg;

    //==========================================================================
    // Assertions (for simulation)
    //==========================================================================

    `ifdef SIMULATION
        // Check for overflow (shouldn't happen with Q22.10 for 379 MACs)
        always_ff @(posedge clk) begin
            if (enable && !clear) begin
                // Detect potential overflow by checking sign change
                if (product_q22_10[31] == acc_reg[31] &&
                    (acc_reg + product_q22_10)[31] != acc_reg[31]) begin
                    $warning("PE accumulator overflow detected at time %t", $time);
                end
            end
        end
    `endif

endmodule
