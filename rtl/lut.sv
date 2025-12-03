`include "types.svh"

//==============================================================================
// Lookup Table (LUT) Module
//==============================================================================
//
// Implements activation functions using 256-entry lookup tables.
// Supports sigmoid and tanh functions.
//
// LUT Format:
//   - Input: 8-bit signed address (Q3.5) - range [-4, +4) with 1/32 step
//   - Sigmoid output: 8-bit unsigned (Q0.8) - range [0, 1) with 1/128 step
//   - Tanh output: 8-bit signed (Q1.7) - range [-1, +1) with 1/64 step
//
// Usage:
//   - Instantiate with LUT_TYPE parameter ("sigmoid" or "tanh")
//   - addr input is Q3.5 signed
//   - data output format depends on LUT_TYPE
//   - Purely combinational (no clock required)
//
//==============================================================================

module lut #(
    parameter string LUT_TYPE = "sigmoid",  // "sigmoid" or "tanh"
    parameter string LUT_FILE = ""          // Path to hex file
)(
    input  logic [7:0]  addr,               // Q3.5 signed input
    output logic [7:0]  data                // Output (unsigned for sigmoid, signed for tanh)
);

    //==========================================================================
    // LUT Memory
    //==========================================================================

    // 256-entry lookup table (8-bit output)
    logic [7:0] lut_mem [0:255];

    //==========================================================================
    // Initialize LUT from hex file
    //==========================================================================

    initial begin
        if (LUT_FILE != "") begin
            $readmemh(LUT_FILE, lut_mem);
            $display("[LUT] Loaded %s LUT from %s", LUT_TYPE, LUT_FILE);
        end else begin
            $error("[LUT] No LUT_FILE specified for %s LUT", LUT_TYPE);
        end
    end

    //==========================================================================
    // Lookup (Combinational)
    //==========================================================================

    // Convert signed address to unsigned index [0, 255]
    // Signed -128..-1 maps to 128..255
    // Signed 0..127 maps to 0..127
    logic [7:0] index;
    assign index = addr;

    // Lookup value
    assign data = lut_mem[index];

    //==========================================================================
    // Assertions (for simulation)
    //==========================================================================

    `ifdef SIMULATION
        initial begin
            // Verify LUT was loaded
            if (LUT_FILE == "") begin
                $error("[LUT] LUT_FILE parameter not set!");
            end

            // Check a few key values after initialization
            #1;  // Wait for $readmemh to complete
            if (LUT_TYPE == "sigmoid") begin
                // Sigmoid(0) should be around 0.5 (64 in Q0.8)
                // Address 0 in Q3.5 is value 0.0
                if (lut_mem[0] < 60 || lut_mem[0] > 68) begin
                    $warning("[LUT] Sigmoid(0) = %d, expected ~64", lut_mem[0]);
                end
            end else if (LUT_TYPE == "tanh") begin
                // Tanh(0) should be 0 (0 in Q1.7)
                if (lut_mem[0] != 0) begin
                    $warning("[LUT] Tanh(0) = %d, expected 0", lut_mem[0]);
                end
            end
        end
    `endif

endmodule


//==============================================================================
// Convenience Wrappers
//==============================================================================

// Sigmoid LUT
module sigmoid_lut (
    input  act_t   addr,      // Q3.5 signed input
    output q0_8_t  data       // Q0.8 unsigned output
);
    lut #(
        .LUT_TYPE("sigmoid"),
        .LUT_FILE("rtl/data/sigmoid.hex")
    ) sigmoid_inst (
        .addr(addr),
        .data(data)
    );
endmodule


// Tanh LUT
module tanh_lut (
    input  act_t   addr,      // Q3.5 signed input
    output q1_7_t  data       // Q1.7 signed output
);
    lut #(
        .LUT_TYPE("tanh"),
        .LUT_FILE("rtl/data/tanh.hex")
    ) tanh_inst (
        .addr(addr),
        .data(data)
    );
endmodule
