module lstm_epu #(
    parameter int W_DATA = 8,
    parameter int W_CELL = 16,
    parameter int W_ACC = 16 // Input from PE buffer (accumulator width)
)(
    input  logic                       clk,
    input  logic                       rst_n,
    input  logic                       en,
    
    // Inputs from PE Buffers (pre-activation)
    input  logic signed [W_ACC-1:0]    gate_i_in,
    input  logic signed [W_ACC-1:0]    gate_f_in,
    input  logic signed [W_ACC-1:0]    gate_o_in,
    input  logic signed [W_ACC-1:0]    gate_g_in, // cell candidate
    
    // Input from Context Memory
    input  logic signed [W_CELL-1:0]   c_prev,
    
    // Outputs
    output logic signed [W_DATA-1:0]   h_t,
    output logic signed [W_CELL-1:0]   c_t
);

    // Fixed-point configuration (must match Python model)
    // Sigmoid/Tanh LUT input: assume top 8 bits of accumulator (after some shift)
    // Let's assume inputs are already shifted/scaled to be used as address or close to it.
    // Or we take top 8 bits.
    // Python model: x_float = x_int / (2**9). Range approx -4 to 4.
    // 8-bit signed covers -128 to 127.
    // If we map -4..4 to -128..127, we have 5 fractional bits (Q3.5).
    // So we need to shift input to match Q3.5.
    
    // Let's assume we take bits [W_ACC-1 : W_ACC-8] as address?
    // Or we parameterize the shift.
    parameter int SHIFT_LUT = 8; // Example
    
    logic signed [7:0] addr_i, addr_f, addr_o, addr_g, addr_c;
    
    // Saturation Logic for Accumulator (Q7.9) -> LUT Address (Q3.5)
    // We want bits [11:4]. Check overflow on [14:11].
    function automatic logic signed [7:0] saturate_acc(input logic signed [15:0] val);
        logic sign;
        sign = val[15];
        if (sign == 0) begin // Positive
            if (|val[14:11]) return 8'd127; // Saturate max
            else return val[11:4];
        end else begin // Negative
            if (!(&val[14:11])) return -8'd128; // Saturate min
            else return val[11:4];
        end
    endfunction

    assign addr_i = saturate_acc(gate_i_in);
    assign addr_f = saturate_acc(gate_f_in);
    assign addr_o = saturate_acc(gate_o_in);
    assign addr_g = saturate_acc(gate_g_in);
    
    // LUT outputs (0..1 for sigmoid, -1..1 for tanh)
    // Sigmoid: unsigned Q0.8 (0 to 255 representing 0.0 to 1.0)
    // Tanh: signed Q1.7 (-128 to 127 representing -1.0 to 1.0)
    logic [7:0]        sig_i, sig_f, sig_o;
    logic signed [7:0] tanh_g;
    
    // Instantiate LUTs
    // We can share LUTs if we pipeline, but for now parallel.
    lut_sigmoid u_lut_i (.addr(addr_i), .data(sig_i));
    lut_sigmoid u_lut_f (.addr(addr_f), .data(sig_f));
    lut_sigmoid u_lut_o (.addr(addr_o), .data(sig_o));
    lut_tanh    u_lut_g (.addr(addr_g), .data(tanh_g));
    
    // Cell Update
    // c_t = f_t * c_{t-1} + i_t * g_t
    // f_t (Q0.8) * c_prev (Q6.10) -> Q6.18
    // i_t (Q0.8) * g_t (Q1.7) -> Q1.15

    // We need to align to W_CELL (Q6.10).
    // Shift amounts depend on fixed point format.
    // Let's use parameters for shifts.
    parameter int SHIFT_MUL_F = 7; // Q0.7 * Q6.10 -> Q6.17 -> shift 7 -> Q6.10
    parameter int SHIFT_MUL_I = 3; // Q0.7 * Q1.6 -> Q1.13 -> shift 3 -> Q6.10
    
    
    logic signed [W_CELL+8:0] term1;
    logic signed [16:0]       term2; // 8+8+1
    
    always_comb begin
        term1 = $signed({1'b0, sig_f}) * c_prev; // Unsigned * Signed
        term2 = $signed({1'b0, sig_i}) * tanh_g;
    end
    
    logic signed [W_CELL-1:0] c_t_next;
    
    assign c_t_next = (W_CELL'(term1 >>> SHIFT_MUL_F)) + (W_CELL'(term2 >>> SHIFT_MUL_I));
    
    // Output c_t
    // Saturate?
    // For now simple assign
    assign c_t = c_t_next;
    
    always_comb begin
        if (en && (gate_i_in != 0 || gate_g_in != 0)) begin
             $display("[%0t] EPU: i_in=%0d g_in=%0d -> addr_i=%0d addr_g=%0d -> sig_i=%0d tanh_g=%0d -> term2=%0d -> c_t=%0d", 
                      $time, gate_i_in, gate_g_in, addr_i, addr_g, sig_i, tanh_g, term2, c_t);
        end
    end
    
    // Hidden State
    // h_t = o_t * tanh(c_t)
    
    // Saturation Logic for Cell State (Q5.10) -> LUT Address (Q3.5)
    // We want bits [12:5]. Check overflow on [14:12].
    function automatic logic signed [7:0] saturate_cell(input logic signed [15:0] val);
        logic sign;
        sign = val[15];
        if (sign == 0) begin // Positive
            if (|val[14:12]) return 8'd127; // Saturate max
            else return val[12:5];
        end else begin // Negative
            if (!(&val[14:12])) return -8'd128; // Saturate min
            else return val[12:5];
        end
    endfunction

    assign addr_c = saturate_cell(c_t_next); // Address for tanh(c_t)
    logic signed [7:0] tanh_c;
    lut_tanh u_lut_c (.addr(addr_c), .data(tanh_c));
    
    logic signed [16:0] term_h;
    parameter int SHIFT_MUL_O = 8; // Q0.7 * Q1.6 -> Q1.13 -> shift 8 -> Q3.5

    assign term_h = $signed({1'b0, sig_o}) * tanh_c;
    
    assign h_t = W_DATA'(term_h >>> SHIFT_MUL_O);

endmodule