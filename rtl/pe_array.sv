module pe_array #(
    parameter int N_PE = 32,
    parameter int W_WEIGHT = 6,
    parameter int W_DATA = 8,
    parameter int W_ACC = 16
)(
    input  logic                                   clk,
    input  logic                                   rst_n,
    input  logic                                   en,
    input  logic                                   load_bias,
    input  logic signed [W_DATA-1:0]               data_in, // Broadcast scalar
    input  logic signed [N_PE-1:0][W_WEIGHT-1:0]   weights, // Packed array
    input  logic signed [N_PE-1:0][W_ACC-1:0]      biases,  // Packed array
    output logic signed [N_PE-1:0][W_ACC-1:0]      data_out // Packed array
);

    genvar i;
    generate
        for (i = 0; i < N_PE; i++) begin : gen_pe
            pe #(
                .W_WEIGHT(W_WEIGHT),
                .W_DATA(W_DATA),
                .W_ACC(W_ACC)
            ) u_pe (
                .clk(clk),
                .rst_n(rst_n),
                .weight(weights[i]),
                .data_in(data_in),
                .bias(biases[i]),
                .load_bias(load_bias),
                .en(en),
                .data_out(data_out[i])
            );
        end
    endgenerate

endmodule
