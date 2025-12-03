module pe #(
    parameter int W_WEIGHT = 6,
    parameter int W_DATA = 8,
    parameter int W_ACC = 16
)(
    input  logic                       clk,
    input  logic                       rst_n,
    input  logic signed [W_WEIGHT-1:0] weight,
    input  logic signed [W_DATA-1:0]   data_in,
    input  logic signed [W_ACC-1:0]    bias,
    input  logic                       load_bias, // If 1, acc <= bias + prod. If 0, acc <= acc + prod.
    input  logic                       en,        // Enable MAC operation
    output logic signed [W_ACC-1:0]    data_out
);

    logic signed [W_ACC-1:0] acc;
    logic signed [W_WEIGHT+W_DATA-1:0] prod;

    // Multiplication
    assign prod = weight * data_in;


    // Accumulation
    always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
            acc <= '0;
        end else if (en) begin
            if (load_bias) begin
                // PURE bias load – ignore prod entirely
                acc <= bias;
            end else begin
                acc <= acc + (W_ACC'(prod));
            end
        end
    end


    assign data_out = acc;

endmodule
