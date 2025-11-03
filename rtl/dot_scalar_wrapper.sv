module dot_scalar_wrapper #(
  parameter int N = 8,
  parameter int W = 16,
  parameter logic signed [2*W-1:0] SCALAR = 32'sd3
)(
  input  logic clk, rst, start,
  input  logic signed [W-1:0] a0, a1, a2, a3, a4, a5, a6, a7,
  input  logic signed [W-1:0] b0, b1, b2, b3, b4, b5, b6, b7,
  output logic signed [2*W-1:0] y,
  output logic done
);

    integer cycles;
    always_ff @(posedge clk) begin
        if (rst) cycles <= 0;
        else if (!done && start) cycles <= cycles + 1;
        else if (done) $display("Latency = %0d cycles", cycles);
    end

  // Internal unpacked arrays
  logic signed [W-1:0] a [N];
  logic signed [W-1:0] b [N];

  // Collect individual ports into arrays
  assign a = '{a0, a1, a2, a3, a4, a5, a6, a7};
  assign b = '{b0, b1, b2, b3, b4, b5, b6, b7};

  // Instantiate the real design
  dot_scalar #(.N(N), .W(W), .SCALAR(SCALAR)) dut (
    .clk(clk), .rst(rst), .start(start),
    .a(a), .b(b),
    .y(y), .done(done)
  );
endmodule
