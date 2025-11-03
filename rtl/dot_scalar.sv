module dot_scalar #(
  parameter int N = 8,
  parameter int W = 8,
  // promote scalar to full width (sign-extended)
  parameter logic signed [2*W-1:0] SCALAR = 32'sd3
)(
  input  logic clk, rst, start,
  input  logic signed [W-1:0] a [N],
  input  logic signed [W-1:0] b [N],
  output logic signed [2*W-1:0] y,
  output logic done
);

  logic signed [2*W-1:0] acc;
  integer i;

  always_ff @(posedge clk) begin
    if (rst) begin
      acc  <= '0;
      done <= 1'b0;
      y    <= '0;
    end
    else if (start) begin
      // perform the whole dot product combinationally within this cycle
      logic signed [2*W-1:0] tmp;
      tmp = '0;
      for (i = 0; i < N; i++)
        tmp += a[i] * b[i];
      tmp += SCALAR;
      acc  <= tmp;
      y    <= tmp;
      done <= 1'b1;
    end
    else begin
      done <= 1'b0;
    end
  end
endmodule
