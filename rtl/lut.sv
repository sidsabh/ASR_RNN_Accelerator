module lut_sigmoid (
    input  logic signed [7:0] addr,
    output logic [7:0] data
);
    logic [7:0] mem [0:255];
    
    initial begin
        $readmemh("rtl/data/sigmoid.hex", mem);
    end

    assign data = mem[addr[7:0]];
endmodule

module lut_tanh (
    input  logic signed [7:0] addr,
    output logic signed [7:0] data
);
    logic signed [7:0] mem [0:255];

    initial begin
        $readmemh("rtl/data/tanh.hex", mem);
    end

    assign data = mem[addr[7:0]];
endmodule
