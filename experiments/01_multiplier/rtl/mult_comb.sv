module mult_comb (
    input  logic signed [15:0] a_i,
    input  logic signed [15:0] b_i,

    output logic signed [31:0] product_o
);

    assign product_o = a_i * b_i;

endmodule