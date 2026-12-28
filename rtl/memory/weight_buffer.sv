module weight_buffer #(

    parameter int DATA_WIDTH = 8,
    parameter int MAC_PER_PE = 16,
    parameter int DEPTH      = 512

)(

    input logic clk_i,

    // Write interface
    input logic wr_en_i,

    input logic [$clog2(DEPTH)-1:0]
        wr_addr_i,

    input logic [MAC_PER_PE*DATA_WIDTH-1:0]
        wr_data_i,

    // Read interface
    input logic rd_en_i,

    input logic [$clog2(DEPTH)-1:0]
        rd_addr_i,

    output logic [MAC_PER_PE*DATA_WIDTH-1:0]
        rd_data_o

);

    localparam int WORD_WIDTH =
        MAC_PER_PE * DATA_WIDTH;

    // Internal memory declaration
    // The attribute asks Gowin for block RAM, not flip-flops

    logic [WORD_WIDTH-1:0] mem [0:DEPTH-1] /* synthesis syn_ramstyle = "block_ram" */;

    // Write logic
    // No reset: block RAM contents cannot be cleared in one cycle

    always_ff @(posedge clk_i) begin

        if (wr_en_i)
            mem[wr_addr_i] <= wr_data_i;

    end

    // Read logic
    // Data appears one clock after the address, and holds when rd_en_i is low
    // Do not read and write the same address in the same cycle

    always_ff @(posedge clk_i) begin

        if (rd_en_i)
            rd_data_o <= mem[rd_addr_i];

    end

endmodule
