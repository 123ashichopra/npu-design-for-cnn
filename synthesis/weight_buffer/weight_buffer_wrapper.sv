// For place and route timing only. Do not load this onto the board:
// wr_en and the addresses change randomly while data shifts in.

module weight_buffer_wrapper #(

    parameter int DATA_WIDTH = 8,
    parameter int MAC_PER_PE = 16,
    parameter int DEPTH      = 512

)(

    input  logic clk_i,
    input  logic rst_ni,
    input  logic din_i,
    input  logic load_i,
    output wire  dout_o

);

    localparam int ADDR_WIDTH = $clog2(DEPTH);
    localparam int WORD_WIDTH = MAC_PER_PE * DATA_WIDTH;
    localparam int IN_W       = 2 + 2 * ADDR_WIDTH + WORD_WIDTH;

    logic [IN_W-1:0]       in_sr;
    logic [WORD_WIDTH-1:0] out_sr;

    wire                   wr_en;
    wire                   rd_en;
    wire [ADDR_WIDTH-1:0]  wr_addr;
    wire [ADDR_WIDTH-1:0]  rd_addr;
    wire [WORD_WIDTH-1:0]  wr_data;
    wire [WORD_WIDTH-1:0]  rd_data;

    assign {wr_en, rd_en, wr_addr, rd_addr, wr_data} = in_sr;

    always_ff @(posedge clk_i) begin

        if (!rst_ni) in_sr <= '0;
        else         in_sr <= {in_sr[IN_W-2:0], din_i};

    end

    weight_buffer #(

        .DATA_WIDTH(DATA_WIDTH),
        .MAC_PER_PE(MAC_PER_PE),
        .DEPTH(DEPTH)

    ) u_dut (

        .clk_i     (clk_i),

        .wr_en_i   (wr_en),
        .wr_addr_i (wr_addr),
        .wr_data_i (wr_data),

        .rd_en_i   (rd_en),
        .rd_addr_i (rd_addr),
        .rd_data_o (rd_data)

    );

    always_ff @(posedge clk_i) begin

        if (!rst_ni)     out_sr <= '0;
        else if (load_i) out_sr <= rd_data;
        else             out_sr <= {out_sr[WORD_WIDTH-2:0], 1'b0};

    end

    assign dout_o = out_sr[WORD_WIDTH-1];

endmodule
