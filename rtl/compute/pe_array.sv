module pe_array #(

    parameter int DATA_WIDTH = 8,
    parameter int ACC_WIDTH  = 32,
    parameter int NUM_MAC    = 16,
    parameter int NUM_PE     = 2

)(

    // Clock and reset
    input  logic clk_i,
    input  logic rst_ni,

    // Shared control signals
    input  logic enable_i,
    input  logic clear_i,

    // One bit per PE: 0 = no output position for this PE
    input  logic [NUM_PE-1:0] pe_mask_i,

    // One bit per MAC lane, shared by all PEs
    input  logic [NUM_MAC-1:0] lane_mask_i,

    // One pixel per PE
    input  logic [NUM_PE*DATA_WIDTH-1:0] pixels_i,

    // One weight per MAC lane, shared by all PEs
    input  logic [NUM_MAC*DATA_WIDTH-1:0] weights_i,

    // PE p, lane k is at [(p*NUM_MAC + k)*ACC_WIDTH +: ACC_WIDTH]
    output wire [NUM_PE*NUM_MAC*ACC_WIDTH-1:0] results_o

);

    // Number of result bits produced by one PE
    localparam int PE_OUT_W = NUM_MAC * ACC_WIDTH;

    // ==================================================
    // Parallel PE generation
    // Each PE computes a different output position
    // ==================================================

    genvar p;

    generate

        for (p = 0; p < NUM_PE; p = p + 1) begin : gen_pe

            wire pe_enable;

            assign pe_enable = enable_i & pe_mask_i[p];

            processing_element #(

                .DATA_WIDTH(DATA_WIDTH),
                .ACC_WIDTH(ACC_WIDTH),
                .NUM_MAC(NUM_MAC)

            ) u_pe (

                .clk_i       (clk_i),
                .rst_ni      (rst_ni),

                .enable_i    (pe_enable),
                .clear_i     (clear_i),

                .lane_mask_i (lane_mask_i),

                .pixel_i     (pixels_i[p*DATA_WIDTH +: DATA_WIDTH]),
                .weights_i   (weights_i),

                .results_o   (results_o[p*PE_OUT_W +: PE_OUT_W])

            );

        end

    endgenerate

endmodule
