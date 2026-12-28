module processing_element #(

    parameter int DATA_WIDTH = 8,
    parameter int ACC_WIDTH  = 32,
    parameter int NUM_MAC    = 16

)(
    // Clock and reset
    input  logic clk_i,
    input  logic rst_ni,

    // Shared control
    input  logic enable_i,
    input  logic clear_i,

    // Individual lane selection
    input  logic [NUM_MAC-1:0] lane_mask_i,

    // Shared activation
    input  logic signed [DATA_WIDTH-1:0] pixel_i,

    // Packed weight bus
    input  logic [NUM_MAC*DATA_WIDTH-1:0] weights_i,

    // Packed accumulator results
    output wire [NUM_MAC*ACC_WIDTH-1:0] results_o
);

    // ==========================================
    // Parallel MAC array
    // ==========================================

    genvar i;

    generate

        for (i = 0; i < NUM_MAC; i = i + 1)
        begin : gen_mac

            // ==================================
            // Local signals
            // ==================================

            wire signed [DATA_WIDTH-1:0] weight;

            wire signed [ACC_WIDTH-1:0] mac_result;

            wire mac_enable;

            // ==================================
            // Weight extraction
            // ==================================

            assign weight =
                $signed(
                    weights_i[i*DATA_WIDTH +: DATA_WIDTH]
                );

            // ==================================
            // Lane enable generation
            // ==================================

            assign mac_enable =
                enable_i & lane_mask_i[i];

            // ==================================
            // MAC instantiation
            // ==================================

            mac_unit #(

                .DATA_WIDTH(DATA_WIDTH),
                .ACC_WIDTH(ACC_WIDTH)

            ) u_mac (

                .clk_i    (clk_i),
                .rst_ni   (rst_ni),

                .enable_i (mac_enable),
                .clear_i  (clear_i),

                .pixel_i  (pixel_i),
                .weight_i (weight),

                .acc_o    (mac_result)

            );

            // ==================================
            // Result packing
            // ==================================

            assign results_o[i*ACC_WIDTH +: ACC_WIDTH]
                = mac_result;

        end

    endgenerate

endmodule