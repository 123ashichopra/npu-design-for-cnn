module pe_wrapper #(

    parameter int DATA_WIDTH = 8,
    parameter int ACC_WIDTH  = 32,
    parameter int NUM_MAC    = 16,
    parameter int NUM_PE     = 2

)(
    // Clock and reset
    input  logic clk_i,
    input  logic rst_ni,

    // Serial input
    input  logic din_i,

    // Parallel result capture
    input  logic load_i,

    // Serial output
    output wire dout_o
);

    // ==========================================
    // Local parameters
    // ==========================================

    localparam int WEIGHT_WIDTH =
        NUM_MAC * DATA_WIDTH;

    localparam int PIXEL_WIDTH =
        NUM_PE * DATA_WIDTH;

    localparam int IN_W =
        2 + NUM_PE + NUM_MAC + PIXEL_WIDTH + WEIGHT_WIDTH;

    localparam int OUT_W =
        NUM_PE * NUM_MAC * ACC_WIDTH;

    // ==========================================
    // Shift registers
    // ==========================================

    logic [IN_W-1:0]  in_sr;
    logic [OUT_W-1:0] out_sr;

    // ==========================================
    // PE array input signals
    // ==========================================

    wire clear;
    wire enable;

    wire [NUM_PE-1:0] pe_mask;

    wire [NUM_MAC-1:0] lane_mask;

    wire [PIXEL_WIDTH-1:0] pixels;

    wire [WEIGHT_WIDTH-1:0] weights;

    // ==========================================
    // PE array output signals
    // ==========================================

    wire [OUT_W-1:0] results;

    // ==========================================
    // Serial input shift register
    // ==========================================

    always_ff @(posedge clk_i) begin

        if (!rst_ni) begin

            in_sr <= '0;

        end

        else begin

            in_sr <= {
                in_sr[IN_W-2:0],
                din_i
            };

        end

    end

    // ==========================================
    // Unpack input data
    // ==========================================

    assign {
        clear,
        enable,
        pe_mask,
        lane_mask,
        pixels,
        weights
    } = in_sr;

    // ==========================================
    // PE array instantiation
    // ==========================================

    pe_array #(

        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH(ACC_WIDTH),
        .NUM_MAC(NUM_MAC),
        .NUM_PE(NUM_PE)

    ) u_dut (

        .clk_i       (clk_i),
        .rst_ni      (rst_ni),

        .enable_i    (enable),
        .clear_i     (clear),

        .pe_mask_i   (pe_mask),
        .lane_mask_i (lane_mask),

        .pixels_i    (pixels),
        .weights_i   (weights),

        .results_o   (results)

    );

    // ==========================================
    // Parallel capture and serial output
    // ==========================================

    always_ff @(posedge clk_i) begin

        if (!rst_ni) begin

            out_sr <= '0;

        end

        else if (load_i) begin

            out_sr <= results;

        end

        else begin

            out_sr <= {
                out_sr[OUT_W-2:0],
                1'b0
            };

        end

    end

    // ==========================================
    // Serial output
    // ==========================================

    assign dout_o = out_sr[OUT_W-1];

endmodule