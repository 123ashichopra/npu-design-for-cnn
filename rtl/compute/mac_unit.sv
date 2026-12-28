module mac_unit #(

    parameter int DATA_WIDTH = 8,
    parameter int ACC_WIDTH  = 32

)(

    // Clock and reset
    input  logic clk_i,
    input  logic rst_ni,

    // Control signals
    input  logic enable_i,
    input  logic clear_i,

    // Signed input operands
    input  logic signed [DATA_WIDTH-1:0] pixel_i,
    input  logic signed [DATA_WIDTH-1:0] weight_i,

    // Accumulator output
    output logic signed [ACC_WIDTH-1:0] acc_o

);

    // ==================================================
    // Local parameters
    // ==================================================

    localparam int PRODUCT_WIDTH = 2 * DATA_WIDTH;

    // ==================================================
    // Internal signals
    // ==================================================

    logic signed [PRODUCT_WIDTH-1:0] product;

    logic signed [PRODUCT_WIDTH-1:0] product_q;

    logic signed [ACC_WIDTH-1:0] product_ext;

    // Delayed control signals
    logic enable_q;
    logic clear_q;

    // ==================================================
    // STAGE 1: Combinational multiplication
    // ==================================================

    assign product = pixel_i * weight_i;


    always_ff @(posedge clk_i) begin

        if (!rst_ni) begin

            product_q <= '0;
            enable_q  <= 1'b0;
            clear_q   <= 1'b0;

        end

        else begin

            product_q <= product;
            enable_q  <= enable_i;
            clear_q   <= clear_i;

        end

    end

    // ==================================================
    // Sign extension of registered product
    // ACC_WIDTH must be >= PRODUCT_WIDTH
    // ==================================================

    assign product_ext = {
        {(ACC_WIDTH-PRODUCT_WIDTH){
            product_q[PRODUCT_WIDTH-1]
        }},
        product_q
    };

    // ==================================================
    // STAGE 2: Accumulation
    // ==================================================

    always_ff @(posedge clk_i) begin

        if (!rst_ni) begin

            acc_o <= '0;

        end

        else if (clear_q) begin

            if (enable_q)
                acc_o <= product_ext;

            else
                acc_o <= '0;

        end

        else if (enable_q) begin

            acc_o <= acc_o + product_ext;

        end

    end

endmodule