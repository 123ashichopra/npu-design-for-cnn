// Runs one full convolution layer through weight_buffer and pe_array,
// and compares every output with python/reference/conv2d_ref.py.
//
// The testbench plays the parts that do not exist in RTL yet:
// the scheduler, the address generator and the activation buffer.

`timescale 1ns/1ps

module conv_layer_tb;

    localparam int NUM_PE  = 2;
    localparam int NUM_MAC = 16;
    localparam int DEPTH   = 1024;
    localparam int MAX_LAT = 4;

    typedef struct packed {
        logic                    enable;
        logic                    clear;
        logic [NUM_PE-1:0]       pe_mask;
        logic [NUM_MAC-1:0]      lane_mask;
        logic [NUM_PE-1:0][7:0]  pixels;
        logic                    last;
        int                      pass;
        int                      row;
        int                      col;
    } step_t;

    logic                           clk = 1'b0;
    logic                           rst_n = 1'b0;
    logic                           wr_en = 1'b0;
    logic                           rd_en = 1'b0;
    logic [$clog2(DEPTH)-1:0]       wr_addr = '0;
    logic [$clog2(DEPTH)-1:0]       rd_addr = '0;
    logic [NUM_MAC*8-1:0]           wr_data = '0;
    logic [NUM_MAC*8-1:0]           rd_data;
    wire  [NUM_PE*NUM_MAC*32-1:0]   results;

    step_t pipe [0:MAX_LAT+2];
    step_t mac_in;

    logic [7:0]           image    [0:65535];
    logic [NUM_MAC*8-1:0] weights  [0:DEPTH-1];
    logic [31:0]          expected [0:65535];

    int cin, cout, h, w, k, stride, pad, oh, ow, words;
    int latency, file, cycles, checks, errors;
    string dir;

    always #5 clk = ~clk;

    weight_buffer #(.DATA_WIDTH(8), .MAC_PER_PE(NUM_MAC), .DEPTH(DEPTH)) u_weights (
        .clk_i     (clk),
        .wr_en_i   (wr_en),
        .wr_addr_i (wr_addr),
        .wr_data_i (wr_data),
        .rd_en_i   (rd_en),
        .rd_addr_i (rd_addr),
        .rd_data_o (rd_data)
    );

    pe_array #(.NUM_MAC(NUM_MAC), .NUM_PE(NUM_PE)) u_array (
        .clk_i       (clk),
        .rst_ni      (rst_n),
        .enable_i    (mac_in.enable),
        .clear_i     (mac_in.clear),
        .pe_mask_i   (mac_in.pe_mask),
        .lane_mask_i (mac_in.lane_mask),
        .pixels_i    (mac_in.pixels),
        .weights_i   (rd_data),
        .results_o   (results)
    );

    // Pixel lookup with zero padding
    function automatic logic [7:0] pixel(input int ic, input int r, input int c);
        if (r < 0 || r >= h || c < 0 || c >= w) return 8'd0;
        return image[(ic * h + r) * w + c];
    endfunction

    // Send one step, then advance one clock and check any finished window
    task automatic tick(input step_t s);
        step_t done;
        int    oc, col, index;

        for (int i = MAX_LAT + 2; i > 0; i--) pipe[i] = pipe[i-1];
        pipe[0] = s;
        mac_in  = pipe[latency];
        done    = pipe[latency + 2];

        if (done.last) begin
            for (int p = 0; p < NUM_PE; p++) begin
                for (int m = 0; m < NUM_MAC; m++) begin
                    if (done.pe_mask[p] && done.lane_mask[m]) begin
                        oc    = done.pass * NUM_MAC + m;
                        col   = done.col + p;
                        index = (oc * oh + done.row) * ow + col;
                        checks++;
                        if (results[(p*NUM_MAC + m)*32 +: 32] !== expected[index]) begin
                            errors++;
                            if (errors <= 3)
                                $display("  wrong: channel %0d row %0d col %0d: got %0d, expected %0d",
                                         oc, done.row, col,
                                         $signed(results[(p*NUM_MAC + m)*32 +: 32]),
                                         $signed(expected[index]));
                        end
                    end
                end
            end
        end

        @(negedge clk);
        cycles++;
    endtask

    // Measure how many clocks the weight buffer takes to deliver a word
    task automatic measure_latency();
        for (int a = 0; a < 2; a++) begin
            wr_en   = 1'b1;
            wr_addr = a[$clog2(DEPTH)-1:0];
            wr_data = (a == 0) ? {NUM_MAC{8'hA5}} : {NUM_MAC{8'h5A}};
            @(negedge clk);
        end
        wr_en   = 1'b0;
        rd_en   = 1'b1;
        rd_addr = 1;
        repeat (MAX_LAT + 2) @(negedge clk);
        rd_addr = 0;
        latency = 0;
        while (rd_data !== {NUM_MAC{8'hA5}} && latency <= MAX_LAT) begin
            @(negedge clk);
            latency++;
        end
        rd_en = 1'b0;
        if (latency < 1 || latency > MAX_LAT) begin
            $display("FAIL: weight buffer read latency not in 1 to %0d", MAX_LAT);
            $finish;
        end
    endtask

    initial begin
        step_t s, idle;
        int    count;

        if (!$value$plusargs("dir=%s", dir)) dir = ".";
        file  = $fopen({dir, "/config.txt"}, "r");
        count = $fscanf(file, "%d %d %d %d %d %d %d %d %d %d",
                        cin, cout, h, w, k, stride, pad, oh, ow, words);
        $fclose(file);
        if (count != 10) begin
            $display("FAIL: cannot read %s/config.txt", dir);
            $finish;
        end
        $readmemh({dir, "/image.hex"},    image,    0, cin*h*w - 1);
        $readmemh({dir, "/weights.hex"},  weights,  0, words - 1);
        $readmemh({dir, "/expected.hex"}, expected, 0, cout*oh*ow - 1);

        if ($test$plusargs("wave")) begin
            $dumpfile("conv_layer.vcd");
            $dumpvars(0, conv_layer_tb);
        end

        idle = '0;
        for (int i = 0; i <= MAX_LAT + 2; i++) pipe[i] = '0;
        mac_in = '0;
        repeat (3) @(negedge clk);
        rst_n = 1'b1;
        measure_latency();

        // Load the weights
        for (int a = 0; a < words; a++) begin
            wr_en   = 1'b1;
            wr_addr = a[$clog2(DEPTH)-1:0];
            wr_data = weights[a];
            @(negedge clk);
        end
        wr_en  = 1'b0;
        cycles = 0;

        // The loop order your scheduler will need
        for (int pass = 0; pass * NUM_MAC < cout; pass++)
            for (int row = 0; row < oh; row++)
                for (int col = 0; col < ow; col += NUM_PE)
                    for (int ic = 0; ic < cin; ic++)
                        for (int m = 0; m < k; m++)
                            for (int n = 0; n < k; n++) begin
                                s        = '0;
                                s.enable = 1'b1;
                                s.clear  = (ic == 0 && m == 0 && n == 0);
                                s.last   = (ic == cin-1 && m == k-1 && n == k-1);
                                s.pass   = pass;
                                s.row    = row;
                                s.col    = col;
                                for (int l = 0; l < NUM_MAC; l++)
                                    s.lane_mask[l] = (pass * NUM_MAC + l < cout);
                                for (int p = 0; p < NUM_PE; p++) begin
                                    s.pe_mask[p] = (col + p < ow);
                                    s.pixels[p]  = pixel(ic, row*stride + m - pad,
                                                         (col+p)*stride + n - pad);
                                end
                                rd_en   = 1'b1;
                                rd_addr = 10'(((pass*cin + ic)*k + m)*k + n);
                                tick(s);
                            end

        rd_en = 1'b0;
        repeat (MAX_LAT + 3) tick(idle);
        cycles = cycles - (MAX_LAT + 3) + latency + 1;

        if (errors == 0 && checks == cout*oh*ow)
            $display("PASS  %0d outputs, %0d cycles, MACs busy %0d%%", checks, cycles,
                     (100 * cout*oh*ow*cin*k*k) / (cycles * NUM_PE * NUM_MAC));
        else
            $display("FAIL  %0d wrong, %0d of %0d outputs checked", errors, checks, cout*oh*ow);
        $finish;
    end

endmodule
