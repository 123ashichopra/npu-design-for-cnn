`timescale 1ns/1ps

module weight_buffer_tb;

    localparam int DATA_WIDTH = 8;
    localparam int MAC_PER_PE = 16;
    localparam int DEPTH      = 512;
    localparam int AW         = $clog2(DEPTH);
    localparam int WORD_WIDTH = MAC_PER_PE * DATA_WIDTH;

    logic                  clk_i = 1'b0;
    logic                  wr_en_i = 1'b0;
    logic [AW-1:0]         wr_addr_i = '0;
    logic [WORD_WIDTH-1:0] wr_data_i = '0;
    logic                  rd_en_i = 1'b0;
    logic [AW-1:0]         rd_addr_i = '0;
    logic [WORD_WIDTH-1:0] rd_data_o;

    logic [WORD_WIDTH-1:0] model [0:DEPTH-1];
    logic [WORD_WIDTH-1:0] expected;

    int checks = 0;
    int errors = 0;

    weight_buffer #(
        .DATA_WIDTH(DATA_WIDTH),
        .MAC_PER_PE(MAC_PER_PE),
        .DEPTH(DEPTH)
    ) dut (.*);

    always #5 clk_i = ~clk_i;

    function automatic logic [WORD_WIDTH-1:0] random_word();
        for (int k = 0; k < MAC_PER_PE; k++)
            random_word[k*DATA_WIDTH +: DATA_WIDTH] = DATA_WIDTH'($urandom);
    endfunction

    task automatic check(input string name);
        checks++;
        if (rd_data_o !== expected) begin
            errors++;
            if (errors <= 5)
                $display("FAIL %s: got %h, expected %h", name, rd_data_o, expected);
        end
    endtask

    initial begin
        $dumpfile("weight_buffer.vcd");
        $dumpvars(0, weight_buffer_tb);

        // Test 1: fill every address, then read every address
        @(negedge clk_i);
        for (int a = 0; a < DEPTH; a++) begin
            wr_en_i   = 1'b1;
            wr_addr_i = AW'(a);
            wr_data_i = random_word();
            model[a]  = wr_data_i;
            @(negedge clk_i);
        end
        wr_en_i = 1'b0;

        for (int a = 0; a < DEPTH; a++) begin
            rd_en_i   = 1'b1;
            rd_addr_i = AW'(a);
            expected  = model[a];
            @(negedge clk_i);
            check("fill and read");
        end

        // Test 2: output holds while rd_en_i is low, even if the address moves
        rd_en_i = 1'b0;
        repeat (20) begin
            rd_addr_i = AW'($urandom);
            @(negedge clk_i);
            check("hold");
        end

        // Test 3: random reads and writes together, never to the same address
        repeat (20000) begin
            wr_en_i   = 1'($urandom);
            rd_en_i   = 1'($urandom);
            wr_addr_i = AW'($urandom);
            rd_addr_i = AW'($urandom);
            wr_data_i = random_word();
            if (rd_addr_i == wr_addr_i)
                rd_addr_i = rd_addr_i ^ AW'(1);

            if (rd_en_i) expected = model[rd_addr_i];
            if (wr_en_i) model[wr_addr_i] = wr_data_i;
            @(negedge clk_i);
            check("random read and write");
        end

        if (errors == 0) $display("PASS: %0d checks", checks);
        else             $display("FAILED: %0d of %0d checks", errors, checks);
        $finish;
    end

endmodule
