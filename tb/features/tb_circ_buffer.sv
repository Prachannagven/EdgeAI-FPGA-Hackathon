// ============================================================================
// tb_circ_buffer.sv — Testbench for circ_buffer
// ============================================================================
`timescale 1ns / 1ps

module tb_circ_buffer;

    localparam int CLK_PER = 10;
    localparam int DEPTH = 8;   // small for testing
    localparam int WIDTH = 16;

    logic clk = 0;
    logic rst_n;
    always #(CLK_PER/2) clk = ~clk;

    logic signed [WIDTH-1:0] wr_data;
    logic                     wr_en;
    logic [$clog2(DEPTH)-1:0] rd_lag;
    logic signed [WIDTH-1:0]  rd_data;
    logic [$clog2(DEPTH):0]   count;

    circ_buffer #(.DEPTH(DEPTH), .WIDTH(WIDTH)) dut (
        .clk(clk), .rst_n(rst_n),
        .wr_data(wr_data), .wr_en(wr_en),
        .rd_lag(rd_lag), .rd_data(rd_data),
        .count(count)
    );

    int pass_cnt = 0, fail_cnt = 0;

    task automatic check(input string name, input int got, input int expected);
        if (got == expected) begin
            pass_cnt++;
            $display("[PASS] %s: got %0d", name, got);
        end else begin
            fail_cnt++;
            $display("[FAIL] %s: got %0d expected %0d", name, got, expected);
        end
    endtask

    initial begin
        $display("========================================");
        $display("  tb_circ_buffer — starting tests");
        $display("========================================");

        rst_n = 0; wr_en = 0; wr_data = 0; rd_lag = 0;
        @(posedge clk); #1;
        @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;

        // ── Test 1: Count starts at 0 ───────────────────────────────────
        $display("\n--- Test 1: Initial state ---");
        check("initial_count", int'(count), 0);

        // ── Test 2: Write 5 samples, check count ────────────────────────
        $display("\n--- Test 2: Write 5 samples ---");
        for (int i = 0; i < 5; i++) begin
            @(posedge clk); #1;
            wr_data = 16'(10 * (i + 1));  // 10, 20, 30, 40, 50
            wr_en = 1'b1;
        end
        @(posedge clk); #1;
        wr_en = 1'b0;

        check("count_after_5", int'(count), 5);

        // ── Test 3: Read back at various lags ───────────────────────────
        $display("\n--- Test 3: Lag reads ---");
        // Buffer contains: [10, 20, 30, 40, 50] (oldest→newest)
        // lag=0 → 50 (most recent), lag=1 → 40, lag=4 → 10
        rd_lag = 0;
        @(posedge clk); #1;  // combinational read
        check("lag0", int'($signed(rd_data)), 50);

        rd_lag = 1;
        @(posedge clk); #1;
        check("lag1", int'($signed(rd_data)), 40);

        rd_lag = 2;
        @(posedge clk); #1;
        check("lag2", int'($signed(rd_data)), 30);

        rd_lag = 3;
        @(posedge clk); #1;
        check("lag3", int'($signed(rd_data)), 20);

        rd_lag = 4;
        @(posedge clk); #1;
        check("lag4", int'($signed(rd_data)), 10);

        // ── Test 4: Wrap around ─────────────────────────────────────────
        $display("\n--- Test 4: Wrap around ---");
        // Write 5 more samples (60, 70, 80, 90, 100) → total 10, but DEPTH=8
        // Buffer wraps: positions 0-4 had [10,20,30,40,50], head=5
        // Write 60@5, 70@6, 80@7, 90@0(wrap), 100@1(wrap)
        // Final buffer memory: [90, 100, 30, 40, 50, 60, 70, 80]
        // head=2, most recent is at (2-1)%8=1 → 100
        for (int i = 0; i < 5; i++) begin
            @(posedge clk); #1;
            wr_data = 16'(60 + 10 * i);  // 60,70,80,90,100
            wr_en = 1'b1;
        end
        @(posedge clk); #1;
        wr_en = 1'b0;

        check("count_saturated", int'(count), DEPTH);

        rd_lag = 0;
        @(posedge clk); #1;
        check("wrap_lag0", int'($signed(rd_data)), 100);

        rd_lag = 1;
        @(posedge clk); #1;
        check("wrap_lag1", int'($signed(rd_data)), 90);

        rd_lag = 7;
        @(posedge clk); #1;
        check("wrap_lag7", int'($signed(rd_data)), 30);  // oldest in buffer

        // ── Test 5: Negative values ─────────────────────────────────────
        $display("\n--- Test 5: Negative values ---");
        @(posedge clk); #1;
        wr_data = -16'sd42;
        wr_en = 1'b1;
        @(posedge clk); #1;
        wr_en = 1'b0;

        rd_lag = 0;
        @(posedge clk); #1;
        check("neg_val", int'($signed(rd_data)), -42);

        $display("========================================");
        $display("  RESULTS: %0d PASSED, %0d FAILED", pass_cnt, fail_cnt);
        $display("========================================");
        if (fail_cnt == 0) $display("  *** ALL TESTS PASSED ***");
        $finish;
    end

endmodule
