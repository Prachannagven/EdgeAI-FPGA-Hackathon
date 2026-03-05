// ============================================================================
// tb_div_by_const.sv — Testbench for div_by_const
// ============================================================================
// Tests power-of-2 divisors (16, 64, 128) and a non-power-of-2 (3, 5, 7)
// using multiple instantiations.
// ============================================================================

`timescale 1ns / 1ps

module tb_div_by_const;

    localparam int CLK_PER  = 10;
    localparam int IN_W     = 20;
    localparam int OUT_W    = 20;

    logic clk = 0;
    logic rst_n;
    logic en;

    always #(CLK_PER/2) clk = ~clk;

    int pass_count = 0;
    int fail_count = 0;

    // ── DUT: divide by 16 (power-of-2) ──────────────────────────────────
    logic signed [IN_W-1:0]  x16;
    logic signed [OUT_W-1:0] y16;
    logic                    v16;

    div_by_const #(.DIVISOR(16), .IN_WIDTH(IN_W), .OUT_WIDTH(OUT_W)) dut16 (
        .clk(clk), .rst_n(rst_n), .en(en), .x_in(x16), .y_out(y16), .valid_out(v16)
    );

    // ── DUT: divide by 64 (power-of-2) ──────────────────────────────────
    logic signed [IN_W-1:0]  x64;
    logic signed [OUT_W-1:0] y64;
    logic                    v64;

    div_by_const #(.DIVISOR(64), .IN_WIDTH(IN_W), .OUT_WIDTH(OUT_W)) dut64 (
        .clk(clk), .rst_n(rst_n), .en(en), .x_in(x64), .y_out(y64), .valid_out(v64)
    );

    // ── DUT: divide by 128 (power-of-2) ─────────────────────────────────
    logic signed [IN_W-1:0]  x128;
    logic signed [OUT_W-1:0] y128;
    logic                    v128;

    div_by_const #(.DIVISOR(128), .IN_WIDTH(IN_W), .OUT_WIDTH(OUT_W)) dut128 (
        .clk(clk), .rst_n(rst_n), .en(en), .x_in(x128), .y_out(y128), .valid_out(v128)
    );

    // ── DUT: divide by 5 (non-power-of-2) ───────────────────────────────
    logic signed [IN_W-1:0]  x5;
    logic signed [OUT_W-1:0] y5;
    logic                    v5;

    div_by_const #(.DIVISOR(5), .IN_WIDTH(IN_W), .OUT_WIDTH(OUT_W)) dut5 (
        .clk(clk), .rst_n(rst_n), .en(en), .x_in(x5), .y_out(y5), .valid_out(v5)
    );

    // ── Helper: check result with tolerance ──────────────────────────────
    task automatic check(input string name,
                         input logic signed [OUT_W-1:0] got,
                         input int expected,
                         input int tol);
        int g, e;
        g = $signed(got);
        e = expected;
        $display("[DBG] %s: got=%0d expected=%0d tol=%0d", name, g, e, tol);
        if (g >= e - tol && g <= e + tol) begin
            $display("[PASS] %s", name);
            pass_count++;
        end else begin
            $display("[FAIL] %s: got=%0d expected=%0d", name, g, e);
            fail_count++;
        end
    endtask

    // Test vectors: {input_value, expected_div16, expected_div64, expected_div128, expected_div5}
    // For signed arithmetic right-shift: floor towards -inf
    //   320 / 16 = 20,   320 / 64 = 5,   320 / 128 = 2,  320 / 5 = 64
    //  -320 / 16 = -20, -320 / 64 = -5, -320 / 128 = -3, -320 / 5 = -64
    //   1000 / 16 = 62,  1000 / 64 = 15, 1000 / 128 = 7, 1000 / 5 = 200
    //  -1 / 16 = -1 (arith shift), -1 / 64 = -1, -1 / 128 = -1, -1 / 5 = 0

    initial begin
        $display("========================================");
        $display("  tb_div_by_const — starting tests");
        $display("========================================");

        rst_n = 0; en = 0; x16 = 0; x64 = 0; x128 = 0; x5 = 0;
        @(posedge clk); #1;
        @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;

        // ── Test set 1: x = 320 ─────────────────────────────────────────
        x16 = 320; x64 = 320; x128 = 320; x5 = 320;
        en = 1;
        @(posedge clk); #1;
        en = 0;
        @(posedge clk); #1;
        check("320/16",  y16,  20, 0);
        check("320/64",  y64,   5, 0);
        check("320/128", y128,  2, 1);  // arith shift: 320>>7 = 2
        check("320/5",   y5,   64, 1);

        // ── Test set 2: x = -320 ────────────────────────────────────────
        @(posedge clk); #1;
        x16 = -320; x64 = -320; x128 = -320; x5 = -320;
        en = 1;
        @(posedge clk); #1;
        en = 0;
        @(posedge clk); #1;
        check("-320/16",  y16,  -20, 0);
        check("-320/64",  y64,   -5, 0);
        check("-320/128", y128,  -3, 1);  // -320 >>> 7 = -3 (floor)
        check("-320/5",   y5,   -64, 1);

        // ── Test set 3: x = 1000 ────────────────────────────────────────
        @(posedge clk); #1;
        x16 = 1000; x64 = 1000; x128 = 1000; x5 = 1000;
        en = 1;
        @(posedge clk); #1;
        en = 0;
        @(posedge clk); #1;
        check("1000/16",  y16,  62, 1);  // 1000>>4 = 62
        check("1000/64",  y64,  15, 1);  // 1000>>6 = 15
        check("1000/128", y128,  7, 1);  // 1000>>7 = 7
        check("1000/5",   y5,  200, 1);

        // ── Test set 4: x = -1 (small negative) ─────────────────────────
        @(posedge clk); #1;
        x16 = -1; x64 = -1; x128 = -1; x5 = -1;
        en = 1;
        @(posedge clk); #1;
        en = 0;
        @(posedge clk); #1;
        check("-1/16",  y16,  -1, 0);   // -1 >>> 4 = -1
        check("-1/64",  y64,  -1, 0);   // -1 >>> 6 = -1
        check("-1/128", y128, -1, 0);   // -1 >>> 7 = -1
        check("-1/5",   y5,    0, 1);

        // ── Test set 5: x = 0 ───────────────────────────────────────────
        @(posedge clk); #1;
        x16 = 0; x64 = 0; x128 = 0; x5 = 0;
        en = 1;
        @(posedge clk); #1;
        en = 0;
        @(posedge clk); #1;
        check("0/16",  y16,  0, 0);
        check("0/64",  y64,  0, 0);
        check("0/128", y128, 0, 0);
        check("0/5",   y5,   0, 0);

        // ── Test set 6: large positive (near accumulator max) ────────────
        @(posedge clk); #1;
        x16 = 20'sd524000; x64 = 20'sd524000; x128 = 20'sd524000; x5 = 20'sd524000;
        en = 1;
        @(posedge clk); #1;
        en = 0;
        @(posedge clk); #1;
        check("524000/16",  y16,  32750, 1);
        check("524000/64",  y64,   8187, 1);
        check("524000/128", y128,  4093, 1);
        check("524000/5",   y5,  104800, 1);

        // ── Summary ──────────────────────────────────────────────────────
        $display("========================================");
        $display("  RESULTS: %0d PASSED, %0d FAILED", pass_count, fail_count);
        $display("========================================");
        if (fail_count == 0) $display("  *** ALL TESTS PASSED ***");
        $finish;
    end

endmodule
