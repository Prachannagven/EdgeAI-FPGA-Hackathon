// ============================================================================
// tb_mac_int8.sv — Testbench for mac_int8
// ============================================================================
// Tests:
//   1. Reset clears accumulator
//   2. Single multiply-accumulate step
//   3. Multi-step accumulation (dot product)
//   4. Corner cases: -128 × 127, -128 × -128, 0 × anything
//   5. Clear mid-accumulation
// ============================================================================

`timescale 1ns / 1ps

module tb_mac_int8;

    localparam int ACC_W = 20;
    localparam int CLK_PERIOD = 10;

    logic                       clk = 0;
    logic                       rst_n;
    logic                       clr;
    logic                       en;
    logic signed [7:0]          a;
    logic signed [7:0]          b;
    logic signed [ACC_W-1:0]    acc_out;

    // DUT
    mac_int8 #(.ACC_WIDTH(ACC_W)) dut (
        .clk     (clk),
        .rst_n   (rst_n),
        .clr     (clr),
        .en      (en),
        .a       (a),
        .b       (b),
        .acc_out (acc_out)
    );

    // Clock generation
    always #(CLK_PERIOD/2) clk = ~clk;

    // Test tracking
    int test_num = 0;
    int pass_count = 0;
    int fail_count = 0;

    task automatic check(input string name,
                         input logic signed [ACC_W-1:0] expected);
        @(posedge clk); // wait for result to register
        #1;             // small delta for output settle
        if (acc_out === expected) begin
            $display("[PASS] %s: acc_out = %0d (expected %0d)", name, acc_out, expected);
            pass_count++;
        end else begin
            $display("[FAIL] %s: acc_out = %0d (expected %0d)", name, acc_out, expected);
            fail_count++;
        end
        test_num++;
    endtask

    initial begin
        $display("========================================");
        $display("  tb_mac_int8 — starting tests");
        $display("========================================");

        // ── Initialise ───────────────────────────────────────────────────
        rst_n = 0; clr = 0; en = 0; a = 0; b = 0;
        @(posedge clk);
        @(posedge clk);
        rst_n = 1;
        @(posedge clk);

        // ── Test 1: Reset clears accumulator ─────────────────────────────
        // acc should already be 0 after reset
        #1;
        if (acc_out === 0) begin
            $display("[PASS] reset_clear: acc_out = 0");
            pass_count++;
        end else begin
            $display("[FAIL] reset_clear: acc_out = %0d (expected 0)", acc_out);
            fail_count++;
        end
        test_num++;

        // ── Test 2: Single MAC step: 10 × 20 = 200 ──────────────────────
        a = 8'sd10; b = 8'sd20; en = 1; clr = 0;
        @(posedge clk);  // MAC latches on this edge
        en = 0; a = 0; b = 0;
        @(posedge clk);  // result available
        #1;
        if (acc_out === 200) begin
            $display("[PASS] single_mac_10x20: acc_out = %0d", acc_out);
            pass_count++;
        end else begin
            $display("[FAIL] single_mac_10x20: acc_out = %0d (expected 200)", acc_out);
            fail_count++;
        end
        test_num++;

        // ── Test 3: Accumulate: previous 200 + 3 × 4 = 212 ──────────────
        a = 8'sd3; b = 8'sd4; en = 1;
        @(posedge clk);
        en = 0; a = 0; b = 0;
        @(posedge clk);
        #1;
        if (acc_out === 212) begin
            $display("[PASS] accum_200+12: acc_out = %0d", acc_out);
            pass_count++;
        end else begin
            $display("[FAIL] accum_200+12: acc_out = %0d (expected 212)", acc_out);
            fail_count++;
        end
        test_num++;

        // ── Test 4: Clear mid-accumulation ───────────────────────────────
        clr = 1;
        @(posedge clk);
        clr = 0;
        @(posedge clk);
        #1;
        if (acc_out === 0) begin
            $display("[PASS] clear_mid: acc_out = 0");
            pass_count++;
        end else begin
            $display("[FAIL] clear_mid: acc_out = %0d (expected 0)", acc_out);
            fail_count++;
        end
        test_num++;

        // ── Test 5: Negative × positive: -5 × 7 = -35 ──────────────────
        a = -8'sd5; b = 8'sd7; en = 1;
        @(posedge clk);
        en = 0; a = 0; b = 0;
        @(posedge clk);
        #1;
        if (acc_out === -35) begin
            $display("[PASS] neg_pos_-5x7: acc_out = %0d", acc_out);
            pass_count++;
        end else begin
            $display("[FAIL] neg_pos_-5x7: acc_out = %0d (expected -35)", acc_out);
            fail_count++;
        end
        test_num++;

        // ── Test 6: Clear and negative × negative: -10 × -10 = 100 ──────
        clr = 1;
        @(posedge clk);
        clr = 0;
        a = -8'sd10; b = -8'sd10; en = 1;
        @(posedge clk);
        en = 0; a = 0; b = 0;
        @(posedge clk);
        #1;
        if (acc_out === 100) begin
            $display("[PASS] neg_neg_-10x-10: acc_out = %0d", acc_out);
            pass_count++;
        end else begin
            $display("[FAIL] neg_neg_-10x-10: acc_out = %0d (expected 100)", acc_out);
            fail_count++;
        end
        test_num++;

        // ── Test 7: Corner: -128 × 127 = -16256 ─────────────────────────
        clr = 1;
        @(posedge clk);
        clr = 0;
        a = -8'sd128; b = 8'sd127; en = 1;
        @(posedge clk);
        en = 0; a = 0; b = 0;
        @(posedge clk);
        #1;
        if (acc_out === -16256) begin
            $display("[PASS] corner_-128x127: acc_out = %0d", acc_out);
            pass_count++;
        end else begin
            $display("[FAIL] corner_-128x127: acc_out = %0d (expected -16256)", acc_out);
            fail_count++;
        end
        test_num++;

        // ── Test 8: Corner: -128 × -128 = 16384 ─────────────────────────
        clr = 1;
        @(posedge clk);
        clr = 0;
        a = -8'sd128; b = -8'sd128; en = 1;
        @(posedge clk);
        en = 0; a = 0; b = 0;
        @(posedge clk);
        #1;
        if (acc_out === 16384) begin
            $display("[PASS] corner_-128x-128: acc_out = %0d", acc_out);
            pass_count++;
        end else begin
            $display("[FAIL] corner_-128x-128: acc_out = %0d (expected 16384)", acc_out);
            fail_count++;
        end
        test_num++;

        // ── Test 9: Zero × anything = no change ─────────────────────────
        clr = 1;
        @(posedge clk);
        clr = 0;
        a = 8'sd0; b = 8'sd127; en = 1;
        @(posedge clk);
        en = 0; a = 0; b = 0;
        @(posedge clk);
        #1;
        if (acc_out === 0) begin
            $display("[PASS] zero_x_127: acc_out = 0");
            pass_count++;
        end else begin
            $display("[FAIL] zero_x_127: acc_out = %0d (expected 0)", acc_out);
            fail_count++;
        end
        test_num++;

        // ── Test 10: Dot product [3,−2,5,−1] · [4,6,−3,7] ──────────────
        //             = 12 + (−12) + (−15) + (−7) = −22
        clr = 1;
        @(posedge clk);
        clr = 0;
        en = 1;

        a = 8'sd3;  b = 8'sd4;  @(posedge clk);
        a = -8'sd2; b = 8'sd6;  @(posedge clk);
        a = 8'sd5;  b = -8'sd3; @(posedge clk);
        a = -8'sd1; b = 8'sd7;  @(posedge clk);

        en = 0; a = 0; b = 0;
        @(posedge clk);
        #1;
        if (acc_out === -22) begin
            $display("[PASS] dot_product_4elem: acc_out = %0d", acc_out);
            pass_count++;
        end else begin
            $display("[FAIL] dot_product_4elem: acc_out = %0d (expected -22)", acc_out);
            fail_count++;
        end
        test_num++;

        // ── Test 11: en=0 does not change accumulator ────────────────────
        a = 8'sd100; b = 8'sd100; en = 0;
        @(posedge clk);
        @(posedge clk);
        #1;
        if (acc_out === -22) begin
            $display("[PASS] en_low_no_change: acc_out = %0d", acc_out);
            pass_count++;
        end else begin
            $display("[FAIL] en_low_no_change: acc_out = %0d (expected -22)", acc_out);
            fail_count++;
        end
        test_num++;

        // ── Summary ──────────────────────────────────────────────────────
        $display("========================================");
        $display("  RESULTS: %0d PASSED, %0d FAILED out of %0d",
                 pass_count, fail_count, test_num);
        $display("========================================");

        if (fail_count == 0)
            $display("  *** ALL TESTS PASSED ***");
        else
            $display("  *** SOME TESTS FAILED ***");

        $finish;
    end

endmodule
