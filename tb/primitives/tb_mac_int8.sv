// ============================================================================
// tb_mac_int8.sv — Testbench for mac_int8
// ============================================================================
// Tests:
//   1. Reset clears accumulator
//   2. Single multiply-accumulate step
//   3. Multi-step accumulation (dot product)
//   4. Corner cases: -128 × 127, -128 × -128, 0 × anything
//   5. Clear mid-accumulation
//
// Timing convention:
//   - Drive inputs with #1 after posedge (avoids same-delta race)
//   - Read outputs with #1 after posedge (lets registered output settle)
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

    // ── Helper: drive one MAC cycle and leave en=0 ───────────────────────
    task automatic mac_once(input logic signed [7:0] av,
                            input logic signed [7:0] bv);
        @(posedge clk); #1;
        a = av; b = bv; en = 1;
        $display("[DBG] T=%0t  drive a=%0d b=%0d en=1", $time, av, bv);
        @(posedge clk); #1;       // DUT latches av*bv on this edge
        en = 0; a = 0; b = 0;
    endtask

    // ── Helper: assert clr for one cycle ─────────────────────────────────
    task automatic do_clear();
        @(posedge clk); #1;
        clr = 1;
        @(posedge clk); #1;
        clr = 0;
    endtask

    // ── Helper: read acc after next posedge ──────────────────────────────
    task automatic check(input string name,
                         input logic signed [ACC_W-1:0] expected);
        @(posedge clk); #1;
        $display("[DBG] T=%0t  %s: acc_out=%0d expected=%0d", $time, name, acc_out, expected);
        if (acc_out === expected) begin
            $display("[PASS] %s: acc_out = %0d", name, acc_out);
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
        @(posedge clk); #1;
        @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;

        // ── Test 1: Reset clears accumulator ─────────────────────────────
        $display("[DBG] T=%0t  test1 reset_clear: acc_out=%0d", $time, acc_out);
        if (acc_out === 0) begin
            $display("[PASS] reset_clear: acc_out = 0");
            pass_count++;
        end else begin
            $display("[FAIL] reset_clear: acc_out = %0d (expected 0)", acc_out);
            fail_count++;
        end
        test_num++;

        // ── Test 2: Single MAC step: 10 × 20 = 200 ──────────────────────
        mac_once(8'sd10, 8'sd20);
        check("single_mac_10x20", 200);

        // ── Test 3: Accumulate: previous 200 + 3 × 4 = 212 ──────────────
        mac_once(8'sd3, 8'sd4);
        check("accum_200+12", 212);

        // ── Test 4: Clear mid-accumulation ───────────────────────────────
        do_clear();
        check("clear_mid", 0);

        // ── Test 5: Negative × positive: -5 × 7 = -35 ──────────────────
        mac_once(-8'sd5, 8'sd7);
        check("neg_pos_-5x7", -35);

        // ── Test 6: Clear and negative × negative: -10 × -10 = 100 ──────
        do_clear();
        mac_once(-8'sd10, -8'sd10);
        check("neg_neg_-10x-10", 100);

        // ── Test 7: Corner: -128 × 127 = -16256 ─────────────────────────
        do_clear();
        mac_once(-8'sd128, 8'sd127);
        check("corner_-128x127", -16256);

        // ── Test 8: Corner: -128 × -128 = 16384 ─────────────────────────
        do_clear();
        mac_once(-8'sd128, -8'sd128);
        check("corner_-128x-128", 16384);

        // ── Test 9: Zero × anything = no change ─────────────────────────
        do_clear();
        mac_once(8'sd0, 8'sd127);
        check("zero_x_127", 0);

        // ── Test 10: Dot product [3,−2,5,−1] · [4,6,−3,7] ──────────────
        //             = 12 + (−12) + (−15) + (−7) = −22
        do_clear();
        @(posedge clk); #1;
        en = 1;
        a = 8'sd3;  b = 8'sd4;
        $display("[DBG] T=%0t  dot[0] a=3 b=4", $time);
        @(posedge clk); #1;
        a = -8'sd2; b = 8'sd6;
        $display("[DBG] T=%0t  dot[1] a=-2 b=6  acc=%0d", $time, acc_out);
        @(posedge clk); #1;
        a = 8'sd5;  b = -8'sd3;
        $display("[DBG] T=%0t  dot[2] a=5 b=-3  acc=%0d", $time, acc_out);
        @(posedge clk); #1;
        a = -8'sd1; b = 8'sd7;
        $display("[DBG] T=%0t  dot[3] a=-1 b=7  acc=%0d", $time, acc_out);
        @(posedge clk); #1;
        en = 0; a = 0; b = 0;
        $display("[DBG] T=%0t  dot done  acc=%0d", $time, acc_out);
        check("dot_product_4elem", -22);

        // ── Test 11: en=0 does not change accumulator ────────────────────
        @(posedge clk); #1;
        a = 8'sd100; b = 8'sd100; en = 0;
        @(posedge clk); #1;
        @(posedge clk); #1;
        $display("[DBG] T=%0t  en_low: acc_out=%0d expected=-22", $time, acc_out);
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
