// ============================================================================
// tb_input_augment.sv — Testbench for input_augment (1-cycle latency)
// ============================================================================
`timescale 1ns / 1ps

module tb_input_augment;

    localparam int CLK_PER = 10;

    logic clk = 0;
    logic rst_n;
    logic signed [7:0] x_in;
    logic               x_valid;
    logic signed [7:0] ch0, ch1, ch2;
    logic               out_valid;

    input_augment dut (
        .clk(clk), .rst_n(rst_n),
        .x_in(x_in), .x_valid(x_valid),
        .ch0_out(ch0), .ch1_out(ch1), .ch2_out(ch2),
        .out_valid(out_valid)
    );

    always #(CLK_PER/2) clk = ~clk;

    int pass_cnt = 0, fail_cnt = 0;

    task automatic check(input string name,
                         input int got0, got1, got2,
                         input int exp0, exp1, exp2);
        if (got0 == exp0 && got1 == exp1 && got2 == exp2) begin
            $display("[PASS] %s: ch0=%0d ch1=%0d ch2=%0d", name, got0, got1, got2);
            pass_cnt++;
        end else begin
            $display("[FAIL] %s: got(%0d,%0d,%0d) exp(%0d,%0d,%0d)",
                     name, got0, got1, got2, exp0, exp1, exp2);
            fail_cnt++;
        end
    endtask

    // Feed value on one posedge, read registered output on the NEXT posedge
    task automatic feed_and_check(input logic signed [7:0] val,
                                  input string name,
                                  input int exp0, exp1, exp2);
        @(posedge clk); #1;
        x_in    = val;
        x_valid = 1'b1;
        @(posedge clk); #1;   // output registers latch here
        x_valid = 1'b0;
        check(name, int'($signed(ch0)), int'($signed(ch1)), int'($signed(ch2)),
              exp0, exp1, exp2);
    endtask

    initial begin
        $display("========================================");
        $display("  tb_input_augment — starting tests");
        $display("========================================");

        rst_n = 0; x_valid = 0; x_in = 0;
        @(posedge clk); #1;
        @(posedge clk); #1;
        rst_n = 1;

        // Test 1: First sample x=10 -> d1=0, d2=0
        feed_and_check(8'sd10, "first_sample", 10, 0, 0);

        // Test 2: x=15 -> d1=15-10=5, d2=5-0=5
        feed_and_check(8'sd15, "second_sample", 15, 5, 5);

        // Test 3: x=13 -> d1=13-15=-2, d2=-2-5=-7
        feed_and_check(8'sd13, "third_sample", 13, -2, -7);

        // Test 4: x=13 -> d1=0, d2=0-(-2)=2
        feed_and_check(8'sd13, "constant", 13, 0, 2);

        // Test 5: x=127 -> d1=127-13=114, d2=114-0=114
        feed_and_check(8'sd127, "large_pos", 127, 114, 114);

        // Test 6: x=-128 -> d1=-128-127=-255 clamp -128, d2=-128-114=-242 clamp -128
        feed_and_check(-8'sd128, "large_neg", -128, -128, -128);

        // Test 7: x=0 -> d1=0-(-128)=128 clamp 127, d2=127-(-128)=255 clamp 127
        feed_and_check(8'sd0, "recovery", 0, 127, 127);

        // Test 8: Skip a cycle with valid=0, state preserved
        @(posedge clk); #1;
        x_valid = 1'b0;
        x_in    = 8'sd50;  // ignored
        @(posedge clk); #1;
        // x_prev=0, d1_prev=127. x=5: d1=5, d2=5-127=-122
        feed_and_check(8'sd5, "after_idle", 5, 5, -122);

        $display("========================================");
        $display("  RESULTS: %0d PASSED, %0d FAILED", pass_cnt, fail_cnt);
        $display("========================================");
        if (fail_cnt == 0) $display("  *** ALL TESTS PASSED ***");
        $finish;
    end

endmodule
