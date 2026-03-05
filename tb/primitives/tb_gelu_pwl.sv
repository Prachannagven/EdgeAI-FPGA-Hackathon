// ============================================================================
// tb_gelu_pwl.sv — Testbench for piecewise-linear GELU
// ============================================================================
// Tests representative points from each segment and boundary conditions.
// Values are in Q3.4 fixed-point: real = int_val / 16.0
//
// Reference GELU values (from Python):
//   GELU(−4.0) ≈ −0.0001 → 0     (segment 0: x ≤ −3)
//   GELU(−2.0) ≈ −0.0454 → ~−1   (segment 1: −3 < x ≤ −1)
//   GELU(−0.5) ≈ −0.1543 → ~−2   (segment 2: −1 < x ≤ 1)
//   GELU(0.0)  =  0.0    →  0     (segment 2)
//   GELU(0.5)  ≈  0.3457 → ~6    (segment 2)
//   GELU(2.0)  ≈  1.9546 → ~31   (segment 3: 1 < x ≤ 3)
//   GELU(4.0)  ≈  4.0    → 64    (segment 4: x > 3)
// ============================================================================

`timescale 1ns / 1ps

module tb_gelu_pwl;

    localparam int CLK_PER = 10;

    logic              clk = 0;
    logic              rst_n;
    logic              en;
    logic signed [7:0] x_in;
    logic signed [7:0] y_out;
    logic              valid_out;

    gelu_pwl dut (
        .clk       (clk),
        .rst_n     (rst_n),
        .en        (en),
        .x_in      (x_in),
        .y_out     (y_out),
        .valid_out (valid_out)
    );

    always #(CLK_PER/2) clk = ~clk;

    int pass_count = 0;
    int fail_count = 0;

    // Check with tolerance (PWL approximation allows ±2 LSB)
    task automatic check(input string name,
                         input logic signed [7:0] expected,
                         input int tolerance);
        int y_ext, exp_ext;
        @(posedge clk); // wait for registered output
        #1;
        y_ext   = $signed(y_out);
        exp_ext = $signed(expected);
        $display("[DBG] %s: x_in=%0d y_out=%0d valid=%0b expected=%0d tol=%0d",
                 name, x_in, y_out, valid_out, expected, tolerance);
        if (valid_out !== 1'b1) begin
            $display("[FAIL] %s: valid_out not asserted", name);
            fail_count++;
        end else if (y_ext >= exp_ext - tolerance &&
                     y_ext <= exp_ext + tolerance) begin
            $display("[PASS] %s: y_out = %0d (expected ~%0d, tol ±%0d)",
                     name, y_out, expected, tolerance);
            pass_count++;
        end else begin
            $display("[FAIL] %s: y_out = %0d (expected ~%0d, tol ±%0d)",
                     name, y_out, expected, tolerance);
            fail_count++;
        end
    endtask

    initial begin
        $display("========================================");
        $display("  tb_gelu_pwl — starting tests");
        $display("========================================");

        rst_n = 0; en = 0; x_in = 0;
        @(posedge clk); #1; @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;

        // ── Segment 0: x ≤ −3.0 → y = 0 ────────────────────────────────
        // x = −4.0 → int = −64
        en = 1; x_in = -8'sd64;
        @(posedge clk);
        check("seg0_x=-4.0", 8'sd0, 1);

        // x = −8.0 → int = −128 (minimum)
        x_in = -8'sd128;
        @(posedge clk);
        check("seg0_x=-8.0", 8'sd0, 1);

        // ── Segment 1: −3.0 < x ≤ −1.0 → y ≈ 0.08x + 0.06 ─────────────
        // x = −2.0 → int = −32
        // expected ≈ 0.08*(−32) + 1 = −2.56 + 1 ≈ −2 (in Q3.4 int)
        x_in = -8'sd32;
        @(posedge clk);
        check("seg1_x=-2.0", -8'sd2, 2);

        // x = −1.5 → int = −24
        // expected ≈ 0.08*(−24) + 1 = −1.92 + 1 ≈ −1
        x_in = -8'sd24;
        @(posedge clk);
        check("seg1_x=-1.5", -8'sd1, 2);

        // ── Segment 2: −1.0 < x ≤ 1.0 → y ≈ 0.5x − 0.08 ──────────────
        // x = 0.0 → int = 0, expected ≈ −1
        x_in = 8'sd0;
        @(posedge clk);
        check("seg2_x=0.0", -8'sd1, 2);

        // x = 0.5 → int = 8, expected ≈ 0.5*8 − 1 = 3
        x_in = 8'sd8;
        @(posedge clk);
        check("seg2_x=0.5", 8'sd3, 2);

        // x = −0.5 → int = −8, expected ≈ 0.5*(−8) − 1 = −5
        x_in = -8'sd8;
        @(posedge clk);
        check("seg2_x=-0.5", -8'sd5, 2);

        // ── Segment 3: 1.0 < x ≤ 3.0 → y ≈ 0.92x − 0.06 ──────────────
        // x = 2.0 → int = 32, expected ≈ 118*32/128 − 1 = 29.5 − 1 ≈ 28
        x_in = 8'sd32;
        @(posedge clk);
        check("seg3_x=2.0", 8'sd28, 3);

        // x = 1.5 → int = 24, expected ≈ 118*24/128 − 1 = 22.125 − 1 ≈ 21
        x_in = 8'sd24;
        @(posedge clk);
        check("seg3_x=1.5", 8'sd21, 3);

        // ── Segment 4: x > 3.0 → y = x ─────────────────────────────────
        // x = 4.0 → int = 64, expected = 64
        x_in = 8'sd64;
        @(posedge clk);
        check("seg4_x=4.0", 8'sd64, 1);

        // x = 7.0 → int = 112, expected = 112
        x_in = 8'sd112;
        @(posedge clk);
        check("seg4_x=7.0", 8'sd112, 1);

        // ── Boundary: x = −3.0 (BP0) → should be segment 0 → y=0 ───────
        x_in = -8'sd48;
        @(posedge clk);
        check("boundary_x=-3.0", 8'sd0, 1);

        // ── Boundary: x = +3.0 (BP3) → should be segment 3 ──────────────
        x_in = 8'sd48;
        @(posedge clk);
        check("boundary_x=+3.0", 8'sd43, 3);

        en = 0;
        @(posedge clk);

        // Summary
        $display("========================================");
        $display("  RESULTS: %0d PASSED, %0d FAILED", pass_count, fail_count);
        $display("========================================");
        if (fail_count == 0) $display("  *** ALL TESTS PASSED ***");
        $finish;
    end

endmodule
