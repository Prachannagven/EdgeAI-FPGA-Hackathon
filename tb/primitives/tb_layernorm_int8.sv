// ============================================================================
// tb_layernorm_int8.sv — Testbench for layernorm_int8
// ============================================================================
// Tests:
//   1. Constant input vector → output depends only on beta (var=0)
//   2. Simple known vector with gamma=127 (≈1.0), beta=0 → pure normalisation
//   3. Vector with non-trivial gamma/beta
// ============================================================================

`timescale 1ns / 1ps

module tb_layernorm_int8;

    localparam int VEC = 4;          // small for tractable hand-calculation
    localparam int CLK_PER = 10;

    logic clk = 0;
    logic rst_n;

    logic signed [7:0] x_in;
    logic               x_valid;

    logic signed [7:0] gamma_w [VEC];
    logic signed [7:0] beta_w  [VEC];

    logic signed [7:0] y_out;
    logic               y_valid;

    layernorm_int8 #(.VEC_LEN(VEC)) dut (
        .clk     (clk),
        .rst_n   (rst_n),
        .x_in    (x_in),
        .x_valid (x_valid),
        .gamma   (gamma_w),
        .beta    (beta_w),
        .y_out   (y_out),
        .y_valid (y_valid)
    );

    always #(CLK_PER/2) clk = ~clk;

    int pass_count = 0;
    int fail_count = 0;

    // ── Helper: stream a vector in ───────────────────────────────────────
    task automatic stream_in(input logic signed [7:0] vec [VEC]);
        for (int i = 0; i < VEC; i++) begin
            @(posedge clk); #1;
            x_in    = vec[i];
            x_valid = 1'b1;
            $display("[DBG] T=%0t stream_in[%0d] = %0d", $time, i, vec[i]);
        end
        @(posedge clk); #1;
        x_valid = 1'b0;
        x_in    = 8'sd0;
    endtask

    // ── Helper: collect output vector ────────────────────────────────────
    task automatic collect_out(output logic signed [7:0] result [VEC],
                               input int timeout_cycles);
        int idx;
        int countdown;
        idx = 0;
        countdown = timeout_cycles;
        while (idx < VEC && countdown > 0) begin
            @(posedge clk); #1;
            countdown--;
            if (y_valid) begin
                result[idx] = y_out;
                $display("[DBG] T=%0t y_out[%0d] = %0d", $time, idx, y_out);
                idx++;
            end
        end
        if (idx < VEC) begin
            $display("[FAIL] Timeout: only got %0d/%0d outputs", idx, VEC);
            fail_count++;
        end
    endtask

    // ── Helper: check result vector with tolerance ───────────────────────
    task automatic check_vec(input string name,
                             input logic signed [7:0] got [VEC],
                             input int expected [VEC],
                             input int tol);
        int g, e;
        int all_pass;
        all_pass = 1;
        for (int i = 0; i < VEC; i++) begin
            g = $signed(got[i]);
            e = expected[i];
            $display("[DBG] %s[%0d]: got=%0d expected=%0d tol=%0d", name, i, g, e, tol);
            if (g < e - tol || g > e + tol) begin
                $display("[FAIL] %s[%0d]: got=%0d expected=%0d", name, i, g, e);
                all_pass = 0;
            end
        end
        if (all_pass) begin
            $display("[PASS] %s", name);
            pass_count++;
        end else begin
            fail_count++;
        end
    endtask

    // Test data
    logic signed [7:0] test_vec [VEC];
    logic signed [7:0] out_vec  [VEC];
    int                expected [VEC];

    initial begin
        $display("========================================");
        $display("  tb_layernorm_int8 — starting tests");
        $display("========================================");

        rst_n   = 0; x_valid = 0; x_in = 0;
        for (int i = 0; i < VEC; i++) begin
            gamma_w[i] = 8'sd127;  // ≈ 1.0 in Q0.7
            beta_w[i]  = 8'sd0;
        end

        @(posedge clk); #1;
        @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;

        // ── Test 1: Constant input [10, 10, 10, 10] ─────────────────────
        // mean = 10, c = [0,0,0,0], var = 0
        // isqrt_lut[0] = 127 (maps to var=0 → 1/sqrt(1))
        // normalised = 0 * 127 >> 7 = 0 for all
        // y = 0 * gamma + beta = 0 + 0 = 0
        $display("\n--- Test 1: constant input ---");
        test_vec[0] = 10; test_vec[1] = 10; test_vec[2] = 10; test_vec[3] = 10;
        expected[0] = 0; expected[1] = 0; expected[2] = 0; expected[3] = 0;

        stream_in(test_vec);
        collect_out(out_vec, 50);
        check_vec("const_input", out_vec, expected, 2);

        // Wait for S_DONE to reset
        repeat(5) @(posedge clk); #1;

        // ── Test 2: Simple spread [0, 4, 8, 12] ─────────────────────────
        // mean = (0+4+8+12)/4 = 6
        // c = [-6, -2, 2, 6]
        // var = (36+4+4+36)/4 = 20
        // isqrt_lut[20] = 27 (Q0.7 ≈ 0.211)
        // n[i] = c[i] * 27 >> 7
        //   n[0] = -6*27/128 = -162/128 ≈ -1
        //   n[1] = -2*27/128 = -54/128  ≈  0
        //   n[2] =  2*27/128 =  54/128  ≈  0
        //   n[3] =  6*27/128 = 162/128  ≈  1
        // y = n * 127 >> 7 + 0.  127/128 ≈ 1.0, so y ≈ n
        $display("\n--- Test 2: spread [0,4,8,12] ---");
        test_vec[0] = 0; test_vec[1] = 4; test_vec[2] = 8; test_vec[3] = 12;
        expected[0] = -1; expected[1] = 0; expected[2] = 0; expected[3] = 1;

        stream_in(test_vec);
        collect_out(out_vec, 50);
        check_vec("spread_0_4_8_12", out_vec, expected, 3);

        repeat(5) @(posedge clk); #1;

        // ── Test 3: With beta offset ─────────────────────────────────────
        // Same input [0,4,8,12] but beta = [10,10,10,10]
        $display("\n--- Test 3: with beta=10 ---");
        for (int i = 0; i < VEC; i++) beta_w[i] = 8'sd10;

        test_vec[0] = 0; test_vec[1] = 4; test_vec[2] = 8; test_vec[3] = 12;
        // y ≈ n + 10
        expected[0] = 9; expected[1] = 10; expected[2] = 10; expected[3] = 11;

        stream_in(test_vec);
        collect_out(out_vec, 50);
        check_vec("with_beta_10", out_vec, expected, 3);

        repeat(5) @(posedge clk); #1;

        // ── Test 4: Negative values [-20, -10, 10, 20] ──────────────────
        // mean = 0, c = [-20, -10, 10, 20]
        // var = (400+100+100+400)/4 = 250 → clamp to 127
        // isqrt_lut[127] = 11 (Q0.7 ≈ 0.086)
        // n[i] = c[i] * 11 >> 7
        //   n[0] = -220/128 ≈ -1
        //   n[1] = -110/128 ≈ 0 (close to -1)
        //   n[2] =  110/128 ≈ 0 (close to 1)
        //   n[3] =  220/128 ≈ 1
        // y = n*127>>7 + 10 ≈ n + 10
        $display("\n--- Test 4: negative values ---");
        for (int i = 0; i < VEC; i++) beta_w[i] = 8'sd0;
        test_vec[0] = -20; test_vec[1] = -10; test_vec[2] = 10; test_vec[3] = 20;
        expected[0] = -1; expected[1] = 0; expected[2] = 0; expected[3] = 1;

        stream_in(test_vec);
        collect_out(out_vec, 50);
        check_vec("neg_values", out_vec, expected, 3);

        // ── Summary ──────────────────────────────────────────────────────
        $display("========================================");
        $display("  RESULTS: %0d PASSED, %0d FAILED", pass_count, fail_count);
        $display("========================================");
        if (fail_count == 0) $display("  *** ALL TESTS PASSED ***");
        $finish;
    end

endmodule
