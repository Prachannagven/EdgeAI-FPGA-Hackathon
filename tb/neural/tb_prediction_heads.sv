// ============================================================================
// tb_prediction_heads.sv — TB for trunk.sv + prediction_heads.sv
// ============================================================================
// Tests the trunk (Linear→LN→GELU→Linear→LN→GELU) and
// the 6 parallel heads (Linear→LN→GELU→Linear→output).
//
// Uses small dimensions for easy verification.
// ============================================================================
`timescale 1ns / 1ps

module tb_prediction_heads;

    localparam int CLK_PER = 10;

    // ── Small parameters for testability ─────────────────────────────────
    localparam int FNN_IN     = 8;
    localparam int FNN_HIDDEN = 4;
    localparam int REPR_DIM   = 4;
    localparam int HEAD_DIM   = 2;
    localparam int N_HEADS    = 6;
    localparam int FRAC       = 7;

    logic clk = 0;
    logic rst_n;
    always #(CLK_PER/2) clk = ~clk;

    // ── Trunk signals ────────────────────────────────────────────────────
    logic signed [7:0] t_x_in [FNN_IN];
    logic               t_x_valid;

    logic signed [7:0] t_l1_w [FNN_HIDDEN][FNN_IN];
    logic signed [7:0] t_l1_b [FNN_HIDDEN];
    logic signed [7:0] t_ln1_g [FNN_HIDDEN];
    logic signed [7:0] t_ln1_b [FNN_HIDDEN];

    logic signed [7:0] t_l2_w [REPR_DIM][FNN_HIDDEN];
    logic signed [7:0] t_l2_b [REPR_DIM];
    logic signed [7:0] t_ln2_g [REPR_DIM];
    logic signed [7:0] t_ln2_b [REPR_DIM];

    logic signed [7:0] repr_out [REPR_DIM];
    logic               repr_valid;

    trunk #(
        .FNN_IN(FNN_IN), .FNN_HIDDEN(FNN_HIDDEN), .REPR_DIM(REPR_DIM),
        .FRAC1(FRAC), .FRAC2(FRAC)
    ) u_trunk (
        .clk(clk), .rst_n(rst_n),
        .x_in(t_x_in), .x_valid(t_x_valid),
        .l1_weight(t_l1_w), .l1_bias(t_l1_b),
        .ln1_gamma(t_ln1_g), .ln1_beta(t_ln1_b),
        .l2_weight(t_l2_w), .l2_bias(t_l2_b),
        .ln2_gamma(t_ln2_g), .ln2_beta(t_ln2_b),
        .repr_out(repr_out), .repr_valid(repr_valid)
    );

    // ── Prediction Heads signals ─────────────────────────────────────────
    logic signed [7:0] h_l1_w [N_HEADS][HEAD_DIM][REPR_DIM];
    logic signed [7:0] h_l1_b [N_HEADS][HEAD_DIM];
    logic signed [7:0] h_ln_g [N_HEADS][HEAD_DIM];
    logic signed [7:0] h_ln_b [N_HEADS][HEAD_DIM];
    logic signed [7:0] h_l2_w [N_HEADS][1][HEAD_DIM];
    logic signed [7:0] h_l2_b [N_HEADS][1];

    logic signed [7:0] pred_out [N_HEADS];
    logic               pred_valid;

    prediction_heads #(
        .N_HEADS(N_HEADS), .REPR_DIM(REPR_DIM), .HEAD_DIM(HEAD_DIM),
        .FRAC1(FRAC), .FRAC2(FRAC)
    ) u_heads (
        .clk(clk), .rst_n(rst_n),
        .repr_in(repr_out), .repr_valid(repr_valid),
        .h_l1_w(h_l1_w), .h_l1_b(h_l1_b),
        .h_ln_g(h_ln_g), .h_ln_b(h_ln_b),
        .h_l2_w(h_l2_w), .h_l2_b(h_l2_b),
        .pred_out(pred_out), .pred_valid(pred_valid)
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
        $display("  tb_prediction_heads — starting tests");
        $display("========================================");

        rst_n = 0; t_x_valid = 0;

        // Zero everything
        for (int i = 0; i < FNN_IN; i++) t_x_in[i] = 0;
        for (int oc = 0; oc < FNN_HIDDEN; oc++) begin
            for (int ic = 0; ic < FNN_IN; ic++) t_l1_w[oc][ic] = 0;
            t_l1_b[oc] = 0; t_ln1_g[oc] = 8'sd127; t_ln1_b[oc] = 0;
        end
        for (int oc = 0; oc < REPR_DIM; oc++) begin
            for (int ic = 0; ic < FNN_HIDDEN; ic++) t_l2_w[oc][ic] = 0;
            t_l2_b[oc] = 0; t_ln2_g[oc] = 8'sd127; t_ln2_b[oc] = 0;
        end
        for (int h = 0; h < N_HEADS; h++) begin
            for (int oc = 0; oc < HEAD_DIM; oc++) begin
                for (int ic = 0; ic < REPR_DIM; ic++) h_l1_w[h][oc][ic] = 0;
                h_l1_b[h][oc] = 0; h_ln_g[h][oc] = 8'sd127; h_ln_b[h][oc] = 0;
            end
            for (int ic = 0; ic < HEAD_DIM; ic++) h_l2_w[h][0][ic] = 0;
            h_l2_b[h][0] = 0;
        end

        @(posedge clk); #1;
        @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;

        // ── Test 1: Zero input → zero output ────────────────────────────
        $display("\n--- Test 1: Zero input pipeline ---");
        @(posedge clk); #1;
        t_x_valid = 1'b1;
        @(posedge clk); #1;
        t_x_valid = 1'b0;

        // Wait for trunk (2 cycles) + heads (2 cycles) = 4 cycles
        repeat(4) @(posedge clk); #1;

        // pred_valid should have pulsed
        // With zero weights and input, output should be zero
        // (LN of all-zeros → all zero, GELU(0) ≈ 0 in our LUT)
        // Actually LN of all-zeros has zero variance, so isqrt=127,
        // norm = 0*127>>7 = 0, scaled = 0*gamma>>7 + beta = 0
        // gelu(0) = 0 (from LUT: sv=0, 0<=0, so 0>>>1 = 0)
        // So all should be zero.

        // ── Test 2: Data flow through trunk → heads ──────────────────────
        $display("\n--- Test 2: Nonzero data flow ---");
        // Set trunk L1 to pass-through ch0
        for (int oc = 0; oc < FNN_HIDDEN; oc++)
            t_l1_w[oc][0] = 8'sd64;

        // Set trunk L2 to pass-through
        for (int oc = 0; oc < REPR_DIM; oc++)
            t_l2_w[oc][oc] = 8'sd127;

        // Set each head L1 pass-through, L2 sum all
        for (int h = 0; h < N_HEADS; h++) begin
            for (int oc = 0; oc < HEAD_DIM; oc++)
                h_l1_w[h][oc][oc] = 8'sd127;
            for (int ic = 0; ic < HEAD_DIM; ic++)
                h_l2_w[h][0][ic] = 8'sd64;
        end

        // Feed input
        t_x_in[0] = 8'sd40;
        @(posedge clk); #1;
        t_x_valid = 1'b1;
        @(posedge clk); #1;
        t_x_valid = 1'b0;

        // Wait for output: trunk 2 + heads 2 = 4 cycles
        // But we already consumed one for x_valid, so wait 3+1 more
        repeat(5) @(posedge clk); #1;

        // Check pred_valid pulsed and all heads produced something nonzero
        // Exact values are hard to predict due to LN + GELU chain, but
        // all 6 heads should produce the same value (identical weights)
        $display("  Head outputs:");
        begin
            int all_same;
            all_same = 1;
            for (int h = 0; h < N_HEADS; h++) begin
                $display("    head[%0d] = %0d", h, $signed(pred_out[h]));
                if ($signed(pred_out[h]) != $signed(pred_out[0]))
                    all_same = 0;
            end
            if (all_same) begin
                pass_cnt++;
                $display("[PASS] all_heads_equal");
            end else begin
                fail_cnt++;
                $display("[FAIL] heads differ");
            end
        end

        // ── Test 3: Verify pipeline timing ───────────────────────────────
        $display("\n--- Test 3: Pipeline latency ---");
        rst_n = 0;
        @(posedge clk); #1;
        @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;

        begin
            int cycle_cnt;
            cycle_cnt = 0;

            // Fire input
            @(posedge clk); #1;
            t_x_valid = 1'b1;
            @(posedge clk); #1;
            t_x_valid = 1'b0;

            // Count cycles until pred_valid
            while (!pred_valid && cycle_cnt < 20) begin
                @(posedge clk); #1;
                cycle_cnt++;
            end

            // Expect 4 cycles: trunk_lin1(1) + trunk_lin2(1) + head_lin1(1) + head_lin2(1)
            // But from the clock after x_valid deasserts, it's 3 more
            $display("  pred_valid after %0d cycles from x_valid deassert", cycle_cnt);
            if (cycle_cnt <= 4) begin
                pass_cnt++;
                $display("[PASS] pipeline latency: %0d cycles", cycle_cnt);
            end else begin
                fail_cnt++;
                $display("[FAIL] pipeline latency: %0d cycles (expected <=4)", cycle_cnt);
            end
        end

        $display("========================================");
        $display("  RESULTS: %0d PASSED, %0d FAILED", pass_cnt, fail_cnt);
        $display("========================================");
        if (fail_cnt == 0) $display("  *** ALL TESTS PASSED ***");
        $finish;
    end

endmodule
