// ============================================================================
// tb_tcn_block.sv — Testbench for tcn_block
// ============================================================================
// Tests the full residual block: conv1→LN→GELU→conv2→LN→GELU + skip
// Uses small IN_CH=2, OUT_CH=4 with known weights to verify data flow.
// ============================================================================
`timescale 1ns / 1ps

module tb_tcn_block;

    localparam int CLK_PER = 10;
    localparam int IC = 2, OC = 4, K = 3, DIL = 1;
    localparam int FB1 = 0, FB2 = 0, FBS = 0;

    logic clk = 0;
    logic rst_n;
    always #(CLK_PER/2) clk = ~clk;

    logic signed [7:0] x_in [IC];
    logic               x_valid;

    logic signed [7:0] conv1_w [OC][IC][K];
    logic signed [7:0] conv1_b [OC];
    logic signed [7:0] conv2_w [OC][OC][K];
    logic signed [7:0] conv2_b [OC];
    logic signed [7:0] skip_w  [OC][IC];
    logic signed [7:0] skip_b  [OC];
    logic signed [7:0] n1_gamma [OC];
    logic signed [7:0] n1_beta  [OC];
    logic signed [7:0] n2_gamma [OC];
    logic signed [7:0] n2_beta  [OC];

    logic signed [7:0] y_out [OC];
    logic               y_valid;

    tcn_block #(
        .IN_CH(IC), .OUT_CH(OC), .K(K), .DIL(DIL),
        .FRAC_BITS1(FB1), .FRAC_BITS2(FB2), .FRAC_SKIP(FBS)
    ) dut (
        .clk(clk), .rst_n(rst_n),
        .x_in(x_in), .x_valid(x_valid),
        .conv1_weight(conv1_w), .conv1_bias(conv1_b),
        .conv2_weight(conv2_w), .conv2_bias(conv2_b),
        .skip_weight(skip_w), .skip_bias(skip_b),
        .norm1_gamma(n1_gamma), .norm1_beta(n1_beta),
        .norm2_gamma(n2_gamma), .norm2_beta(n2_beta),
        .y_out(y_out), .y_valid(y_valid)
    );

    int pass_cnt = 0, fail_cnt = 0;

    initial begin
        $display("========================================");
        $display("  tb_tcn_block — starting tests");
        $display("========================================");

        rst_n = 0; x_valid = 0;
        for (int i = 0; i < IC; i++) x_in[i] = 0;

        // Zero all weights first
        for (int oc = 0; oc < OC; oc++) begin
            for (int ic = 0; ic < IC; ic++)
                for (int ki = 0; ki < K; ki++)
                    conv1_w[oc][ic][ki] = 8'sd0;
            for (int ic = 0; ic < OC; ic++)
                for (int ki = 0; ki < K; ki++)
                    conv2_w[oc][ic][ki] = 8'sd0;
            conv1_b[oc] = 8'sd0;
            conv2_b[oc] = 8'sd0;
            for (int ic = 0; ic < IC; ic++)
                skip_w[oc][ic] = 8'sd0;
            skip_b[oc] = 8'sd0;
            // gamma=127 ≈ 1.0 in Q0.7, beta=0
            n1_gamma[oc] = 8'sd127;
            n1_beta[oc]  = 8'sd0;
            n2_gamma[oc] = 8'sd127;
            n2_beta[oc]  = 8'sd0;
        end

        // Conv1: each output channel just passes through input channel 0 (tap 0 only)
        // w[oc][0][0] = 1 for all oc
        for (int oc = 0; oc < OC; oc++)
            conv1_w[oc][0][0] = 8'sd1;

        // Conv2: identity-like, w[oc][oc][0] = 1
        for (int oc = 0; oc < OC; oc++)
            conv2_w[oc][oc][0] = 8'sd1;

        // Skip: w[oc][0] = 1 for all oc (project ch0 to all output channels)
        for (int oc = 0; oc < OC; oc++)
            skip_w[oc][0] = 8'sd1;

        @(posedge clk); #1;
        @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;

        // ── Test 1: Feed a simple constant and check output appears ──────
        $display("\n--- Test 1: Smoke test — data flows through ---");
        // Feed 5 timesteps with x=[10, 5]
        for (int t = 0; t < 5; t++) begin
            @(posedge clk); #1;
            x_in[0] = 8'sd10;
            x_in[1] = 8'sd5;
            x_valid  = 1'b1;
        end
        @(posedge clk); #1;
        x_valid = 1'b0;

        // Wait for output valid — should appear after pipeline delay
        // conv1 = 1 cyc, conv2 = 1 cyc, residual add = 1 cyc = 3 total
        repeat (5) @(posedge clk); #1;

        // ── Test 2: Check that y_valid was asserted ──────────────────────
        // We'll re-run and count valids
        $display("\n--- Test 2: Count valid outputs ---");
        rst_n = 0;
        @(posedge clk); #1;
        @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;

        begin
            int valid_count;
            valid_count = 0;

            // Feed 8 timesteps
            fork
                begin
                    for (int t = 0; t < 8; t++) begin
                        @(posedge clk); #1;
                        x_in[0] = 8'(t + 1);
                        x_in[1] = 8'sd0;
                        x_valid  = 1'b1;
                    end
                    @(posedge clk); #1;
                    x_valid = 1'b0;
                end
                begin
                    // Count valids over 20 cycles
                    for (int cyc = 0; cyc < 20; cyc++) begin
                        @(posedge clk); #1;
                        if (y_valid) begin
                            valid_count++;
                            $display("[DBG] t=%0d y_valid: oc0=%0d oc1=%0d oc2=%0d oc3=%0d",
                                     cyc, $signed(y_out[0]), $signed(y_out[1]),
                                     $signed(y_out[2]), $signed(y_out[3]));
                        end
                    end
                end
            join

            // Expect 8 valid outputs (one per input timestep, after pipeline delay)
            if (valid_count == 8) begin
                $display("[PASS] valid_count: got %0d expected 8", valid_count);
                pass_cnt++;
            end else begin
                $display("[FAIL] valid_count: got %0d expected 8", valid_count);
                fail_cnt++;
            end
        end

        // ── Test 3: Zero input → output should be zero (or near-zero) ────
        $display("\n--- Test 3: Zero input ---");
        rst_n = 0;
        @(posedge clk); #1;
        @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;

        // Feed 5 zeros, collect last output
        for (int t = 0; t < 5; t++) begin
            @(posedge clk); #1;
            x_in[0] = 8'sd0;
            x_in[1] = 8'sd0;
            x_valid  = 1'b1;
        end
        @(posedge clk); #1;
        x_valid = 1'b0;
        // Wait for pipeline
        repeat (5) begin
            @(posedge clk); #1;
            if (y_valid) begin
                int max_abs;
                max_abs = 0;
                for (int i = 0; i < OC; i++)
                    if ($signed(y_out[i]) > max_abs || -$signed(y_out[i]) > max_abs)
                        max_abs = ($signed(y_out[i]) >= 0) ? $signed(y_out[i]) : -$signed(y_out[i]);
                // With zero input and zero biases, output should be near zero
                if (max_abs <= 2) begin
                    $display("[PASS] zero_input: max_abs=%0d (<=2)", max_abs);
                    pass_cnt++;
                end else begin
                    $display("[FAIL] zero_input: max_abs=%0d (expected <=2)", max_abs);
                    fail_cnt++;
                end
            end
        end

        $display("========================================");
        $display("  RESULTS: %0d PASSED, %0d FAILED", pass_cnt, fail_cnt);
        $display("========================================");
        if (fail_cnt == 0) $display("  *** ALL TESTS PASSED ***");
        $finish;
    end

endmodule
