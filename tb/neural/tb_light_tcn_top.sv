// ============================================================================
// tb_light_tcn_top.sv — End-to-End Smoke Test for light_tcn_top
// ============================================================================
// Verifies the full neural inference pipeline:
//   input_augment → backbone → pool → fusion → trunk → heads
//
// Uses small SEQ_LEN and simple weights to make simulation tractable.
// ============================================================================
`timescale 1ns / 1ps

module tb_light_tcn_top;

    localparam int CLK_PER = 10;
    localparam int SEQ  = 10;  // short sequence
    localparam int H    = 16;
    localparam int K    = 3;
    localparam int REPR = 64;
    localparam int FNNH = 128;
    localparam int NAUG = 42;
    localparam int NHEAD = 6;
    localparam int HDIM = 16;
    localparam int POOL_DIM = H * 8;  // 128
    localparam int FNN_IN   = POOL_DIM + 2 + NAUG;  // 172

    logic clk = 0;
    logic rst_n;
    always #(CLK_PER/2) clk = ~clk;

    logic signed [7:0] x_in;
    logic               x_valid;
    logic signed [7:0] aug_feats [NAUG];

    // Backbone weights
    logic signed [7:0] b0_c1w [H][3][K],    b0_c1b [H];
    logic signed [7:0] b0_c2w [H][H][K],    b0_c2b [H];
    logic signed [7:0] b0_sw  [H][3],       b0_sb  [H];
    logic signed [7:0] b0_n1g [H], b0_n1b [H], b0_n2g [H], b0_n2b [H];

    logic signed [7:0] b1_c1w [H][H][K],    b1_c1b [H];
    logic signed [7:0] b1_c2w [H][H][K],    b1_c2b [H];
    logic signed [7:0] b1_sw  [H][H],       b1_sb  [H];
    logic signed [7:0] b1_n1g [H], b1_n1b [H], b1_n2g [H], b1_n2b [H];

    logic signed [7:0] b2_c1w [H][H][K],    b2_c1b [H];
    logic signed [7:0] b2_c2w [H][H][K],    b2_c2b [H];
    logic signed [7:0] b2_sw  [H][H],       b2_sb  [H];
    logic signed [7:0] b2_n1g [H], b2_n1b [H], b2_n2g [H], b2_n2b [H];

    // Trunk weights
    logic signed [7:0] trunk_l1_w [FNNH][FNN_IN];
    logic signed [7:0] trunk_l1_b [FNNH];
    logic signed [7:0] trunk_ln1_g [FNNH];
    logic signed [7:0] trunk_ln1_b [FNNH];
    logic signed [7:0] trunk_l2_w [REPR][FNNH];
    logic signed [7:0] trunk_l2_b [REPR];
    logic signed [7:0] trunk_ln2_g [REPR];
    logic signed [7:0] trunk_ln2_b [REPR];

    // Head weights
    logic signed [7:0] h_l1_w [NHEAD][HDIM][REPR];
    logic signed [7:0] h_l1_b [NHEAD][HDIM];
    logic signed [7:0] h_ln_g [NHEAD][HDIM];
    logic signed [7:0] h_ln_b [NHEAD][HDIM];
    logic signed [7:0] h_l2_w [NHEAD][1][HDIM];
    logic signed [7:0] h_l2_b [NHEAD][1];

    logic signed [7:0] pred_out [NHEAD];
    logic signed [7:0] repr_out [REPR];
    logic               inference_done;

    light_tcn_top #(
        .SEQ_LEN(SEQ), .HIDDEN(H), .K(K), .REPR_DIM(REPR),
        .FNN_HIDDEN(FNNH), .N_AUG(NAUG), .N_HEADS(NHEAD), .HEAD_DIM(HDIM)
    ) dut (
        .clk(clk), .rst_n(rst_n),
        .x_in(x_in), .x_valid(x_valid),
        .aug_feats(aug_feats),
        .b0_conv1_w(b0_c1w), .b0_conv1_b(b0_c1b),
        .b0_conv2_w(b0_c2w), .b0_conv2_b(b0_c2b),
        .b0_skip_w(b0_sw), .b0_skip_b(b0_sb),
        .b0_n1_g(b0_n1g), .b0_n1_b(b0_n1b),
        .b0_n2_g(b0_n2g), .b0_n2_b(b0_n2b),
        .b1_conv1_w(b1_c1w), .b1_conv1_b(b1_c1b),
        .b1_conv2_w(b1_c2w), .b1_conv2_b(b1_c2b),
        .b1_skip_w(b1_sw), .b1_skip_b(b1_sb),
        .b1_n1_g(b1_n1g), .b1_n1_b(b1_n1b),
        .b1_n2_g(b1_n2g), .b1_n2_b(b1_n2b),
        .b2_conv1_w(b2_c1w), .b2_conv1_b(b2_c1b),
        .b2_conv2_w(b2_c2w), .b2_conv2_b(b2_c2b),
        .b2_skip_w(b2_sw), .b2_skip_b(b2_sb),
        .b2_n1_g(b2_n1g), .b2_n1_b(b2_n1b),
        .b2_n2_g(b2_n2g), .b2_n2_b(b2_n2b),
        .trunk_l1_w(trunk_l1_w), .trunk_l1_b(trunk_l1_b),
        .trunk_ln1_g(trunk_ln1_g), .trunk_ln1_b(trunk_ln1_b),
        .trunk_l2_w(trunk_l2_w), .trunk_l2_b(trunk_l2_b),
        .trunk_ln2_g(trunk_ln2_g), .trunk_ln2_b(trunk_ln2_b),
        .head_l1_w(h_l1_w), .head_l1_b(h_l1_b),
        .head_ln_g(h_ln_g), .head_ln_b(h_ln_b),
        .head_l2_w(h_l2_w), .head_l2_b(h_l2_b),
        .pred_out(pred_out), .repr_out(repr_out),
        .inference_done(inference_done),
        .clear_window(1'b0)
    );

    int pass_cnt = 0, fail_cnt = 0;

    // ── Init all weights to simple values ────────────────────────────────
    task automatic init_weights();
        // Zero everything first
        for (int oc = 0; oc < H; oc++) begin
            for (int ic = 0; ic < 3; ic++)
                for (int ki = 0; ki < K; ki++)
                    b0_c1w[oc][ic][ki] = 0;
            for (int ic = 0; ic < H; ic++)
                for (int ki = 0; ki < K; ki++) begin
                    b0_c2w[oc][ic][ki] = 0;
                    b1_c1w[oc][ic][ki] = 0; b1_c2w[oc][ic][ki] = 0;
                    b2_c1w[oc][ic][ki] = 0; b2_c2w[oc][ic][ki] = 0;
                end
            for (int ic = 0; ic < 3; ic++) b0_sw[oc][ic] = 0;
            for (int ic = 0; ic < H; ic++) begin
                b1_sw[oc][ic] = 0; b2_sw[oc][ic] = 0;
            end
            b0_c1b[oc]=0; b0_c2b[oc]=0; b0_sb[oc]=0;
            b1_c1b[oc]=0; b1_c2b[oc]=0; b1_sb[oc]=0;
            b2_c1b[oc]=0; b2_c2b[oc]=0; b2_sb[oc]=0;
            // gamma=127, beta=0
            b0_n1g[oc]=8'sd127; b0_n1b[oc]=0; b0_n2g[oc]=8'sd127; b0_n2b[oc]=0;
            b1_n1g[oc]=8'sd127; b1_n1b[oc]=0; b1_n2g[oc]=8'sd127; b1_n2b[oc]=0;
            b2_n1g[oc]=8'sd127; b2_n1b[oc]=0; b2_n2g[oc]=8'sd127; b2_n2b[oc]=0;
        end

        // Backbone: pass ch0 through all blocks
        for (int oc = 0; oc < H; oc++) begin
            b0_c1w[oc][0][0] = 8'sd1; b0_c2w[oc][oc][0] = 8'sd1; b0_sw[oc][0] = 8'sd1;
            b1_c1w[oc][oc][0] = 8'sd1; b1_c2w[oc][oc][0] = 8'sd1; b1_sw[oc][oc] = 8'sd1;
            b2_c1w[oc][oc][0] = 8'sd1; b2_c2w[oc][oc][0] = 8'sd1; b2_sw[oc][oc] = 8'sd1;
        end

        // Trunk: zero weights (will produce zero repr, then zero pred)
        for (int oc = 0; oc < FNNH; oc++) begin
            for (int ic = 0; ic < FNN_IN; ic++) trunk_l1_w[oc][ic] = 0;
            trunk_l1_b[oc] = 0; trunk_ln1_g[oc] = 8'sd127; trunk_ln1_b[oc] = 0;
        end
        for (int oc = 0; oc < REPR; oc++) begin
            for (int ic = 0; ic < FNNH; ic++) trunk_l2_w[oc][ic] = 0;
            trunk_l2_b[oc] = 0; trunk_ln2_g[oc] = 8'sd127; trunk_ln2_b[oc] = 0;
        end

        // Heads: zero weights
        for (int h = 0; h < NHEAD; h++) begin
            for (int oc = 0; oc < HDIM; oc++) begin
                for (int ic = 0; ic < REPR; ic++) h_l1_w[h][oc][ic] = 0;
                h_l1_b[h][oc] = 0; h_ln_g[h][oc] = 8'sd127; h_ln_b[h][oc] = 0;
            end
            for (int ic = 0; ic < HDIM; ic++) h_l2_w[h][0][ic] = 0;
            h_l2_b[h][0] = 0;
        end

        // Aug feats: zero
        for (int i = 0; i < NAUG; i++) aug_feats[i] = 0;
    endtask

    initial begin
        $display("========================================");
        $display("  tb_light_tcn_top — E2E smoke test");
        $display("========================================");

        rst_n = 0; x_valid = 0; x_in = 0;
        init_weights();

        @(posedge clk); #1;
        @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;

        // ── Test 1: Feed SEQ_LEN samples, verify inference_done ──────────
        $display("\n--- Test 1: Full inference pipeline ---");
        begin
            int got_done;
            got_done = 0;

            fork
                // Feed samples
                begin
                    for (int t = 0; t < SEQ; t++) begin
                        @(posedge clk); #1;
                        x_in = 8'(t + 1);
                        x_valid = 1'b1;
                    end
                    @(posedge clk); #1;
                    x_valid = 1'b0;
                end
                // Watch for inference_done
                begin
                    for (int cyc = 0; cyc < 100; cyc++) begin
                        @(posedge clk); #1;
                        if (inference_done) begin
                            got_done = 1;
                            $display("  inference_done at cycle %0d", cyc);
                        end
                    end
                end
            join

            if (got_done) begin
                pass_cnt++;
                $display("[PASS] inference_done asserted");
            end else begin
                fail_cnt++;
                $display("[FAIL] inference_done never asserted");
            end
        end

        // ── Test 2: All 6 predictions available ──────────────────────────
        $display("\n--- Test 2: All heads produced output ---");
        begin
            int heads_ok;
            heads_ok = 1;
            $display("  Predictions:");
            for (int h = 0; h < NHEAD; h++)
                $display("    pred[%0d] = %0d", h, $signed(pred_out[h]));
            // With zero trunk/head weights, all preds should be 0
            for (int h = 0; h < NHEAD; h++)
                if ($signed(pred_out[h]) != 0) heads_ok = 0;
            if (heads_ok) begin
                pass_cnt++;
                $display("[PASS] zero-weight preds all zero");
            end else begin
                fail_cnt++;
                $display("[FAIL] expected zero predictions");
            end
        end

        // ── Test 3: Repr output available ────────────────────────────────
        $display("\n--- Test 3: Repr output ---");
        begin
            int repr_ok;
            repr_ok = 1;
            for (int i = 0; i < REPR; i++)
                if ($signed(repr_out[i]) != 0) repr_ok = 0;
            if (repr_ok) begin
                pass_cnt++;
                $display("[PASS] zero-weight repr all zero");
            end else begin
                fail_cnt++;
                $display("[FAIL] expected zero repr");
            end
        end

        $display("========================================");
        $display("  RESULTS: %0d PASSED, %0d FAILED", pass_cnt, fail_cnt);
        $display("========================================");
        if (fail_cnt == 0) $display("  *** ALL TESTS PASSED ***");
        $finish;
    end

endmodule
