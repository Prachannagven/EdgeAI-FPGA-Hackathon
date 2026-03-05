// ============================================================================
// tb_tcn_backbone.sv — Testbench for tcn_backbone
// ============================================================================
// Smoke test: feed timesteps through the 3-block backbone,
// verify correct number of valid outputs and data flow.
// ============================================================================
`timescale 1ns / 1ps

module tb_tcn_backbone;

    localparam int CLK_PER = 10;
    localparam int IC = 3, H = 16, K = 3;

    logic clk = 0;
    logic rst_n;
    always #(CLK_PER/2) clk = ~clk;

    logic signed [7:0] x_in [IC];
    logic               x_valid;

    // Block 0 weights
    logic signed [7:0] b0_c1w [H][IC][K], b0_c1b [H];
    logic signed [7:0] b0_c2w [H][H][K],  b0_c2b [H];
    logic signed [7:0] b0_sw  [H][IC],    b0_sb  [H];
    logic signed [7:0] b0_n1g [H], b0_n1b [H], b0_n2g [H], b0_n2b [H];

    // Block 1 weights
    logic signed [7:0] b1_c1w [H][H][K], b1_c1b [H];
    logic signed [7:0] b1_c2w [H][H][K], b1_c2b [H];
    logic signed [7:0] b1_sw  [H][H],    b1_sb  [H];
    logic signed [7:0] b1_n1g [H], b1_n1b [H], b1_n2g [H], b1_n2b [H];

    // Block 2 weights
    logic signed [7:0] b2_c1w [H][H][K], b2_c1b [H];
    logic signed [7:0] b2_c2w [H][H][K], b2_c2b [H];
    logic signed [7:0] b2_sw  [H][H],    b2_sb  [H];
    logic signed [7:0] b2_n1g [H], b2_n1b [H], b2_n2g [H], b2_n2b [H];

    logic signed [7:0] y_out [H];
    logic               y_valid;

    tcn_backbone #(.IN_CH(IC), .HIDDEN(H), .K(K)) dut (
        .clk(clk), .rst_n(rst_n),
        .x_in(x_in), .x_valid(x_valid),
        .b0_conv1_w(b0_c1w), .b0_conv1_b(b0_c1b),
        .b0_conv2_w(b0_c2w), .b0_conv2_b(b0_c2b),
        .b0_skip_w(b0_sw),   .b0_skip_b(b0_sb),
        .b0_n1_g(b0_n1g), .b0_n1_b(b0_n1b), .b0_n2_g(b0_n2g), .b0_n2_b(b0_n2b),
        .b1_conv1_w(b1_c1w), .b1_conv1_b(b1_c1b),
        .b1_conv2_w(b1_c2w), .b1_conv2_b(b1_c2b),
        .b1_skip_w(b1_sw),   .b1_skip_b(b1_sb),
        .b1_n1_g(b1_n1g), .b1_n1_b(b1_n1b), .b1_n2_g(b1_n2g), .b1_n2_b(b1_n2b),
        .b2_conv1_w(b2_c1w), .b2_conv1_b(b2_c1b),
        .b2_conv2_w(b2_c2w), .b2_conv2_b(b2_c2b),
        .b2_skip_w(b2_sw),   .b2_skip_b(b2_sb),
        .b2_n1_g(b2_n1g), .b2_n1_b(b2_n1b), .b2_n2_g(b2_n2g), .b2_n2_b(b2_n2b),
        .y_out(y_out), .y_valid(y_valid)
    );

    int pass_cnt = 0, fail_cnt = 0;

    // Initialise all weights to a simple pass-through configuration
    task automatic init_weights();
        // Zero everything
        for (int oc = 0; oc < H; oc++) begin
            for (int ic = 0; ic < IC; ic++)
                for (int ki = 0; ki < K; ki++)
                    b0_c1w[oc][ic][ki] = 8'sd0;
            for (int ic = 0; ic < H; ic++)
                for (int ki = 0; ki < K; ki++) begin
                    b0_c2w[oc][ic][ki] = 8'sd0;
                    b1_c1w[oc][ic][ki] = 8'sd0;
                    b1_c2w[oc][ic][ki] = 8'sd0;
                    b2_c1w[oc][ic][ki] = 8'sd0;
                    b2_c2w[oc][ic][ki] = 8'sd0;
                end
            for (int ic = 0; ic < IC; ic++) begin
                b0_sw[oc][ic] = 8'sd0;
            end
            for (int ic = 0; ic < H; ic++) begin
                b1_sw[oc][ic] = 8'sd0;
                b2_sw[oc][ic] = 8'sd0;
            end

            b0_c1b[oc] = 0; b0_c2b[oc] = 0; b0_sb[oc] = 0;
            b1_c1b[oc] = 0; b1_c2b[oc] = 0; b1_sb[oc] = 0;
            b2_c1b[oc] = 0; b2_c2b[oc] = 0; b2_sb[oc] = 0;

            // gamma=127, beta=0 for all layernorms
            b0_n1g[oc] = 8'sd127; b0_n1b[oc] = 0;
            b0_n2g[oc] = 8'sd127; b0_n2b[oc] = 0;
            b1_n1g[oc] = 8'sd127; b1_n1b[oc] = 0;
            b1_n2g[oc] = 8'sd127; b1_n2b[oc] = 0;
            b2_n1g[oc] = 8'sd127; b2_n1b[oc] = 0;
            b2_n2g[oc] = 8'sd127; b2_n2b[oc] = 0;
        end

        // Block 0: conv1 passes ch0 to all oc, conv2 identity, skip projects ch0
        for (int oc = 0; oc < H; oc++) begin
            b0_c1w[oc][0][0] = 8'sd1;
            b0_c2w[oc][oc][0] = 8'sd1;
            b0_sw[oc][0] = 8'sd1;
        end

        // Blocks 1,2: identity convs, identity skip
        for (int oc = 0; oc < H; oc++) begin
            b1_c1w[oc][oc][0] = 8'sd1;
            b1_c2w[oc][oc][0] = 8'sd1;
            b1_sw[oc][oc] = 8'sd1;
            b2_c1w[oc][oc][0] = 8'sd1;
            b2_c2w[oc][oc][0] = 8'sd1;
            b2_sw[oc][oc] = 8'sd1;
        end
    endtask

    initial begin
        $display("========================================");
        $display("  tb_tcn_backbone — starting tests");
        $display("========================================");

        rst_n = 0; x_valid = 0;
        for (int i = 0; i < IC; i++) x_in[i] = 0;
        init_weights();

        @(posedge clk); #1;
        @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;

        // ── Test 1: Feed 20 timesteps, count valid outputs ───────────────
        // 3 blocks × 3 cycles/block = 9 cycle pipeline latency
        // So expect 20 valid outputs after the pipeline fills
        $display("\n--- Test 1: Pipeline throughput ---");
        begin
            int valid_count;
            valid_count = 0;

            fork
                begin
                    for (int t = 0; t < 20; t++) begin
                        @(posedge clk); #1;
                        x_in[0] = 8'(t + 1);
                        x_in[1] = 8'sd0;
                        x_in[2] = 8'sd0;
                        x_valid  = 1'b1;
                    end
                    @(posedge clk); #1;
                    x_valid = 1'b0;
                end
                begin
                    for (int cyc = 0; cyc < 40; cyc++) begin
                        @(posedge clk); #1;
                        if (y_valid) valid_count++;
                    end
                end
            join

            if (valid_count == 20) begin
                $display("[PASS] throughput: %0d valid outputs", valid_count);
                pass_cnt++;
            end else begin
                $display("[FAIL] throughput: got %0d expected 20", valid_count);
                fail_cnt++;
            end
        end

        // ── Test 2: Zero input → near-zero output ────────────────────────
        $display("\n--- Test 2: Zero input ---");
        rst_n = 0;
        @(posedge clk); #1;
        @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;

        begin
            int zero_ok;
            zero_ok = 1;

            fork
                begin
                    for (int t = 0; t < 10; t++) begin
                        @(posedge clk); #1;
                        for (int i = 0; i < IC; i++) x_in[i] = 8'sd0;
                        x_valid = 1'b1;
                    end
                    @(posedge clk); #1;
                    x_valid = 1'b0;
                end
                begin
                    for (int cyc = 0; cyc < 25; cyc++) begin
                        @(posedge clk); #1;
                        if (y_valid) begin
                            for (int ch = 0; ch < H; ch++)
                                if ($signed(y_out[ch]) > 3 || $signed(y_out[ch]) < -3)
                                    zero_ok = 0;
                        end
                    end
                end
            join

            if (zero_ok) begin
                $display("[PASS] zero_input: all outputs near zero");
                pass_cnt++;
            end else begin
                $display("[FAIL] zero_input: some outputs out of range");
                fail_cnt++;
            end
        end

        $display("========================================");
        $display("  RESULTS: %0d PASSED, %0d FAILED", pass_cnt, fail_cnt);
        $display("========================================");
        if (fail_cnt == 0) $display("  *** ALL TESTS PASSED ***");
        $finish;
    end

endmodule
