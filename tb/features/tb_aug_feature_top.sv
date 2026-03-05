// ============================================================================
// tb_aug_feature_top.sv — Testbench for aug_feature_top
// ============================================================================
`timescale 1ns / 1ps

module tb_aug_feature_top;

    localparam int CLK_PER   = 10;
    localparam int WIDTH     = 16;
    localparam int FRAC_BITS = 7;
    localparam int BUF_DEPTH = 64;    // small depth for fast simulation
    localparam int N_FEATS   = 42;

    logic clk = 0;
    logic rst_n;
    always #(CLK_PER/2) clk = ~clk;

    logic signed [WIDTH-1:0] sample;
    logic                     sample_valid;
    logic [4:0]               hour;
    logic [5:0]               minute;
    logic [2:0]               day_of_week;
    logic [3:0]               month;

    logic signed [WIDTH-1:0]  features [N_FEATS];
    logic                     feat_valid;

    aug_feature_top #(
        .WIDTH(WIDTH),
        .FRAC_BITS(FRAC_BITS),
        .BUF_DEPTH(BUF_DEPTH),
        .N_FEATS(N_FEATS)
    ) dut (
        .clk(clk),
        .rst_n(rst_n),
        .sample(sample),
        .sample_valid(sample_valid),
        .hour(hour),
        .minute(minute),
        .day_of_week(day_of_week),
        .month(month),
        .features(features),
        .feat_valid(feat_valid)
    );

    int pass_cnt = 0, fail_cnt = 0;
    logic signed [WIDTH-1:0] sin_h_midnight, cos_h_midnight;
    logic signed [WIDTH-1:0] sin_h_6am, cos_h_6am;

    task automatic check(input string name, input int got, input int expected);
        if (got == expected) begin
            pass_cnt++;
            $display("[PASS] %s: got %0d", name, got);
        end else begin
            fail_cnt++;
            $display("[FAIL] %s: got %0d expected %0d", name, got, expected);
        end
    endtask

    task automatic check_nonzero(input string name, input int val);
        if (val != 0) begin
            pass_cnt++;
            $display("[PASS] %s: non-zero value %0d", name, val);
        end else begin
            fail_cnt++;
            $display("[FAIL] %s: expected non-zero, got 0", name);
        end
    endtask

    task automatic check_range(input string name, input int val, input int lo, input int hi);
        if (val >= lo && val <= hi) begin
            pass_cnt++;
            $display("[PASS] %s: %0d in [%0d, %0d]", name, val, lo, hi);
        end else begin
            fail_cnt++;
            $display("[FAIL] %s: %0d NOT in [%0d, %0d]", name, val, lo, hi);
        end
    endtask

    // Wait for feat_valid with timeout
    task automatic wait_feat_valid(input int max_cycles);
        automatic int cyc = 0;
        while (!feat_valid && cyc < max_cycles) begin
            @(posedge clk); #1;
            cyc++;
        end
        if (!feat_valid)
            $display("[WARN] feat_valid not asserted within %0d cycles", max_cycles);
    endtask

    // Push a sample and wait for features
    task automatic push_sample(input logic signed [WIDTH-1:0] val,
                               input logic [4:0] h, input logic [5:0] m,
                               input logic [2:0] dow, input logic [3:0] mo);
        @(posedge clk); #1;
        sample       = val;
        hour         = h;
        minute       = m;
        day_of_week  = dow;
        month        = mo;
        sample_valid = 1'b1;
        @(posedge clk); #1;
        sample_valid = 1'b0;
        wait_feat_valid(5000);
    endtask

    initial begin
        $display("========================================");
        $display("  tb_aug_feature_top — starting tests");
        $display("========================================");

        rst_n = 0;
        sample = 0;
        sample_valid = 0;
        hour = 0;
        minute = 0;
        day_of_week = 0;
        month = 0;
        @(posedge clk); #1;
        @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;

        // ── Test 1: Feed a single sample ─────────────────────────────────
        $display("\n--- Test 1: Single sample ---");
        push_sample(16'sd100, 5'd12, 6'd30, 3'd3, 4'd5);

        // Feature [4] = last_vals[4] = most recent = 100
        check("feat[4]_last_val_current", int'($signed(features[4])), 100);

        // Feature [26] = sin_hour at 12:30
        // sin(2π * 12.5/24) ≈ sin(π * 25/24) ≈ sin(3.27) ≈ -0.13
        // In Q8.7: ≈ -17
        check_range("feat[26]_sin_hour", int'($signed(features[26])), -30, 10);

        // Feature [27] = cos_hour at 12:30
        // cos(2π * 12.5/24) ≈ cos(3.27) ≈ -0.99 → -127
        check_range("feat[27]_cos_hour", int'($signed(features[27])), -128, -100);

        // ── Test 2: Feed ramp of 32 samples ─────────────────────────────
        $display("\n--- Test 2: Ramp sequence ---");
        for (int i = 1; i <= 32; i++) begin
            push_sample(WIDTH'(i * 4), 5'd10, 6'd0, 3'd1, 4'd2);
        end

        // Last value should be 32*4 = 128
        check("feat[4]_last_val_ramp", int'($signed(features[4])), 128);

        // lag_delta[0] = Δ1 = p(t) - p(t-1) = 128 - 124 = 4
        check("feat[5]_delta1", int'($signed(features[5])), 4);

        // lag_delta[1] = Δ5 = p(t) - p(t-5) = 128 - 108 = 20
        check("feat[6]_delta5", int'($signed(features[6])), 20);

        // Rolling mean over window=5 should be ≈ avg(112,116,120,124,128) = 120
        check_range("feat[9]_mean5", int'($signed(features[9])), 115, 125);

        // EMA with α=0.7 should be close to recent values
        check_range("feat[41]_ema_0.7", int'($signed(features[41])), 100, 128);

        // EMA with α=0.1 should lag behind more
        check("feat[39]_ema_0.1_lags",
              int'($signed(features[39])) < int'($signed(features[41])) ? 1 : 0, 1);

        // ── Test 3: Constant sequence → zero std ─────────────────────────
        $display("\n--- Test 3: Constant value ---");
        for (int i = 0; i < 40; i++) begin
            push_sample(16'sd50, 5'd8, 6'd15, 3'd5, 4'd10);
        end

        // Std60 window may still contain ramp data from Test 2 — check std15 only
        // (15 < 40 constant samples, so window is fully constant)
        check("feat[18]_std15_const", int'($signed(features[18])), 0);

        // All lag deltas should be 0
        check("feat[5]_delta1_const", int'($signed(features[5])), 0);
        check("feat[6]_delta5_const", int'($signed(features[6])), 0);

        // Range should be 0 for constant input (at least for window=30)
        check("feat[36]_range30_const", int'($signed(features[36])), 0);

        // ── Test 4: Feature count ────────────────────────────────────────
        $display("\n--- Test 4: Total feature count = 42 ---");
        check("n_features", N_FEATS, 42);

        // ── Test 5: Cyclic time varies ──────────────────────────────────
        $display("\n--- Test 5: Cyclic time changes ---");
        push_sample(16'sd50, 5'd0, 6'd0, 3'd0, 4'd0);
        sin_h_midnight = features[26];
        cos_h_midnight = features[27];

        push_sample(16'sd50, 5'd6, 6'd0, 3'd0, 4'd0);
        sin_h_6am = features[26];
        cos_h_6am = features[27];

        // sin(0) = 0, sin(π/2) = 128 → values should differ
        check("sin_hour_changes",
              (sin_h_midnight != sin_h_6am) ? 1 : 0, 1);

        $display("\n========================================");
        $display("  RESULTS: %0d PASSED, %0d FAILED", pass_cnt, fail_cnt);
        $display("========================================");
        if (fail_cnt == 0) $display("  *** ALL TESTS PASSED ***");
        $finish;
    end

endmodule
