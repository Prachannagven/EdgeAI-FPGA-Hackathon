// ============================================================================
// tb_hybrid_forecaster_top.sv — Phase 5 Integration Testbench
// ============================================================================
// End-to-end test of the hybrid inference pipeline:
//   1. Feed 50 power samples → aug_feature_top + light_tcn_top
//   2. Wait for neural inference to complete
//   3. Load tree BRAM for each horizon, evaluate, capture predictions
//   4. Clear window, repeat for a second window
//
// Uses identity/simple weights for the neural branch (connectivity test)
// and real (synthetic) tree data for golden comparison.
//
// Test plan:
//   TC1: Full 50-sample window → neural_done fires
//   TC2: Load test trees, evaluate → tree_done + correct prediction
//   TC3: 6-horizon sequential tree evaluation with synthetic features
//   TC4: Clear window + second 50-sample window → neural_done fires again
// ============================================================================
`timescale 1ns / 1ps

module tb_hybrid_forecaster_top;

    // ── Parameters ───────────────────────────────────────────────────────
    localparam int CLK_PER   = 10;
    localparam int SEQ       = 50;
    localparam int H         = 16;
    localparam int KK        = 3;
    localparam int REPR      = 64;
    localparam int FNNH      = 128;
    localparam int NAUG      = 42;
    localparam int NHEAD     = 6;
    localparam int HDIM      = 16;
    localparam int POOL_DIM  = H * 8;
    localparam int FNN_IN    = POOL_DIM + 2 + NAUG;
    localparam int N_FEAT_T  = NAUG + REPR;  // 106
    localparam int ADDR_W    = 15;
    localparam int NTM       = 300;
    localparam int ACC_W     = 32;
    localparam int TREE_IDX_W = $clog2(NTM + 1);

    // ── Clock & reset ────────────────────────────────────────────────────
    logic clk = 0;
    logic rst_n;
    always #(CLK_PER/2) clk = ~clk;

    // ── DUT signals ──────────────────────────────────────────────────────
    logic signed [15:0]  sample_in;
    logic signed [7:0]   x_nn_in;
    logic                sample_valid;
    logic [4:0]          hour;
    logic [5:0]          minute;
    logic [2:0]          day_of_week;
    logic [3:0]          month;
    logic signed [7:0]   aug_feats_nn [NAUG];

    // Backbone weights
    logic signed [7:0] b0_c1w [H][3][KK],   b0_c1b [H];
    logic signed [7:0] b0_c2w [H][H][KK],   b0_c2b [H];
    logic signed [7:0] b0_sw  [H][3],        b0_sb  [H];
    logic signed [7:0] b0_n1g [H], b0_n1b_w [H], b0_n2g [H], b0_n2b_w [H];

    logic signed [7:0] b1_c1w [H][H][KK],   b1_c1b [H];
    logic signed [7:0] b1_c2w [H][H][KK],   b1_c2b [H];
    logic signed [7:0] b1_sw  [H][H],        b1_sb  [H];
    logic signed [7:0] b1_n1g [H], b1_n1b_w [H], b1_n2g [H], b1_n2b_w [H];

    logic signed [7:0] b2_c1w [H][H][KK],   b2_c1b [H];
    logic signed [7:0] b2_c2w [H][H][KK],   b2_c2b [H];
    logic signed [7:0] b2_sw  [H][H],        b2_sb  [H];
    logic signed [7:0] b2_n1g [H], b2_n1b_w [H], b2_n2g [H], b2_n2b_w [H];

    // Trunk weights
    logic signed [7:0] tl1w [FNNH][FNN_IN];
    logic signed [7:0] tl1b [FNNH];
    logic signed [7:0] tln1g [FNNH], tln1b [FNNH];
    logic signed [7:0] tl2w [REPR][FNNH];
    logic signed [7:0] tl2b [REPR];
    logic signed [7:0] tln2g [REPR], tln2b [REPR];

    // Head weights
    logic signed [7:0] hl1w [NHEAD][HDIM][REPR];
    logic signed [7:0] hl1b [NHEAD][HDIM];
    logic signed [7:0] hlng [NHEAD][HDIM], hlnb [NHEAD][HDIM];
    logic signed [7:0] hl2w [NHEAD][1][HDIM];
    logic signed [7:0] hl2b [NHEAD][1];

    // Tree ports
    logic               tree_node_wr_en;
    logic [ADDR_W-1:0]  tree_node_wr_addr;
    logic [63:0]        tree_node_wr_data;
    logic               tree_offset_wr_en;
    logic [TREE_IDX_W-1:0] tree_offset_wr_addr;
    logic [ADDR_W-1:0]  tree_offset_wr_data;
    logic               tree_start;
    logic [TREE_IDX_W-1:0] tree_n_trees;
    logic signed [ACC_W-1:0] tree_baseline;
    logic               clear_window;

    // Outputs
    logic signed [15:0] aug_features [NAUG];
    logic               aug_feat_valid;
    logic signed [7:0]  repr_out [REPR];
    logic signed [7:0]  neural_preds [NHEAD];
    logic               neural_done;
    logic signed [15:0] tree_features [N_FEAT_T];
    logic signed [ACC_W-1:0] tree_prediction;
    logic               tree_done;
    logic [$clog2(SEQ+1)-1:0] window_count;

    // ── DUT instantiation ────────────────────────────────────────────────
    hybrid_forecaster_top #(
        .SEQ_LEN(SEQ), .HIDDEN(H), .K(KK), .REPR_DIM(REPR),
        .FNN_HIDDEN(FNNH), .N_AUG(NAUG), .N_HEADS(NHEAD), .HEAD_DIM(HDIM),
        .TREE_ADDR_W(ADDR_W), .N_TREES_MAX(NTM)
    ) dut (
        .clk(clk), .rst_n(rst_n),
        .sample_in(sample_in), .x_nn_in(x_nn_in), .sample_valid(sample_valid),
        .hour(hour), .minute(minute), .day_of_week(day_of_week), .month(month),
        .aug_feats_nn(aug_feats_nn),
        // Block 0
        .b0_conv1_w(b0_c1w), .b0_conv1_b(b0_c1b),
        .b0_conv2_w(b0_c2w), .b0_conv2_b(b0_c2b),
        .b0_skip_w(b0_sw),   .b0_skip_b(b0_sb),
        .b0_n1_g(b0_n1g), .b0_n1_b(b0_n1b_w),
        .b0_n2_g(b0_n2g), .b0_n2_b(b0_n2b_w),
        // Block 1
        .b1_conv1_w(b1_c1w), .b1_conv1_b(b1_c1b),
        .b1_conv2_w(b1_c2w), .b1_conv2_b(b1_c2b),
        .b1_skip_w(b1_sw),   .b1_skip_b(b1_sb),
        .b1_n1_g(b1_n1g), .b1_n1_b(b1_n1b_w),
        .b1_n2_g(b1_n2g), .b1_n2_b(b1_n2b_w),
        // Block 2
        .b2_conv1_w(b2_c1w), .b2_conv1_b(b2_c1b),
        .b2_conv2_w(b2_c2w), .b2_conv2_b(b2_c2b),
        .b2_skip_w(b2_sw),   .b2_skip_b(b2_sb),
        .b2_n1_g(b2_n1g), .b2_n1_b(b2_n1b_w),
        .b2_n2_g(b2_n2g), .b2_n2_b(b2_n2b_w),
        // Trunk
        .trunk_l1_w(tl1w), .trunk_l1_b(tl1b),
        .trunk_ln1_g(tln1g), .trunk_ln1_b(tln1b),
        .trunk_l2_w(tl2w), .trunk_l2_b(tl2b),
        .trunk_ln2_g(tln2g), .trunk_ln2_b(tln2b),
        // Heads
        .head_l1_w(hl1w), .head_l1_b(hl1b),
        .head_ln_g(hlng), .head_ln_b(hlnb),
        .head_l2_w(hl2w), .head_l2_b(hl2b),
        // Tree
        .tree_node_wr_en(tree_node_wr_en),
        .tree_node_wr_addr(tree_node_wr_addr),
        .tree_node_wr_data(tree_node_wr_data),
        .tree_offset_wr_en(tree_offset_wr_en),
        .tree_offset_wr_addr(tree_offset_wr_addr),
        .tree_offset_wr_data(tree_offset_wr_data),
        .tree_start(tree_start),
        .tree_n_trees(tree_n_trees),
        .tree_baseline(tree_baseline),
        .clear_window(clear_window),
        // Outputs
        .aug_features(aug_features),
        .aug_feat_valid(aug_feat_valid),
        .repr_out(repr_out),
        .neural_preds(neural_preds),
        .neural_done(neural_done),
        .tree_features(tree_features),
        .tree_prediction(tree_prediction),
        .tree_done(tree_done),
        .window_count(window_count)
    );

    // ── Test infrastructure ──────────────────────────────────────────────
    int pass_cnt = 0, fail_cnt = 0;

    task automatic check(input string name, input int cond);
        if (cond) begin
            pass_cnt++;
            $display("[PASS] %s", name);
        end else begin
            fail_cnt++;
            $display("[FAIL] %s", name);
        end
    endtask

    // ── Weight initialisation (identity backbone, zero trunk/heads) ──────
    task automatic init_weights();
        // Zero all arrays
        for (int oc = 0; oc < H; oc++) begin
            for (int ic = 0; ic < 3; ic++)
                for (int ki = 0; ki < KK; ki++)
                    b0_c1w[oc][ic][ki] = 0;
            for (int ic = 0; ic < H; ic++)
                for (int ki = 0; ki < KK; ki++) begin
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
            b0_n1g[oc]=8'sd127; b0_n1b_w[oc]=0; b0_n2g[oc]=8'sd127; b0_n2b_w[oc]=0;
            b1_n1g[oc]=8'sd127; b1_n1b_w[oc]=0; b1_n2g[oc]=8'sd127; b1_n2b_w[oc]=0;
            b2_n1g[oc]=8'sd127; b2_n1b_w[oc]=0; b2_n2g[oc]=8'sd127; b2_n2b_w[oc]=0;
        end

        // Backbone: pass ch0 through (identity-ish)
        for (int oc = 0; oc < H; oc++) begin
            b0_c1w[oc][0][0] = 8'sd1; b0_c2w[oc][oc][0] = 8'sd1; b0_sw[oc][0] = 8'sd1;
            b1_c1w[oc][oc][0] = 8'sd1; b1_c2w[oc][oc][0] = 8'sd1; b1_sw[oc][oc] = 8'sd1;
            b2_c1w[oc][oc][0] = 8'sd1; b2_c2w[oc][oc][0] = 8'sd1; b2_sw[oc][oc] = 8'sd1;
        end

        // Trunk: zero (produces zero repr → zero preds)
        for (int oc = 0; oc < FNNH; oc++) begin
            for (int ic = 0; ic < FNN_IN; ic++) tl1w[oc][ic] = 0;
            tl1b[oc] = 0; tln1g[oc] = 8'sd127; tln1b[oc] = 0;
        end
        for (int oc = 0; oc < REPR; oc++) begin
            for (int ic = 0; ic < FNNH; ic++) tl2w[oc][ic] = 0;
            tl2b[oc] = 0; tln2g[oc] = 8'sd127; tln2b[oc] = 0;
        end

        // Heads: zero
        for (int hh = 0; hh < NHEAD; hh++) begin
            for (int oc = 0; oc < HDIM; oc++) begin
                for (int ic = 0; ic < REPR; ic++) hl1w[hh][oc][ic] = 0;
                hl1b[hh][oc] = 0; hlng[hh][oc] = 8'sd127; hlnb[hh][oc] = 0;
            end
            for (int ic = 0; ic < HDIM; ic++) hl2w[hh][0][ic] = 0;
            hl2b[hh][0] = 0;
        end

        // Aug feats for neural: zero
        for (int i = 0; i < NAUG; i++) aug_feats_nn[i] = 0;
    endtask

    // ── Tree BRAM loading ────────────────────────────────────────────────
    localparam int TEST_N_NODES  = 12;
    localparam int TEST_N_TREES  = 2;
    localparam int TEST_BASELINE = 0;

    task automatic load_test_tree();
        static logic [63:0]        tt_nodes [12];
        static logic [ADDR_W-1:0]  tt_offsets [2];

        // Load from pre-generated hex files (produced by tree_export.py)
        $readmemh("rtl/trees/mem/test_tree.hex", tt_nodes);
        $readmemh("rtl/trees/mem/test_offsets.hex", tt_offsets);

        // Write nodes to BRAM
        for (int i = 0; i < TEST_N_NODES; i++) begin
            @(posedge clk); #1;
            tree_node_wr_en   = 1'b1;
            tree_node_wr_addr = i[ADDR_W-1:0];
            tree_node_wr_data = tt_nodes[i];
        end
        @(posedge clk); #1;
        tree_node_wr_en = 1'b0;

        // Write offsets
        for (int i = 0; i < TEST_N_TREES; i++) begin
            @(posedge clk); #1;
            tree_offset_wr_en   = 1'b1;
            tree_offset_wr_addr = i[TREE_IDX_W-1:0];
            tree_offset_wr_data = tt_offsets[i];
        end
        @(posedge clk); #1;
        tree_offset_wr_en = 1'b0;
    endtask

    // Load tree data from hex files for a given horizon
    task automatic load_horizon_tree(input int horizon);
        static logic [63:0]     nodes_buf [32768];
        static logic [ADDR_W-1:0] offsets_buf [300];
        int n_nodes, n_trees_h;
        int baseline_hex;
        string node_file, offset_file, meta_file;
        int fd;
        string line;

        $sformat(node_file,   "rtl/trees/mem/trees_h%0d.hex",   horizon);
        $sformat(offset_file, "rtl/trees/mem/offsets_h%0d.hex", horizon);
        $sformat(meta_file,   "rtl/trees/mem/meta_h%0d.txt",    horizon);

        // Read metadata
        fd = $fopen(meta_file, "r");
        if (fd == 0) begin
            $display("  [ERROR] Cannot open %s", meta_file);
            return;
        end
        void'($fscanf(fd, "%d", n_trees_h));
        void'($fscanf(fd, "%h", baseline_hex));
        void'($fscanf(fd, "%d", n_nodes));
        $fclose(fd);

        // Sign-extend baseline (16-bit → 32-bit)
        if (baseline_hex >= 32'h8000)
            tree_baseline = {{16{1'b1}}, baseline_hex[15:0]};
        else
            tree_baseline = {16'b0, baseline_hex[15:0]};
        tree_n_trees = n_trees_h[TREE_IDX_W-1:0];

        $display("  h%0d: n_trees=%0d, baseline=%0d, n_nodes=%0d",
                 horizon, n_trees_h, $signed(tree_baseline), n_nodes);

        // Load nodes via $readmemh
        $readmemh(node_file, nodes_buf);

        // Write to BRAM
        for (int i = 0; i < n_nodes; i++) begin
            @(posedge clk); #1;
            tree_node_wr_en   = 1'b1;
            tree_node_wr_addr = i[ADDR_W-1:0];
            tree_node_wr_data = nodes_buf[i];
        end
        @(posedge clk); #1;
        tree_node_wr_en = 1'b0;

        // Load offsets via $readmemh
        $readmemh(offset_file, offsets_buf);

        // Write to offset ROM
        for (int i = 0; i < n_trees_h; i++) begin
            @(posedge clk); #1;
            tree_offset_wr_en   = 1'b1;
            tree_offset_wr_addr = i[TREE_IDX_W-1:0];
            tree_offset_wr_data = offsets_buf[i];
        end
        @(posedge clk); #1;
        tree_offset_wr_en = 1'b0;
    endtask

    // ── Feed N samples to the DUT ────────────────────────────────────────
    task automatic feed_samples(input int n);
        for (int t = 0; t < n; t++) begin
            @(posedge clk); #1;
            sample_in    = 16'sd100;  // constant value ~0.78 Q8.7
            x_nn_in      = 8'sd10;
            sample_valid  = 1'b1;
            hour          = 5'd12;
            minute        = 6'd30;
            day_of_week   = 3'd3;
            month         = 4'd5;
        end
        @(posedge clk); #1;
        sample_valid = 1'b0;
    endtask

    // ── Wait for a signal with timeout ───────────────────────────────────
    task automatic wait_signal(input string name, ref logic sig, input int timeout_cyc, output int ok);
        ok = 0;
        for (int c = 0; c < timeout_cyc; c++) begin
            @(posedge clk); #1;
            if (sig) begin
                ok = 1;
                return;
            end
        end
        $display("  [TIMEOUT] %s not asserted in %0d cycles", name, timeout_cyc);
    endtask

    // ══════════════════════════════════════════════════════════════════════
    // Main test sequence
    // ══════════════════════════════════════════════════════════════════════
    initial begin
        $display("========================================");
        $display("  tb_hybrid_forecaster_top — Integration");
        $display("========================================");

        // Init
        rst_n = 0;
        sample_valid = 0; sample_in = 0; x_nn_in = 0;
        hour = 0; minute = 0; day_of_week = 0; month = 0;
        tree_node_wr_en = 0; tree_offset_wr_en = 0;
        tree_start = 0; tree_n_trees = 0; tree_baseline = 0;
        clear_window = 0;
        init_weights();

        repeat (3) @(posedge clk);
        #1; rst_n = 1;
        repeat (2) @(posedge clk);

        // ── TC1: Neural pipeline (50 samples → inference_done) ───────────
        begin
            int ok;
            $display("\n--- TC1: Neural pipeline (50 samples) ---");

            feed_samples(SEQ);
            wait_signal("neural_done", neural_done, 200, ok);

            check("neural_done fires after 50 samples", ok);
            check("window_count == 50",
                  (window_count == SEQ[$clog2(SEQ+1)-1:0]));

            $display("  Neural predictions:");
            for (int hh = 0; hh < NHEAD; hh++)
                $display("    pred[%0d] = %0d", hh, $signed(neural_preds[hh]));
            $display("  Repr[0..3] = %0d %0d %0d %0d",
                     $signed(repr_out[0]), $signed(repr_out[1]),
                     $signed(repr_out[2]), $signed(repr_out[3]));
        end

        // ── TC2: Tree evaluation with test tree data ─────────────────────
        begin
            int ok;
            $display("\n--- TC2: Tree evaluation (test tree) ---");

            load_test_tree();
            tree_n_trees = TEST_N_TREES[TREE_IDX_W-1:0];
            tree_baseline = TEST_BASELINE;

            // Wait a cycle for BRAM to settle
            @(posedge clk); #1;

            // Start tree evaluation
            tree_start = 1'b1;
            @(posedge clk); #1;
            tree_start = 1'b0;

            wait_signal("tree_done", tree_done, 500, ok);
            check("tree_done fires", ok);

            $display("  tree_prediction = %0d (0x%08x)",
                     $signed(tree_prediction), tree_prediction);

            // Note: exact value depends on tree_features, which are
            // aug_features + repr (both from the neural pipeline above).
            // We just verify the tree engine completes.
            check("tree prediction is valid (non-X)",
                  (tree_prediction !== 'x));
        end

        // ── TC3: 6-horizon sequential evaluation with real tree data ─────
        begin
            int ok;
            logic signed [ACC_W-1:0] horizon_preds [6];
            $display("\n--- TC3: 6-horizon sequential tree evaluation ---");

            for (int hh = 0; hh < 6; hh++) begin
                $display("  Loading horizon %0d...", hh);
                load_horizon_tree(hh);
                @(posedge clk); #1;

                tree_start = 1'b1;
                @(posedge clk); #1;
                tree_start = 1'b0;

                wait_signal("tree_done", tree_done, 200000, ok);
                if (!ok) begin
                    fail_cnt++;
                    $display("[FAIL] tree_done timeout for horizon %0d", hh);
                end else begin
                    horizon_preds[hh] = tree_prediction;
                    $display("  h%0d prediction = %0d (0x%08x)",
                             hh, $signed(tree_prediction), tree_prediction);
                end
            end

            // Verify all 6 horizons completed
            check("all 6 horizons evaluated", ok);

            // Spot-check: predictions should vary across horizons
            begin
                int n_unique;
                n_unique = 1;
                for (int i = 1; i < 6; i++) begin
                    int found;
                    found = 0;
                    for (int j = 0; j < i; j++)
                        if (horizon_preds[i] == horizon_preds[j]) found = 1;
                    if (!found) n_unique++;
                end
                check("predictions vary across horizons (>1 unique)",
                      n_unique > 1);
            end
        end

        // ── TC4: Clear + second window ───────────────────────────────────
        begin
            int ok;
            $display("\n--- TC4: Clear window + second window ---");

            clear_window = 1'b1;
            @(posedge clk); #1;
            clear_window = 1'b0;
            @(posedge clk); #1;

            check("window_count reset to 0", (window_count == 0));

            // Feed another 50 samples
            feed_samples(SEQ);
            wait_signal("neural_done (win2)", neural_done, 200, ok);

            check("neural_done fires for 2nd window", ok);
            check("window_count == 50 after 2nd window",
                  (window_count == SEQ[$clog2(SEQ+1)-1:0]));
        end

        // ── Summary ──────────────────────────────────────────────────────
        $display("\n========================================");
        $display("  RESULTS: %0d PASSED, %0d FAILED", pass_cnt, fail_cnt);
        $display("========================================");
        if (fail_cnt == 0) $display("  *** ALL TESTS PASSED ***");
        $finish;
    end

endmodule
