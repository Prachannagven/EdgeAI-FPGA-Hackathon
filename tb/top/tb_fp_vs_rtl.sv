// ============================================================================
// tb_fp_vs_rtl.sv — RTL inference dump for FP-vs-RTL comparison
// ============================================================================
// Feeds N_VECTORS different input vectors through the neural branch,
// writes repr + preds to hex dump files for Python comparison.
// ============================================================================
`timescale 1ns / 1ps

module tb_fp_vs_rtl;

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
    localparam int N_VECTORS = 5;

    // Clock & reset
    logic clk = 0;
    logic rst_n;
    always #(CLK_PER/2) clk = ~clk;

    // DUT signals
    logic signed [15:0] sample_in;
    logic signed [7:0]  x_nn_in;
    logic               sample_valid;
    logic [4:0]          hour;
    logic [5:0]          minute;
    logic [2:0]          day_of_week;
    logic [3:0]          month;
    logic signed [7:0]  aug_feats_nn [NAUG];

    // Backbone weights (Block 0-2)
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

    // Tree ports (unused here - tie off)
    logic               tree_node_wr_en   = 0;
    logic [14:0]        tree_node_wr_addr = 0;
    logic [63:0]        tree_node_wr_data = 0;
    logic               tree_offset_wr_en = 0;
    logic [8:0]         tree_offset_wr_addr = 0;
    logic [14:0]        tree_offset_wr_data = 0;
    logic               tree_start        = 0;
    logic [8:0]         tree_n_trees      = 0;
    logic signed [31:0] tree_baseline     = 0;
    logic               clear_window;

    // Outputs
    logic signed [15:0] aug_features [NAUG];
    logic               aug_feat_valid;
    logic signed [7:0]  repr_out [REPR];
    logic signed [7:0]  neural_preds [NHEAD];
    logic               neural_done;
    logic signed [15:0] tree_features [NAUG + REPR];
    logic signed [31:0] tree_prediction;
    logic               tree_done;
    logic [5:0]         window_count;

    // DUT
    hybrid_forecaster_top #(
        .SEQ_LEN(SEQ), .HIDDEN(H), .K(KK), .REPR_DIM(REPR),
        .FNN_HIDDEN(FNNH), .N_AUG(NAUG), .N_HEADS(NHEAD), .HEAD_DIM(HDIM),
        .TREE_ADDR_W(15), .N_TREES_MAX(300)
    ) dut (
        .clk(clk), .rst_n(rst_n),
        .sample_in(sample_in), .x_nn_in(x_nn_in), .sample_valid(sample_valid),
        .hour(hour), .minute(minute), .day_of_week(day_of_week), .month(month),
        .aug_feats_nn(aug_feats_nn),
        .b0_conv1_w(b0_c1w), .b0_conv1_b(b0_c1b),
        .b0_conv2_w(b0_c2w), .b0_conv2_b(b0_c2b),
        .b0_skip_w(b0_sw),   .b0_skip_b(b0_sb),
        .b0_n1_g(b0_n1g), .b0_n1_b(b0_n1b_w),
        .b0_n2_g(b0_n2g), .b0_n2_b(b0_n2b_w),
        .b1_conv1_w(b1_c1w), .b1_conv1_b(b1_c1b),
        .b1_conv2_w(b1_c2w), .b1_conv2_b(b1_c2b),
        .b1_skip_w(b1_sw),   .b1_skip_b(b1_sb),
        .b1_n1_g(b1_n1g), .b1_n1_b(b1_n1b_w),
        .b1_n2_g(b1_n2g), .b1_n2_b(b1_n2b_w),
        .b2_conv1_w(b2_c1w), .b2_conv1_b(b2_c1b),
        .b2_conv2_w(b2_c2w), .b2_conv2_b(b2_c2b),
        .b2_skip_w(b2_sw),   .b2_skip_b(b2_sb),
        .b2_n1_g(b2_n1g), .b2_n1_b(b2_n1b_w),
        .b2_n2_g(b2_n2g), .b2_n2_b(b2_n2b_w),
        .trunk_l1_w(tl1w), .trunk_l1_b(tl1b),
        .trunk_ln1_g(tln1g), .trunk_ln1_b(tln1b),
        .trunk_l2_w(tl2w), .trunk_l2_b(tl2b),
        .trunk_ln2_g(tln2g), .trunk_ln2_b(tln2b),
        .head_l1_w(hl1w), .head_l1_b(hl1b),
        .head_ln_g(hlng), .head_ln_b(hlnb),
        .head_l2_w(hl2w), .head_l2_b(hl2b),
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

    // ── Weight loading (reuse Phase 6 approach) ──────────────────────────
    logic signed [7:0] flat_buf_48   [48];
    logic signed [7:0] flat_buf_144  [144];
    logic signed [7:0] flat_buf_768  [768];
    logic signed [7:0] flat_buf_256  [256];
    logic signed [7:0] flat_buf_16   [16];
    logic signed [7:0] flat_buf_128  [128];
    logic signed [7:0] flat_buf_64   [64];
    logic signed [7:0] flat_buf_22016 [22016];
    logic signed [7:0] flat_buf_8192  [8192];
    logic signed [7:0] flat_buf_1024  [1024];
    logic signed [7:0] flat_buf_hdl2  [16];

    task automatic load_weights();
        string wdir;
        wdir = "tb/golden/nn_weights";

        // Block 0
        $readmemh({wdir, "/b0_conv1_w.hex"}, flat_buf_144);
        for (int oc=0; oc<H; oc++) for (int ic=0; ic<3; ic++) for (int ki=0; ki<KK; ki++)
            b0_c1w[oc][ic][ki] = flat_buf_144[oc*3*KK + ic*KK + ki];
        $readmemh({wdir, "/b0_conv1_b.hex"}, flat_buf_16);
        for (int i=0; i<H; i++) b0_c1b[i] = flat_buf_16[i];
        $readmemh({wdir, "/b0_conv2_w.hex"}, flat_buf_768);
        for (int oc=0; oc<H; oc++) for (int ic=0; ic<H; ic++) for (int ki=0; ki<KK; ki++)
            b0_c2w[oc][ic][ki] = flat_buf_768[oc*H*KK + ic*KK + ki];
        $readmemh({wdir, "/b0_conv2_b.hex"}, flat_buf_16);
        for (int i=0; i<H; i++) b0_c2b[i] = flat_buf_16[i];
        $readmemh({wdir, "/b0_skip_w.hex"}, flat_buf_48);
        for (int oc=0; oc<H; oc++) for (int ic=0; ic<3; ic++)
            b0_sw[oc][ic] = flat_buf_48[oc*3 + ic];
        $readmemh({wdir, "/b0_skip_b.hex"}, flat_buf_16);
        for (int i=0; i<H; i++) b0_sb[i] = flat_buf_16[i];
        $readmemh({wdir, "/b0_n1_g.hex"}, flat_buf_16); for (int i=0; i<H; i++) b0_n1g[i] = flat_buf_16[i];
        $readmemh({wdir, "/b0_n1_b.hex"}, flat_buf_16); for (int i=0; i<H; i++) b0_n1b_w[i] = flat_buf_16[i];
        $readmemh({wdir, "/b0_n2_g.hex"}, flat_buf_16); for (int i=0; i<H; i++) b0_n2g[i] = flat_buf_16[i];
        $readmemh({wdir, "/b0_n2_b.hex"}, flat_buf_16); for (int i=0; i<H; i++) b0_n2b_w[i] = flat_buf_16[i];

        // Block 1
        $readmemh({wdir, "/b1_conv1_w.hex"}, flat_buf_768);
        for (int oc=0; oc<H; oc++) for (int ic=0; ic<H; ic++) for (int ki=0; ki<KK; ki++)
            b1_c1w[oc][ic][ki] = flat_buf_768[oc*H*KK + ic*KK + ki];
        $readmemh({wdir, "/b1_conv1_b.hex"}, flat_buf_16); for (int i=0; i<H; i++) b1_c1b[i] = flat_buf_16[i];
        $readmemh({wdir, "/b1_conv2_w.hex"}, flat_buf_768);
        for (int oc=0; oc<H; oc++) for (int ic=0; ic<H; ic++) for (int ki=0; ki<KK; ki++)
            b1_c2w[oc][ic][ki] = flat_buf_768[oc*H*KK + ic*KK + ki];
        $readmemh({wdir, "/b1_conv2_b.hex"}, flat_buf_16); for (int i=0; i<H; i++) b1_c2b[i] = flat_buf_16[i];
        $readmemh({wdir, "/b1_skip_w.hex"}, flat_buf_256);
        for (int oc=0; oc<H; oc++) for (int ic=0; ic<H; ic++)
            b1_sw[oc][ic] = flat_buf_256[oc*H + ic];
        $readmemh({wdir, "/b1_skip_b.hex"}, flat_buf_16); for (int i=0; i<H; i++) b1_sb[i] = flat_buf_16[i];
        $readmemh({wdir, "/b1_n1_g.hex"}, flat_buf_16); for (int i=0; i<H; i++) b1_n1g[i] = flat_buf_16[i];
        $readmemh({wdir, "/b1_n1_b.hex"}, flat_buf_16); for (int i=0; i<H; i++) b1_n1b_w[i] = flat_buf_16[i];
        $readmemh({wdir, "/b1_n2_g.hex"}, flat_buf_16); for (int i=0; i<H; i++) b1_n2g[i] = flat_buf_16[i];
        $readmemh({wdir, "/b1_n2_b.hex"}, flat_buf_16); for (int i=0; i<H; i++) b1_n2b_w[i] = flat_buf_16[i];

        // Block 2
        $readmemh({wdir, "/b2_conv1_w.hex"}, flat_buf_768);
        for (int oc=0; oc<H; oc++) for (int ic=0; ic<H; ic++) for (int ki=0; ki<KK; ki++)
            b2_c1w[oc][ic][ki] = flat_buf_768[oc*H*KK + ic*KK + ki];
        $readmemh({wdir, "/b2_conv1_b.hex"}, flat_buf_16); for (int i=0; i<H; i++) b2_c1b[i] = flat_buf_16[i];
        $readmemh({wdir, "/b2_conv2_w.hex"}, flat_buf_768);
        for (int oc=0; oc<H; oc++) for (int ic=0; ic<H; ic++) for (int ki=0; ki<KK; ki++)
            b2_c2w[oc][ic][ki] = flat_buf_768[oc*H*KK + ic*KK + ki];
        $readmemh({wdir, "/b2_conv2_b.hex"}, flat_buf_16); for (int i=0; i<H; i++) b2_c2b[i] = flat_buf_16[i];
        $readmemh({wdir, "/b2_skip_w.hex"}, flat_buf_256);
        for (int oc=0; oc<H; oc++) for (int ic=0; ic<H; ic++)
            b2_sw[oc][ic] = flat_buf_256[oc*H + ic];
        $readmemh({wdir, "/b2_skip_b.hex"}, flat_buf_16); for (int i=0; i<H; i++) b2_sb[i] = flat_buf_16[i];
        $readmemh({wdir, "/b2_n1_g.hex"}, flat_buf_16); for (int i=0; i<H; i++) b2_n1g[i] = flat_buf_16[i];
        $readmemh({wdir, "/b2_n1_b.hex"}, flat_buf_16); for (int i=0; i<H; i++) b2_n1b_w[i] = flat_buf_16[i];
        $readmemh({wdir, "/b2_n2_g.hex"}, flat_buf_16); for (int i=0; i<H; i++) b2_n2g[i] = flat_buf_16[i];
        $readmemh({wdir, "/b2_n2_b.hex"}, flat_buf_16); for (int i=0; i<H; i++) b2_n2b_w[i] = flat_buf_16[i];

        // Trunk
        $readmemh({wdir, "/trunk_l1_w.hex"}, flat_buf_22016);
        for (int oc=0; oc<FNNH; oc++) for (int ic=0; ic<FNN_IN; ic++)
            tl1w[oc][ic] = flat_buf_22016[oc*FNN_IN + ic];
        $readmemh({wdir, "/trunk_l1_b.hex"}, flat_buf_128); for (int i=0; i<FNNH; i++) tl1b[i] = flat_buf_128[i];
        $readmemh({wdir, "/trunk_ln1_g.hex"}, flat_buf_128); for (int i=0; i<FNNH; i++) tln1g[i] = flat_buf_128[i];
        $readmemh({wdir, "/trunk_ln1_b.hex"}, flat_buf_128); for (int i=0; i<FNNH; i++) tln1b[i] = flat_buf_128[i];
        $readmemh({wdir, "/trunk_l2_w.hex"}, flat_buf_8192);
        for (int oc=0; oc<REPR; oc++) for (int ic=0; ic<FNNH; ic++)
            tl2w[oc][ic] = flat_buf_8192[oc*FNNH + ic];
        $readmemh({wdir, "/trunk_l2_b.hex"}, flat_buf_64); for (int i=0; i<REPR; i++) tl2b[i] = flat_buf_64[i];
        $readmemh({wdir, "/trunk_ln2_g.hex"}, flat_buf_64); for (int i=0; i<REPR; i++) tln2g[i] = flat_buf_64[i];
        $readmemh({wdir, "/trunk_ln2_b.hex"}, flat_buf_64); for (int i=0; i<REPR; i++) tln2b[i] = flat_buf_64[i];

        // Heads
        for (int hh=0; hh<NHEAD; hh++) begin
            string hname;
            $sformat(hname, "%s/head%0d_l1_w.hex", wdir, hh);
            $readmemh(hname, flat_buf_1024);
            for (int oc=0; oc<HDIM; oc++) for (int ic=0; ic<REPR; ic++)
                hl1w[hh][oc][ic] = flat_buf_1024[oc*REPR + ic];
            $sformat(hname, "%s/head%0d_l1_b.hex", wdir, hh);
            $readmemh(hname, flat_buf_hdl2);
            for (int i=0; i<HDIM; i++) hl1b[hh][i] = flat_buf_hdl2[i];
            $sformat(hname, "%s/head%0d_ln_g.hex", wdir, hh);
            $readmemh(hname, flat_buf_hdl2);
            for (int i=0; i<HDIM; i++) hlng[hh][i] = flat_buf_hdl2[i];
            $sformat(hname, "%s/head%0d_ln_b.hex", wdir, hh);
            $readmemh(hname, flat_buf_hdl2);
            for (int i=0; i<HDIM; i++) hlnb[hh][i] = flat_buf_hdl2[i];
            $sformat(hname, "%s/head%0d_l2_w.hex", wdir, hh);
            $readmemh(hname, flat_buf_hdl2);
            for (int ic=0; ic<HDIM; ic++) hl2w[hh][0][ic] = flat_buf_hdl2[ic];
            $sformat(hname, "%s/head%0d_l2_b.hex", wdir, hh);
            begin
                logic signed [7:0] tmp_1 [1];
                $readmemh(hname, tmp_1);
                hl2b[hh][0] = tmp_1[0];
            end
        end
    endtask

    // ── Input vectors (loaded from hex files) ────────────────────────────
    logic signed [7:0] input_vectors [N_VECTORS][SEQ];
    logic signed [7:0] aug_vectors   [N_VECTORS][NAUG];

    task automatic load_inputs();
        string fname;
        for (int v = 0; v < N_VECTORS; v++) begin
            $sformat(fname, "tb/golden/fp_compare/input_v%0d.hex", v);
            begin
                logic signed [7:0] tmp [SEQ];
                $readmemh(fname, tmp);
                for (int t = 0; t < SEQ; t++)
                    input_vectors[v][t] = tmp[t];
            end
            $sformat(fname, "tb/golden/fp_compare/aug_v%0d.hex", v);
            begin
                logic signed [7:0] tmp [NAUG];
                $readmemh(fname, tmp);
                for (int i = 0; i < NAUG; i++)
                    aug_vectors[v][i] = tmp[i];
            end
        end
    endtask

    // ── Run one vector and dump results ──────────────────────────────────
    task automatic run_vector(input int vec_idx);
        int fd;
        string fname;

        // Clear window state
        clear_window = 1'b1;
        @(posedge clk); #1;
        clear_window = 1'b0;
        @(posedge clk); #1;

        // Set aug feats
        for (int i = 0; i < NAUG; i++)
            aug_feats_nn[i] = aug_vectors[vec_idx][i];

        // Feed input samples
        for (int t = 0; t < SEQ; t++) begin
            @(posedge clk); #1;
            sample_in    = 16'sd100;
            x_nn_in      = input_vectors[vec_idx][t];
            sample_valid  = 1'b1;
            hour          = 5'd12;
            minute        = 6'd30;
            day_of_week   = 3'd3;
            month         = 4'd5;
        end
        @(posedge clk); #1;
        sample_valid = 1'b0;

        // Wait for neural_done
        begin
            int ok; ok = 0;
            for (int c = 0; c < 300; c++) begin
                @(posedge clk); #1;
                if (neural_done) begin ok = 1; break; end
            end
            if (!ok) $display("  [TIMEOUT] vector %0d neural_done not asserted", vec_idx);
        end

        // Dump repr to hex file
        $sformat(fname, "tb/golden/fp_compare/rtl_repr_v%0d.hex", vec_idx);
        fd = $fopen(fname, "w");
        for (int i = 0; i < REPR; i++)
            $fwrite(fd, "%02x\n", repr_out[i][7:0]);
        $fclose(fd);

        // Dump preds to hex file
        $sformat(fname, "tb/golden/fp_compare/rtl_preds_v%0d.hex", vec_idx);
        fd = $fopen(fname, "w");
        for (int i = 0; i < NHEAD; i++)
            $fwrite(fd, "%02x\n", neural_preds[i][7:0]);
        $fclose(fd);

        $display("  Vector %0d: repr[0:3] = %0d %0d %0d %0d  preds = %0d %0d %0d %0d %0d %0d",
            vec_idx,
            $signed(repr_out[0]), $signed(repr_out[1]), $signed(repr_out[2]), $signed(repr_out[3]),
            $signed(neural_preds[0]), $signed(neural_preds[1]), $signed(neural_preds[2]),
            $signed(neural_preds[3]), $signed(neural_preds[4]), $signed(neural_preds[5]));
    endtask

    // ── Main ─────────────────────────────────────────────────────────────
    initial begin
        $display("========================================");
        $display("  FP vs RTL Comparison — RTL Side");
        $display("========================================");

        rst_n = 0; sample_valid = 0; sample_in = 0; x_nn_in = 0;
        hour = 0; minute = 0; day_of_week = 0; month = 0;
        clear_window = 0;

        load_weights();
        load_inputs();

        repeat (3) @(posedge clk); #1;
        rst_n = 1;
        repeat (2) @(posedge clk);

        for (int v = 0; v < N_VECTORS; v++) begin
            $display("  Running vector %0d / %0d ...", v, N_VECTORS);
            run_vector(v);
        end

        $display("\n  Done — RTL outputs written to tb/golden/fp_compare/");
        $display("========================================");
        $finish;
    end

endmodule
