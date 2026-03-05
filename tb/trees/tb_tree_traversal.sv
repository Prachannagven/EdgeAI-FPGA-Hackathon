// ============================================================================
// tb_tree_traversal.sv — Unit Test for tree_traversal + tree_node_fetch
// ============================================================================
// Loads the synthetic test tree (12 nodes, 2 trees) from tree_export.py
// and verifies correct leaf selection for 6 test cases (3 per tree).
//
// Test tree layout (see tb/golden/tree_export.py):
//   Tree 0 @ offset 0 (7 nodes, depth 2):
//     Node 0: feat[0] <= 64?  L→1 R→2
//     Node 1: feat[1] <= -64? L→3 R→4
//     Node 2: feat[2] <= 128? L→5 R→6
//     Node 3 (leaf): 819   = +0.10 Q2.13
//     Node 4 (leaf): -410  = -0.05 Q2.13
//     Node 5 (leaf): 1638  = +0.20 Q2.13
//     Node 6 (leaf): -819  = -0.10 Q2.13
//
//   Tree 1 @ offset 7 (5 nodes, depth 2):
//     Node 0: feat[3] <= 0?   L→1 R→2
//     Node 1 (leaf): 410  = +0.05 Q2.13
//     Node 2: feat[4] <= 64? L→3 R→4
//     Node 3 (leaf): -164 = -0.02 Q2.13
//     Node 4 (leaf): 246  = +0.03 Q2.13
// ============================================================================

module tb_tree_traversal;

    // --- Parameters ---------------------------------------------------------
    localparam int ADDR_W   = 4;     // 2^4=16 deep BRAM (enough for 12 nodes)
    localparam int N_FEATS  = 106;
    localparam int FEAT_W   = 16;
    localparam int LEAF_W   = 16;

    // --- Clock & Reset ------------------------------------------------------
    logic clk = 0;
    always #5 clk = ~clk;           // 100 MHz

    logic rst_n;

    // --- DUT signals --------------------------------------------------------
    logic                        trav_start;
    logic [ADDR_W-1:0]          tree_base;
    logic signed [FEAT_W-1:0]   features [N_FEATS];
    logic [ADDR_W-1:0]          node_addr;
    logic [63:0]                node_data;
    logic                        trav_done;
    logic signed [LEAF_W-1:0]   leaf_value;

    // --- BRAM ---------------------------------------------------------------
    tree_node_fetch #(
        .ADDR_W        (ADDR_W),
        .WIDTH         (64),
        .MEM_INIT_FILE ("rtl/trees/mem/test_tree.hex")
    ) u_bram (
        .clk     (clk),
        .wr_en   (1'b0),
        .wr_addr ('0),
        .wr_data ('0),
        .rd_addr (node_addr),
        .rd_data (node_data)
    );

    // --- DUT ----------------------------------------------------------------
    tree_traversal #(
        .N_FEATS (N_FEATS),
        .FEAT_W  (FEAT_W),
        .LEAF_W  (LEAF_W),
        .NODE_W  (64),
        .ADDR_W  (ADDR_W)
    ) dut (
        .clk       (clk),
        .rst_n     (rst_n),
        .start     (trav_start),
        .tree_base (tree_base),
        .features  (features),
        .node_addr (node_addr),
        .node_data (node_data),
        .done      (trav_done),
        .leaf_value(leaf_value)
    );

    // --- Scoreboard ---------------------------------------------------------
    int pass_cnt = 0, fail_cnt = 0;

    task automatic check(input string name,
                         input int got, input int expected);
        if (got === expected) begin
            pass_cnt++;
            $display("  PASS %s: %0d", name, got);
        end else begin
            fail_cnt++;
            $display("  FAIL %s: expected %0d, got %0d", name, expected, got);
        end
    endtask

    // --- Run one traversal --------------------------------------------------
    task automatic run_tree(input logic [ADDR_W-1:0] base,
                            input logic signed [FEAT_W-1:0] f [N_FEATS],
                            input string label,
                            input int expected_leaf);
        int timeout;
        // Set features
        for (int i = 0; i < N_FEATS; i++)
            features[i] = f[i];

        // Pulse start
        @(posedge clk); #1;
        tree_base  = base;
        trav_start = 1;
        @(posedge clk); #1;
        trav_start = 0;

        // Wait for done
        timeout = 0;
        while (!trav_done && timeout < 100) begin
            @(posedge clk); #1;
            timeout++;
        end
        if (timeout >= 100) begin
            $display("  FAIL %s: TIMEOUT", label);
            fail_cnt++;
            return;
        end

        check(label, $signed(leaf_value), expected_leaf);
    endtask

    // --- Helper: build feature vector with sparse assignments ---------------
    function automatic void set_feats(
        output logic signed [FEAT_W-1:0] f [N_FEATS],
        input int idx0, input int val0,
        input int idx1 = -1, input int val1 = 0,
        input int idx2 = -1, input int val2 = 0,
        input int idx3 = -1, input int val3 = 0,
        input int idx4 = -1, input int val4 = 0
    );
        for (int i = 0; i < N_FEATS; i++) f[i] = 0;
        f[idx0] = FEAT_W'(val0);
        if (idx1 >= 0) f[idx1] = FEAT_W'(val1);
        if (idx2 >= 0) f[idx2] = FEAT_W'(val2);
        if (idx3 >= 0) f[idx3] = FEAT_W'(val3);
        if (idx4 >= 0) f[idx4] = FEAT_W'(val4);
    endfunction

    // --- Main test sequence -------------------------------------------------
    logic signed [FEAT_W-1:0] fv [N_FEATS];

    initial begin
        $display("=== tb_tree_traversal ===");
        rst_n      = 0;
        trav_start = 0;
        tree_base  = 0;
        for (int i = 0; i < N_FEATS; i++) features[i] = 0;

        repeat (4) @(posedge clk);
        rst_n = 1;
        @(posedge clk); #1;

        // ----------------------------------------------------------------
        // Tree 0 tests (base = 0)
        // ----------------------------------------------------------------
        $display("--- Tree 0 (base=0) ---");

        // TC0: feat[0]=32(0.25) <=64 → L=1; feat[1]=-96(-0.75) <=-64 → L=3 → leaf 819
        set_feats(fv, 0, 32, 1, -96);
        run_tree(4'd0, fv, "T0_LL", 819);

        // TC1: feat[0]=32 <=64 → L=1; feat[1]=0(0.0) >-64 → R=4 → leaf -410
        set_feats(fv, 0, 32, 1, 0);
        run_tree(4'd0, fv, "T0_LR", -410);

        // TC2: feat[0]=128(1.0) >64 → R=2; feat[2]=64(0.5) <=128 → L=5 → leaf 1638
        set_feats(fv, 0, 128, 2, 64);
        run_tree(4'd0, fv, "T0_RL", 1638);

        // TC3: feat[0]=128 >64 → R=2; feat[2]=256(2.0) >128 → R=6 → leaf -819
        set_feats(fv, 0, 128, 2, 256);
        run_tree(4'd0, fv, "T0_RR", -819);

        // ----------------------------------------------------------------
        // Tree 1 tests (base = 7)
        // ----------------------------------------------------------------
        $display("--- Tree 1 (base=7) ---");

        // TC4: feat[3]=-128(-1.0) <=0 → L=1 → leaf 410
        set_feats(fv, 3, -128);
        run_tree(4'd7, fv, "T1_L", 410);

        // TC5: feat[3]=64(0.5) >0 → R=2; feat[4]=128(1.0) >64 → R=4 → leaf 246
        set_feats(fv, 3, 64, 4, 128);
        run_tree(4'd7, fv, "T1_RR", 246);

        // TC6: feat[3]=64 >0 → R=2; feat[4]=32(0.25) <=64 → L=3 → leaf -164
        set_feats(fv, 3, 64, 4, 32);
        run_tree(4'd7, fv, "T1_RL", -164);

        // ----------------------------------------------------------------
        $display("=== Results: %0d passed, %0d failed ===", pass_cnt, fail_cnt);
        if (fail_cnt == 0) $display("ALL TESTS PASSED");
        $finish;
    end

endmodule
