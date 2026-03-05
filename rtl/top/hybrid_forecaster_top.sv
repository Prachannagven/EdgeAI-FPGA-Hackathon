// ============================================================================
// hybrid_forecaster_top.sv — Phase 5 System Integration Top-Level
// ============================================================================
// Structural wrapper connecting the three inference engines:
//   1. aug_feature_top  — 42 INT16 Q8.7 features from raw power samples
//   2. light_tcn_top    — INT8 TCN neural branch (repr + predictions)
//   3. tree_ensemble_top — HistGBR tree evaluation (1 instance, 6 horizons)
//
// The module provides feature combination logic (42 aug + 64 repr → 106 INT16)
// and a sample counter for window management. Tree BRAM reload and sequencing
// is controlled externally (testbench or PS via AXI-Lite).
//
// Data flow per window:
//   1. PS feeds 50 (sample, x_nn, timestamp) strobes
//   2. aug_feature_top produces 42 rolling features per sample
//   3. light_tcn_top buffers 50 samples, fires inference_done
//   4. Feature combination: tree_features = aug[42] ++ repr[64] (sign-ext)
//   5. External logic loads tree BRAM per horizon, asserts tree_start
//   6. tree_ensemble_top evaluates, asserts tree_done + prediction
//   7. Repeat steps 5-6 for all 6 horizons
//   8. Assert clear_window to reset for next 50-sample window
// ============================================================================

module hybrid_forecaster_top #(
    parameter int SEQ_LEN      = 50,
    parameter int HIDDEN       = 16,
    parameter int K            = 3,
    parameter int REPR_DIM     = 64,
    parameter int FNN_HIDDEN   = 128,
    parameter int N_AUG        = 42,
    parameter int N_HEADS      = 6,
    parameter int HEAD_DIM     = 16,
    parameter int TREE_ADDR_W  = 15,
    parameter int N_TREES_MAX  = 300,
    parameter int N_FEATS_TREE = N_AUG + REPR_DIM,  // 106
    parameter int FEAT_W       = 16,
    parameter int LEAF_W       = 16,
    parameter int ACC_W        = 32
)(
    input  logic                             clk,
    input  logic                             rst_n,

    // ── Sample input from PS ─────────────────────────────────────────────
    input  logic signed [15:0]               sample_in,      // INT16 Q8.7 raw power
    input  logic signed  [7:0]               x_nn_in,        // INT8 standardised
    input  logic                             sample_valid,
    input  logic [4:0]                       hour,
    input  logic [5:0]                       minute,
    input  logic [2:0]                       day_of_week,
    input  logic [3:0]                       month,

    // ── Pre-quantised INT8 aug features for neural branch ────────────────
    input  logic signed [7:0]                aug_feats_nn [N_AUG],

    // ── TCN Backbone weights (Block 0–2) ─────────────────────────────────
    input  logic signed [7:0]  b0_conv1_w [HIDDEN][3][K],
    input  logic signed [7:0]  b0_conv1_b [HIDDEN],
    input  logic signed [7:0]  b0_conv2_w [HIDDEN][HIDDEN][K],
    input  logic signed [7:0]  b0_conv2_b [HIDDEN],
    input  logic signed [7:0]  b0_skip_w  [HIDDEN][3],
    input  logic signed [7:0]  b0_skip_b  [HIDDEN],
    input  logic signed [7:0]  b0_n1_g [HIDDEN], input logic signed [7:0] b0_n1_b [HIDDEN],
    input  logic signed [7:0]  b0_n2_g [HIDDEN], input logic signed [7:0] b0_n2_b [HIDDEN],

    input  logic signed [7:0]  b1_conv1_w [HIDDEN][HIDDEN][K],
    input  logic signed [7:0]  b1_conv1_b [HIDDEN],
    input  logic signed [7:0]  b1_conv2_w [HIDDEN][HIDDEN][K],
    input  logic signed [7:0]  b1_conv2_b [HIDDEN],
    input  logic signed [7:0]  b1_skip_w  [HIDDEN][HIDDEN],
    input  logic signed [7:0]  b1_skip_b  [HIDDEN],
    input  logic signed [7:0]  b1_n1_g [HIDDEN], input logic signed [7:0] b1_n1_b [HIDDEN],
    input  logic signed [7:0]  b1_n2_g [HIDDEN], input logic signed [7:0] b1_n2_b [HIDDEN],

    input  logic signed [7:0]  b2_conv1_w [HIDDEN][HIDDEN][K],
    input  logic signed [7:0]  b2_conv1_b [HIDDEN],
    input  logic signed [7:0]  b2_conv2_w [HIDDEN][HIDDEN][K],
    input  logic signed [7:0]  b2_conv2_b [HIDDEN],
    input  logic signed [7:0]  b2_skip_w  [HIDDEN][HIDDEN],
    input  logic signed [7:0]  b2_skip_b  [HIDDEN],
    input  logic signed [7:0]  b2_n1_g [HIDDEN], input logic signed [7:0] b2_n1_b [HIDDEN],
    input  logic signed [7:0]  b2_n2_g [HIDDEN], input logic signed [7:0] b2_n2_b [HIDDEN],

    // ── Trunk weights ────────────────────────────────────────────────────
    input  logic signed [7:0]  trunk_l1_w [FNN_HIDDEN][HIDDEN*8 + 2 + N_AUG],
    input  logic signed [7:0]  trunk_l1_b [FNN_HIDDEN],
    input  logic signed [7:0]  trunk_ln1_g [FNN_HIDDEN],
    input  logic signed [7:0]  trunk_ln1_b [FNN_HIDDEN],
    input  logic signed [7:0]  trunk_l2_w [REPR_DIM][FNN_HIDDEN],
    input  logic signed [7:0]  trunk_l2_b [REPR_DIM],
    input  logic signed [7:0]  trunk_ln2_g [REPR_DIM],
    input  logic signed [7:0]  trunk_ln2_b [REPR_DIM],

    // ── Prediction head weights ──────────────────────────────────────────
    input  logic signed [7:0]  head_l1_w [N_HEADS][HEAD_DIM][REPR_DIM],
    input  logic signed [7:0]  head_l1_b [N_HEADS][HEAD_DIM],
    input  logic signed [7:0]  head_ln_g [N_HEADS][HEAD_DIM],
    input  logic signed [7:0]  head_ln_b [N_HEADS][HEAD_DIM],
    input  logic signed [7:0]  head_l2_w [N_HEADS][1][HEAD_DIM],
    input  logic signed [7:0]  head_l2_b [N_HEADS][1],

    // ── Tree BRAM write ports (for per-horizon reload) ───────────────────
    input  logic                             tree_node_wr_en,
    input  logic [TREE_ADDR_W-1:0]           tree_node_wr_addr,
    input  logic [63:0]                      tree_node_wr_data,
    input  logic                             tree_offset_wr_en,
    input  logic [$clog2(N_TREES_MAX+1)-1:0] tree_offset_wr_addr,
    input  logic [TREE_ADDR_W-1:0]           tree_offset_wr_data,

    // ── Tree control ─────────────────────────────────────────────────────
    input  logic                             tree_start,
    input  logic [$clog2(N_TREES_MAX+1)-1:0] tree_n_trees,
    input  logic signed [ACC_W-1:0]          tree_baseline,

    // ── Window control ───────────────────────────────────────────────────
    input  logic                             clear_window,

    // ══ Outputs ══════════════════════════════════════════════════════════

    // Aug features (latest snapshot from aug_feature_top)
    output logic signed [15:0]               aug_features [N_AUG],
    output logic                             aug_feat_valid,

    // Neural branch outputs
    output logic signed [7:0]                repr_out [REPR_DIM],
    output logic signed [7:0]                neural_preds [N_HEADS],
    output logic                             neural_done,

    // Combined 106-element feature vector for trees
    output logic signed [FEAT_W-1:0]         tree_features [N_FEATS_TREE],

    // Tree ensemble output
    output logic signed [ACC_W-1:0]          tree_prediction,
    output logic                             tree_done,

    // Status
    output logic [$clog2(SEQ_LEN+1)-1:0]    window_count
);

    // ═══════════════════════════════════════════════════════════════════════
    // Sample counter (tracks how many samples received in current window)
    // ═══════════════════════════════════════════════════════════════════════
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            window_count <= '0;
        else if (clear_window)
            window_count <= '0;
        else if (sample_valid && window_count < SEQ_LEN[($clog2(SEQ_LEN+1)-1):0])
            window_count <= window_count + 1;
    end

    // ═══════════════════════════════════════════════════════════════════════
    // 1. Augmented Feature Extraction (INT16 Q8.7)
    // ═══════════════════════════════════════════════════════════════════════
    aug_feature_top #(
        .WIDTH     (16),
        .FRAC_BITS (7),
        .BUF_DEPTH (1440),
        .N_FEATS   (N_AUG)
    ) u_aug (
        .clk          (clk),
        .rst_n        (rst_n),
        .sample       (sample_in),
        .sample_valid (sample_valid),
        .hour         (hour),
        .minute       (minute),
        .day_of_week  (day_of_week),
        .month        (month),
        .features     (aug_features),
        .feat_valid   (aug_feat_valid)
    );

    // ═══════════════════════════════════════════════════════════════════════
    // 2. Light TCN Neural Branch (INT8)
    // ═══════════════════════════════════════════════════════════════════════
    logic signed [7:0] repr_internal [REPR_DIM];
    logic signed [7:0] preds_internal [N_HEADS];
    logic              neural_done_int;

    light_tcn_top #(
        .SEQ_LEN    (SEQ_LEN),
        .HIDDEN     (HIDDEN),
        .K          (K),
        .REPR_DIM   (REPR_DIM),
        .FNN_HIDDEN (FNN_HIDDEN),
        .N_AUG      (N_AUG),
        .N_HEADS    (N_HEADS),
        .HEAD_DIM   (HEAD_DIM)
    ) u_tcn (
        .clk          (clk),
        .rst_n        (rst_n),
        .x_in         (x_nn_in),
        .x_valid      (sample_valid),
        .clear_window (clear_window),
        .aug_feats    (aug_feats_nn),
        // Block 0
        .b0_conv1_w(b0_conv1_w), .b0_conv1_b(b0_conv1_b),
        .b0_conv2_w(b0_conv2_w), .b0_conv2_b(b0_conv2_b),
        .b0_skip_w(b0_skip_w),   .b0_skip_b(b0_skip_b),
        .b0_n1_g(b0_n1_g), .b0_n1_b(b0_n1_b),
        .b0_n2_g(b0_n2_g), .b0_n2_b(b0_n2_b),
        // Block 1
        .b1_conv1_w(b1_conv1_w), .b1_conv1_b(b1_conv1_b),
        .b1_conv2_w(b1_conv2_w), .b1_conv2_b(b1_conv2_b),
        .b1_skip_w(b1_skip_w),   .b1_skip_b(b1_skip_b),
        .b1_n1_g(b1_n1_g), .b1_n1_b(b1_n1_b),
        .b1_n2_g(b1_n2_g), .b1_n2_b(b1_n2_b),
        // Block 2
        .b2_conv1_w(b2_conv1_w), .b2_conv1_b(b2_conv1_b),
        .b2_conv2_w(b2_conv2_w), .b2_conv2_b(b2_conv2_b),
        .b2_skip_w(b2_skip_w),   .b2_skip_b(b2_skip_b),
        .b2_n1_g(b2_n1_g), .b2_n1_b(b2_n1_b),
        .b2_n2_g(b2_n2_g), .b2_n2_b(b2_n2_b),
        // Trunk
        .trunk_l1_w(trunk_l1_w), .trunk_l1_b(trunk_l1_b),
        .trunk_ln1_g(trunk_ln1_g), .trunk_ln1_b(trunk_ln1_b),
        .trunk_l2_w(trunk_l2_w), .trunk_l2_b(trunk_l2_b),
        .trunk_ln2_g(trunk_ln2_g), .trunk_ln2_b(trunk_ln2_b),
        // Heads
        .head_l1_w(head_l1_w), .head_l1_b(head_l1_b),
        .head_ln_g(head_ln_g), .head_ln_b(head_ln_b),
        .head_l2_w(head_l2_w), .head_l2_b(head_l2_b),
        // Outputs
        .pred_out(preds_internal),
        .repr_out(repr_internal),
        .inference_done(neural_done_int)
    );

    assign repr_out     = repr_internal;
    assign neural_preds = preds_internal;
    assign neural_done  = neural_done_int;

    // ═══════════════════════════════════════════════════════════════════════
    // 3. Feature Combination: 42 aug (INT16) + 64 repr (INT8→INT16) = 106
    // ═══════════════════════════════════════════════════════════════════════
    always_comb begin
        // First 42: augmented features (already INT16 Q8.7)
        for (int i = 0; i < N_AUG; i++)
            tree_features[i] = aug_features[i];
        // Next 64: repr sign-extended from INT8 to INT16
        for (int i = 0; i < REPR_DIM; i++)
            tree_features[N_AUG + i] = {{8{repr_internal[i][7]}}, repr_internal[i]};
    end

    // ═══════════════════════════════════════════════════════════════════════
    // 4. Tree Ensemble (1 instance, reloaded per horizon)
    // ═══════════════════════════════════════════════════════════════════════
    localparam int TREE_IDX_W = $clog2(N_TREES_MAX + 1);

    tree_ensemble_top #(
        .ADDR_W      (TREE_ADDR_W),
        .N_TREES_MAX (N_TREES_MAX),
        .N_FEATS     (N_FEATS_TREE),
        .FEAT_W      (FEAT_W),
        .LEAF_W      (LEAF_W),
        .ACC_W       (ACC_W),
        .NODE_FILE   (""),
        .OFFSET_FILE ("")
    ) u_tree (
        .clk             (clk),
        .rst_n           (rst_n),
        .features        (tree_features),
        .start           (tree_start),
        .n_trees         (tree_n_trees),
        .baseline        (tree_baseline),
        .node_wr_en      (tree_node_wr_en),
        .node_wr_addr    (tree_node_wr_addr),
        .node_wr_data    (tree_node_wr_data),
        .offset_wr_en    (tree_offset_wr_en),
        .offset_wr_addr  (tree_offset_wr_addr),
        .offset_wr_data  (tree_offset_wr_data),
        .done            (tree_done),
        .prediction      (tree_prediction)
    );

endmodule
