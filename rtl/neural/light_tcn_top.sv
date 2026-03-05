// ============================================================================
// light_tcn_top.sv — LightTCN Full Inference Top-Level (INT8)
// ============================================================================
// Complete neural branch matching PyTorch LightTCN:
//
//   1. input_augment:  x(1ch) → [x, Δ, Δ²] (3ch)    [streaming, 1-cycle latency]
//   2. tcn_backbone:   3ch → 16ch, 3 TCN blocks       [streaming, 9-cycle latency]
//   3. multiscale_pool: buffer 50 steps, 4-scale pool  [batch: done after SEQ_LEN steps]
//   4. fusion:         pool(128) + shortcut(2) + aug(42) = 172
//   5. trunk:          172 → 128 → 64                  [2-cycle latency]
//   6. heads:          64 → 6 predictions              [2-cycle latency]
//
// Interface:
//   - Streaming input: one scalar x sample per clock (x_in, x_valid)
//   - aug_feats: 42-element vector provided by PS before inference
//   - After SEQ_LEN valid samples, pooling completes and triggers
//     trunk+heads in a single-shot pipeline (4 more cycles)
//   - pred_out: 6 INT8 predictions, repr_out: 64 INT8 repr
//   - inference_done pulses for 1 cycle when pred_out is valid
//
// Total latency: SEQ_LEN + 1(augment) + 9(backbone pipeline fill) + 4(trunk+heads)
//                ≈ SEQ_LEN + 14 cycles from first x_valid to inference_done
// ============================================================================

module light_tcn_top #(
    parameter int SEQ_LEN    = 50,
    parameter int HIDDEN     = 16,
    parameter int K          = 3,
    parameter int REPR_DIM   = 64,
    parameter int FNN_HIDDEN = 128,
    parameter int N_AUG      = 42,
    parameter int N_HEADS    = 6,
    parameter int HEAD_DIM   = 16,
    // Per-layer shifts from calibration-guided fixed-point schedule.
    parameter int TRUNK_FRAC1 = 4,
    parameter int TRUNK_FRAC2 = 6,
    parameter int HEAD_FRAC1  = 5,
    parameter int HEAD_FRAC2  = 7
)(
    input  logic                        clk,
    input  logic                        rst_n,

    // ── Streaming input ──────────────────────────────────────────────────
    input  logic signed [7:0]           x_in,
    input  logic                        x_valid,

    // ── Window control ───────────────────────────────────────────────────
    input  logic                        clear_window,

    // ── Augmented features from PS (static during inference) ─────────────
    input  logic signed [7:0]           aug_feats [N_AUG],

    // ── TCN Backbone weights (Block 0–2) ─────────────────────────────────
    input  logic signed [7:0]           b0_conv1_w [HIDDEN][3][K],
    input  logic signed [7:0]           b0_conv1_b [HIDDEN],
    input  logic signed [7:0]           b0_conv2_w [HIDDEN][HIDDEN][K],
    input  logic signed [7:0]           b0_conv2_b [HIDDEN],
    input  logic signed [7:0]           b0_skip_w  [HIDDEN][3],
    input  logic signed [7:0]           b0_skip_b  [HIDDEN],
    input  logic signed [7:0]           b0_n1_g [HIDDEN], b0_n1_b [HIDDEN],
    input  logic signed [7:0]           b0_n2_g [HIDDEN], b0_n2_b [HIDDEN],

    input  logic signed [7:0]           b1_conv1_w [HIDDEN][HIDDEN][K],
    input  logic signed [7:0]           b1_conv1_b [HIDDEN],
    input  logic signed [7:0]           b1_conv2_w [HIDDEN][HIDDEN][K],
    input  logic signed [7:0]           b1_conv2_b [HIDDEN],
    input  logic signed [7:0]           b1_skip_w  [HIDDEN][HIDDEN],
    input  logic signed [7:0]           b1_skip_b  [HIDDEN],
    input  logic signed [7:0]           b1_n1_g [HIDDEN], b1_n1_b [HIDDEN],
    input  logic signed [7:0]           b1_n2_g [HIDDEN], b1_n2_b [HIDDEN],

    input  logic signed [7:0]           b2_conv1_w [HIDDEN][HIDDEN][K],
    input  logic signed [7:0]           b2_conv1_b [HIDDEN],
    input  logic signed [7:0]           b2_conv2_w [HIDDEN][HIDDEN][K],
    input  logic signed [7:0]           b2_conv2_b [HIDDEN],
    input  logic signed [7:0]           b2_skip_w  [HIDDEN][HIDDEN],
    input  logic signed [7:0]           b2_skip_b  [HIDDEN],
    input  logic signed [7:0]           b2_n1_g [HIDDEN], b2_n1_b [HIDDEN],
    input  logic signed [7:0]           b2_n2_g [HIDDEN], b2_n2_b [HIDDEN],

    // ── Trunk weights ────────────────────────────────────────────────────
    input  logic signed [7:0]           trunk_l1_w [FNN_HIDDEN][HIDDEN*8 + 2 + N_AUG],
    input  logic signed [7:0]           trunk_l1_b [FNN_HIDDEN],
    input  logic signed [7:0]           trunk_ln1_g [FNN_HIDDEN],
    input  logic signed [7:0]           trunk_ln1_b [FNN_HIDDEN],
    input  logic signed [7:0]           trunk_l2_w [REPR_DIM][FNN_HIDDEN],
    input  logic signed [7:0]           trunk_l2_b [REPR_DIM],
    input  logic signed [7:0]           trunk_ln2_g [REPR_DIM],
    input  logic signed [7:0]           trunk_ln2_b [REPR_DIM],

    // ── Prediction head weights ──────────────────────────────────────────
    input  logic signed [7:0]           head_l1_w [N_HEADS][HEAD_DIM][REPR_DIM],
    input  logic signed [7:0]           head_l1_b [N_HEADS][HEAD_DIM],
    input  logic signed [7:0]           head_ln_g [N_HEADS][HEAD_DIM],
    input  logic signed [7:0]           head_ln_b [N_HEADS][HEAD_DIM],
    input  logic signed [7:0]           head_l2_w [N_HEADS][1][HEAD_DIM],
    input  logic signed [7:0]           head_l2_b [N_HEADS][1],

    // ── Outputs ──────────────────────────────────────────────────────────
    output logic signed [7:0]           pred_out [N_HEADS],
    output logic signed [7:0]           repr_out [REPR_DIM],
    output logic                        inference_done
);

    localparam int POOL_DIM = HIDDEN * 8;  // 128
    localparam int FNN_IN   = POOL_DIM + 2 + N_AUG;  // 172

    // ═══════════════════════════════════════════════════════════════════════
    // Stage 1: Input Augmentation
    // ═══════════════════════════════════════════════════════════════════════
    logic signed [7:0] aug_out [3];
    logic               aug_valid;

    input_augment u_augment (
        .clk(clk), .rst_n(rst_n),
        .x_in(x_in), .x_valid(x_valid),
        .ch0_out(aug_out[0]), .ch1_out(aug_out[1]), .ch2_out(aug_out[2]),
        .out_valid(aug_valid)
    );

    // Capture last augmented values for shortcut (x[-1], Δ[-1])
    logic signed [7:0] last_x, last_d1;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            last_x  <= 8'sd0;
            last_d1 <= 8'sd0;
        end else if (aug_valid) begin
            last_x  <= aug_out[0];
            last_d1 <= aug_out[1];
        end
    end

    // ═══════════════════════════════════════════════════════════════════════
    // Stage 2: TCN Backbone
    // ═══════════════════════════════════════════════════════════════════════
    logic signed [7:0] bb_out [HIDDEN];
    logic               bb_valid;

    tcn_backbone #(
        .IN_CH(3), .HIDDEN(HIDDEN), .K(K),
        .B0_FRAC1(4), .B0_FRAC2(6), .B0_FRAC_SKIP(4),
        .B1_FRAC1(5), .B1_FRAC2(6), .B1_FRAC_SKIP(5),
        .B2_FRAC1(5), .B2_FRAC2(6), .B2_FRAC_SKIP(5)
    ) u_backbone (
        .clk(clk), .rst_n(rst_n),
        .x_in(aug_out), .x_valid(aug_valid),
        .b0_conv1_w(b0_conv1_w), .b0_conv1_b(b0_conv1_b),
        .b0_conv2_w(b0_conv2_w), .b0_conv2_b(b0_conv2_b),
        .b0_skip_w(b0_skip_w), .b0_skip_b(b0_skip_b),
        .b0_n1_g(b0_n1_g), .b0_n1_b(b0_n1_b),
        .b0_n2_g(b0_n2_g), .b0_n2_b(b0_n2_b),
        .b1_conv1_w(b1_conv1_w), .b1_conv1_b(b1_conv1_b),
        .b1_conv2_w(b1_conv2_w), .b1_conv2_b(b1_conv2_b),
        .b1_skip_w(b1_skip_w), .b1_skip_b(b1_skip_b),
        .b1_n1_g(b1_n1_g), .b1_n1_b(b1_n1_b),
        .b1_n2_g(b1_n2_g), .b1_n2_b(b1_n2_b),
        .b2_conv1_w(b2_conv1_w), .b2_conv1_b(b2_conv1_b),
        .b2_conv2_w(b2_conv2_w), .b2_conv2_b(b2_conv2_b),
        .b2_skip_w(b2_skip_w), .b2_skip_b(b2_skip_b),
        .b2_n1_g(b2_n1_g), .b2_n1_b(b2_n1_b),
        .b2_n2_g(b2_n2_g), .b2_n2_b(b2_n2_b),
        .y_out(bb_out), .y_valid(bb_valid)
    );

    // ═══════════════════════════════════════════════════════════════════════
    // Stage 3: Multi-Scale Pooling
    // ═══════════════════════════════════════════════════════════════════════
    logic signed [7:0] pool_out [POOL_DIM];
    logic               pool_done;

    multiscale_pool #(
        .CH(HIDDEN), .SEQ_LEN(SEQ_LEN), .LAST_K(5), .WIN1(10), .WIN2(20)
    ) u_pool (
        .clk(clk), .rst_n(rst_n), .clear(clear_window),
        .x_in(bb_out), .x_valid(bb_valid),
        .pool_out(pool_out), .done(pool_done)
    );

    // ═══════════════════════════════════════════════════════════════════════
    // Stage 4: Fusion — pool(128) + shortcut(2) + aug_feats(42) = 172
    // ═══════════════════════════════════════════════════════════════════════
    logic signed [7:0] fused [FNN_IN];
    logic               fused_valid;

    // Single-cycle trigger: detect rising edge of pool_done
    logic pool_done_d;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            pool_done_d <= 1'b0;
        else if (clear_window)
            pool_done_d <= 1'b0;
        else
            pool_done_d <= pool_done;
    end

    wire pool_done_pulse = pool_done & ~pool_done_d;

    // Assemble fused vector combinationally
    always_comb begin
        for (int i = 0; i < POOL_DIM; i++)
            fused[i] = pool_out[i];
        fused[POOL_DIM]     = last_x;
        fused[POOL_DIM + 1] = last_d1;
        for (int i = 0; i < N_AUG; i++)
            fused[POOL_DIM + 2 + i] = aug_feats[i];
    end

    assign fused_valid = pool_done_pulse;

    // ═══════════════════════════════════════════════════════════════════════
    // Stage 5: Trunk — fused(172) → repr(64)
    // ═══════════════════════════════════════════════════════════════════════
    logic signed [7:0] repr_internal [REPR_DIM];
    logic               repr_valid_int;

    trunk #(
        .FNN_IN(FNN_IN), .FNN_HIDDEN(FNN_HIDDEN), .REPR_DIM(REPR_DIM),
        .FRAC1(TRUNK_FRAC1), .FRAC2(TRUNK_FRAC2)
    ) u_trunk (
        .clk(clk), .rst_n(rst_n),
        .x_in(fused), .x_valid(fused_valid),
        .l1_weight(trunk_l1_w), .l1_bias(trunk_l1_b),
        .ln1_gamma(trunk_ln1_g), .ln1_beta(trunk_ln1_b),
        .l2_weight(trunk_l2_w), .l2_bias(trunk_l2_b),
        .ln2_gamma(trunk_ln2_g), .ln2_beta(trunk_ln2_b),
        .repr_out(repr_internal), .repr_valid(repr_valid_int)
    );

    assign repr_out = repr_internal;

    // ═══════════════════════════════════════════════════════════════════════
    // Stage 6: Prediction Heads — repr(64) → pred(6)
    // ═══════════════════════════════════════════════════════════════════════
    prediction_heads #(
        .N_HEADS(N_HEADS), .REPR_DIM(REPR_DIM), .HEAD_DIM(HEAD_DIM),
        .FRAC1(HEAD_FRAC1), .FRAC2(HEAD_FRAC2)
    ) u_heads (
        .clk(clk), .rst_n(rst_n),
        .repr_in(repr_internal), .repr_valid(repr_valid_int),
        .h_l1_w(head_l1_w), .h_l1_b(head_l1_b),
        .h_ln_g(head_ln_g), .h_ln_b(head_ln_b),
        .h_l2_w(head_l2_w), .h_l2_b(head_l2_b),
        .pred_out(pred_out), .pred_valid(inference_done)
    );

endmodule
