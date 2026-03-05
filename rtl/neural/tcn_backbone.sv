// ============================================================================
// tcn_backbone.sv — 3-Block TCN Backbone (INT8)
// ============================================================================
// Chains three TCNBlocks with exponential dilation: 1, 2, 4
//   Block 0: IN_CH(3) → HIDDEN(16), dilation=1
//   Block 1: HIDDEN(16) → HIDDEN(16), dilation=2
//   Block 2: HIDDEN(16) → HIDDEN(16), dilation=4
//
// Receptive field ≈ 29 steps with kernel_size=3.
//
// Streaming interface: one timestep per clock, 3-stage pipeline.
// Total latency: 3 blocks × 3 cycles/block = 9 cycles.
// ============================================================================

module tcn_backbone #(
    parameter int IN_CH  = 3,
    parameter int HIDDEN = 16,
    parameter int K      = 3,
    // Per-block fixed-point shifts derived from activation calibration.
    parameter int B0_FRAC1 = 4,
    parameter int B0_FRAC2 = 6,
    parameter int B0_FRAC_SKIP = 4,
    parameter int B1_FRAC1 = 5,
    parameter int B1_FRAC2 = 6,
    parameter int B1_FRAC_SKIP = 5,
    parameter int B2_FRAC1 = 5,
    parameter int B2_FRAC2 = 6,
    parameter int B2_FRAC_SKIP = 5
)(
    input  logic                        clk,
    input  logic                        rst_n,

    // Input: 3-channel augmented data
    input  logic signed [7:0]           x_in   [IN_CH],
    input  logic                        x_valid,

    // ── Block 0 weights (IN_CH → HIDDEN, dil=1) ─────────────────────────
    input  logic signed [7:0]           b0_conv1_w [HIDDEN][IN_CH][K],
    input  logic signed [7:0]           b0_conv1_b [HIDDEN],
    input  logic signed [7:0]           b0_conv2_w [HIDDEN][HIDDEN][K],
    input  logic signed [7:0]           b0_conv2_b [HIDDEN],
    input  logic signed [7:0]           b0_skip_w  [HIDDEN][IN_CH],
    input  logic signed [7:0]           b0_skip_b  [HIDDEN],
    input  logic signed [7:0]           b0_n1_g [HIDDEN],
    input  logic signed [7:0]           b0_n1_b [HIDDEN],
    input  logic signed [7:0]           b0_n2_g [HIDDEN],
    input  logic signed [7:0]           b0_n2_b [HIDDEN],

    // ── Block 1 weights (HIDDEN → HIDDEN, dil=2) ────────────────────────
    input  logic signed [7:0]           b1_conv1_w [HIDDEN][HIDDEN][K],
    input  logic signed [7:0]           b1_conv1_b [HIDDEN],
    input  logic signed [7:0]           b1_conv2_w [HIDDEN][HIDDEN][K],
    input  logic signed [7:0]           b1_conv2_b [HIDDEN],
    input  logic signed [7:0]           b1_skip_w  [HIDDEN][HIDDEN],
    input  logic signed [7:0]           b1_skip_b  [HIDDEN],
    input  logic signed [7:0]           b1_n1_g [HIDDEN],
    input  logic signed [7:0]           b1_n1_b [HIDDEN],
    input  logic signed [7:0]           b1_n2_g [HIDDEN],
    input  logic signed [7:0]           b1_n2_b [HIDDEN],

    // ── Block 2 weights (HIDDEN → HIDDEN, dil=4) ────────────────────────
    input  logic signed [7:0]           b2_conv1_w [HIDDEN][HIDDEN][K],
    input  logic signed [7:0]           b2_conv1_b [HIDDEN],
    input  logic signed [7:0]           b2_conv2_w [HIDDEN][HIDDEN][K],
    input  logic signed [7:0]           b2_conv2_b [HIDDEN],
    input  logic signed [7:0]           b2_skip_w  [HIDDEN][HIDDEN],
    input  logic signed [7:0]           b2_skip_b  [HIDDEN],
    input  logic signed [7:0]           b2_n1_g [HIDDEN],
    input  logic signed [7:0]           b2_n1_b [HIDDEN],
    input  logic signed [7:0]           b2_n2_g [HIDDEN],
    input  logic signed [7:0]           b2_n2_b [HIDDEN],

    // Output: HIDDEN channels per timestep
    output logic signed [7:0]           y_out  [HIDDEN],
    output logic                        y_valid
);

    // ── Block 0 → Block 1 interconnect ───────────────────────────────────
    logic signed [7:0] b0_out [HIDDEN];
    logic               b0_valid;

    tcn_block #(
        .IN_CH(IN_CH), .OUT_CH(HIDDEN), .K(K), .DIL(1),
        .FRAC_BITS1(B0_FRAC1), .FRAC_BITS2(B0_FRAC2), .FRAC_SKIP(B0_FRAC_SKIP)
    ) u_block0 (
        .clk(clk), .rst_n(rst_n),
        .x_in(x_in), .x_valid(x_valid),
        .conv1_weight(b0_conv1_w), .conv1_bias(b0_conv1_b),
        .conv2_weight(b0_conv2_w), .conv2_bias(b0_conv2_b),
        .skip_weight(b0_skip_w), .skip_bias(b0_skip_b),
        .norm1_gamma(b0_n1_g), .norm1_beta(b0_n1_b),
        .norm2_gamma(b0_n2_g), .norm2_beta(b0_n2_b),
        .y_out(b0_out), .y_valid(b0_valid)
    );

    // ── Block 1 → Block 2 interconnect ───────────────────────────────────
    logic signed [7:0] b1_out [HIDDEN];
    logic               b1_valid;

    tcn_block #(
        .IN_CH(HIDDEN), .OUT_CH(HIDDEN), .K(K), .DIL(2),
        .FRAC_BITS1(B1_FRAC1), .FRAC_BITS2(B1_FRAC2), .FRAC_SKIP(B1_FRAC_SKIP)
    ) u_block1 (
        .clk(clk), .rst_n(rst_n),
        .x_in(b0_out), .x_valid(b0_valid),
        .conv1_weight(b1_conv1_w), .conv1_bias(b1_conv1_b),
        .conv2_weight(b1_conv2_w), .conv2_bias(b1_conv2_b),
        .skip_weight(b1_skip_w), .skip_bias(b1_skip_b),
        .norm1_gamma(b1_n1_g), .norm1_beta(b1_n1_b),
        .norm2_gamma(b1_n2_g), .norm2_beta(b1_n2_b),
        .y_out(b1_out), .y_valid(b1_valid)
    );

    // ── Block 2 → output ─────────────────────────────────────────────────
    tcn_block #(
        .IN_CH(HIDDEN), .OUT_CH(HIDDEN), .K(K), .DIL(4),
        .FRAC_BITS1(B2_FRAC1), .FRAC_BITS2(B2_FRAC2), .FRAC_SKIP(B2_FRAC_SKIP)
    ) u_block2 (
        .clk(clk), .rst_n(rst_n),
        .x_in(b1_out), .x_valid(b1_valid),
        .conv1_weight(b2_conv1_w), .conv1_bias(b2_conv1_b),
        .conv2_weight(b2_conv2_w), .conv2_bias(b2_conv2_b),
        .skip_weight(b2_skip_w), .skip_bias(b2_skip_b),
        .norm1_gamma(b2_n1_g), .norm1_beta(b2_n1_b),
        .norm2_gamma(b2_n2_g), .norm2_beta(b2_n2_b),
        .y_out(y_out), .y_valid(y_valid)
    );

endmodule
