// ============================================================================
// fnn_head.sv — 3-layer feed-forward network head
// ============================================================================
// Implements FNNHead from tcn.py (BN folded into fnn.0 weights):
//   y = Linear(ReLU(Linear(ReLU(Linear(x)))))
//   fnn.0: D_IN → D_HIDDEN,  EN_RELU=1
//   fnn.1: D_HIDDEN → D_HIDDEN, EN_RELU=1
//   fnn.2: D_HIDDEN → D_OUT,    EN_RELU=0
//
// Model dimensions:
//   D_IN    = TCN_C + AUG_DIM = 64 + 24 = 88  (after concat of TCN repr + aug)
//   D_HIDDEN = 128
//   D_OUT    = 7
//
// ── Interface ─────────────────────────────────────────────────────────────────
//   Input : x_valid + x_data[D_IN]  — full vector in one cycle
//   Output: y_valid + y_data[D_OUT] — after all 3 linear layers complete
//
// ── Processing ────────────────────────────────────────────────────────────────
//   Purely structural cascade:
//     l0.y_valid → l1.x_valid; l1.y_valid → l2.x_valid; l2.y_valid = y_valid.
//   linear_layer captures x_data on x_valid and drives y_data when done.
// ============================================================================

module fnn_head
    import nn_pkg::*;
#(
    parameter int D_IN      = 88,
    parameter int D_HIDDEN  = 128,
    parameter int D_OUT     = 7,
    // Q-format fracs
    parameter int IN_FRAC   = 8,
    parameter int L0_W_FRAC = 8,
    parameter int L0_OUT_FRAC= 8,
    parameter int L1_W_FRAC = 8,
    parameter int L1_OUT_FRAC= 8,
    parameter int L2_W_FRAC = 8,
    parameter int L2_OUT_FRAC= 8,
    // BRAM address widths
    parameter int L0_W_ADDR_W = 14,   // ≥ clog2(D_HIDDEN * D_IN)
    parameter int L0_B_ADDR_W = 7,    // ≥ clog2(D_HIDDEN)
    parameter int L1_W_ADDR_W = 15,   // ≥ clog2(D_HIDDEN * D_HIDDEN)
    parameter int L1_B_ADDR_W = 7,
    parameter int L2_W_ADDR_W = 11,   // ≥ clog2(D_OUT * D_HIDDEN)
    parameter int L2_B_ADDR_W = 4     // ≥ clog2(D_OUT)
)(
    input  logic clk,
    input  logic rst_n,

    // ── Input ──────────────────────────────────────────────────────────────
    input  logic                    x_valid,
    input  logic signed [15:0]      x_data [D_IN],

    // ── Output ──────────────────────────────────────────────────────────────
    output logic                    y_valid,
    output logic signed [15:0]      y_data [D_OUT],

    // ── Layer 0 weight BRAM Port B ──────────────────────────────────────────
    output logic                    l0_w_rd_en,
    output logic [L0_W_ADDR_W-1:0]  l0_w_rd_addr,
    input  logic signed [15:0]      l0_w_rd_data,
    output logic                    l0_b_rd_en,
    output logic [L0_B_ADDR_W-1:0]  l0_b_rd_addr,
    input  logic signed [31:0]      l0_b_rd_data,

    // ── Layer 1 weight BRAM Port B ──────────────────────────────────────────
    output logic                    l1_w_rd_en,
    output logic [L1_W_ADDR_W-1:0]  l1_w_rd_addr,
    input  logic signed [15:0]      l1_w_rd_data,
    output logic                    l1_b_rd_en,
    output logic [L1_B_ADDR_W-1:0]  l1_b_rd_addr,
    input  logic signed [31:0]      l1_b_rd_data,

    // ── Layer 2 weight BRAM Port B ──────────────────────────────────────────
    output logic                    l2_w_rd_en,
    output logic [L2_W_ADDR_W-1:0]  l2_w_rd_addr,
    input  logic signed [15:0]      l2_w_rd_data,
    output logic                    l2_b_rd_en,
    output logic [L2_B_ADDR_W-1:0]  l2_b_rd_addr,
    input  logic signed [31:0]      l2_b_rd_data
);

    // ── Inter-layer signals ───────────────────────────────────────────────
    logic                   l0_yv;
    logic signed [15:0]     l0_yd [D_HIDDEN];

    logic                   l1_yv;
    logic signed [15:0]     l1_yd [D_HIDDEN];

    // ── Layer 0: D_IN → D_HIDDEN, ReLU ───────────────────────────────────
    linear_layer #(
        .D_IN(D_IN), .D_OUT(D_HIDDEN), .EN_RELU(1),
        .IN_FRAC(IN_FRAC), .W_FRAC(L0_W_FRAC), .OUT_FRAC(L0_OUT_FRAC),
        .W_ADDR_W(L0_W_ADDR_W), .B_ADDR_W(L0_B_ADDR_W)
    ) u_l0 (
        .clk(clk), .rst_n(rst_n),
        .x_valid(x_valid), .x_data(x_data),
        .y_valid(l0_yv),   .y_data(l0_yd),
        .w_rd_en(l0_w_rd_en), .w_rd_addr(l0_w_rd_addr), .w_rd_data(l0_w_rd_data),
        .b_rd_en(l0_b_rd_en), .b_rd_addr(l0_b_rd_addr), .b_rd_data(l0_b_rd_data)
    );

    // ── Layer 1: D_HIDDEN → D_HIDDEN, ReLU ────────────────────────────────
    linear_layer #(
        .D_IN(D_HIDDEN), .D_OUT(D_HIDDEN), .EN_RELU(1),
        .IN_FRAC(L0_OUT_FRAC), .W_FRAC(L1_W_FRAC), .OUT_FRAC(L1_OUT_FRAC),
        .W_ADDR_W(L1_W_ADDR_W), .B_ADDR_W(L1_B_ADDR_W)
    ) u_l1 (
        .clk(clk), .rst_n(rst_n),
        .x_valid(l0_yv), .x_data(l0_yd),
        .y_valid(l1_yv), .y_data(l1_yd),
        .w_rd_en(l1_w_rd_en), .w_rd_addr(l1_w_rd_addr), .w_rd_data(l1_w_rd_data),
        .b_rd_en(l1_b_rd_en), .b_rd_addr(l1_b_rd_addr), .b_rd_data(l1_b_rd_data)
    );

    // ── Layer 2: D_HIDDEN → D_OUT, no ReLU ────────────────────────────────
    linear_layer #(
        .D_IN(D_HIDDEN), .D_OUT(D_OUT), .EN_RELU(0),
        .IN_FRAC(L1_OUT_FRAC), .W_FRAC(L2_W_FRAC), .OUT_FRAC(L2_OUT_FRAC),
        .W_ADDR_W(L2_W_ADDR_W), .B_ADDR_W(L2_B_ADDR_W)
    ) u_l2 (
        .clk(clk), .rst_n(rst_n),
        .x_valid(l1_yv), .x_data(l1_yd),
        .y_valid(y_valid), .y_data(y_data),
        .w_rd_en(l2_w_rd_en), .w_rd_addr(l2_w_rd_addr), .w_rd_data(l2_w_rd_data),
        .b_rd_en(l2_b_rd_en), .b_rd_addr(l2_b_rd_addr), .b_rd_data(l2_b_rd_data)
    );

endmodule
