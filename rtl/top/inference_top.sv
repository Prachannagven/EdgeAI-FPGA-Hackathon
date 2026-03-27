// ============================================================================
// inference_top.sv — Full TCNN_lite INT16 inference pipeline
// ============================================================================
// Structural top-level for the quantised TCNN_lite model:
//   1. tcn_backbone_fast : stream T_LEN power samples → pool_out[C] (Q{POOL_FRAC})
//   2. aug_feature_concat: concat(pool↓Q_CONCAT, aug_Q_CONCAT) → 88-dim
//   3. fnn_head          : 88→128→128→7 fully-connected → y_out[D_OUT] (Q{FNN_OUT_FRAC})
//
// All weight/bias memories are external (BRAM Port B read interfaces exposed).
// Augmented features (24 × INT16) are provided by the PS or upstream logic.
//
// ── Production parameters for Zynq-7020 ───────────────────────────────────
//   N_PAR=16: 48 DSPs for TCN backbone + 3 DSPs for FNN = 51 DSPs total
//   Target 100 MHz
// ============================================================================

module inference_top
    import nn_pkg::*;
#(
    // ── Architecture ─────────────────────────────────────────────────
    parameter int TCN_IN  = 1,
    parameter int C       = 64,
    parameter int K       = 3,
    parameter int T_LEN   = 64,
    parameter int N_PAR   = 16,
    parameter int AUG_DIM = 24,
    parameter int D_HIDDEN= 128,
    parameter int D_OUT   = 7,

    // ── TCN Q-format (from meta.json) ────────────────────────────────
    parameter int B0_IN_FRAC=12, B0_C1_W_FRAC=10, B0_C1_OUT_FRAC=8,
    parameter int B0_C2_W_FRAC=15, B0_C2_OUT_FRAC=9,
    parameter int B0_SK_W_FRAC=13, B0_SK_OUT_FRAC=10,
    parameter int B0_RES_A_SHIFT=-1, B0_RES_B_SHIFT=0,
    parameter int B1_IN_FRAC=10, B1_C1_W_FRAC=14, B1_C1_OUT_FRAC=9,
    parameter int B1_C2_W_FRAC=15, B1_C2_OUT_FRAC=10,
    parameter int B1_RES_A_SHIFT=-1, B1_RES_B_SHIFT=-1,
    parameter int B2_IN_FRAC=11, B2_C1_W_FRAC=14, B2_C1_OUT_FRAC=9,
    parameter int B2_C2_W_FRAC=15, B2_C2_OUT_FRAC=10,
    parameter int B2_RES_A_SHIFT=-2, B2_RES_B_SHIFT=-1,
    parameter int POOL_IN_FRAC=12, parameter int POOL_OUT_FRAC=15,

    // ── Concat/FNN Q-format ──────────────────────────────────────────
    parameter int AUG_FRAC      = 11,
    parameter int CONCAT_FRAC   = 11,
    parameter int FNN_L0_W_FRAC = 11, parameter int FNN_L0_OUT_FRAC = 12,
    parameter int FNN_L1_W_FRAC = 11, parameter int FNN_L1_OUT_FRAC = 9,
    parameter int FNN_L2_W_FRAC = 15, parameter int FNN_L2_OUT_FRAC = 12,

    // ── TCN BRAM addr widths (per-bank for N_PAR) ────────────────────
    parameter int B0_C1_W_ADDR_W=8,  parameter int B0_C1_B_ADDR_W=7,
    parameter int B0_C2_W_ADDR_W=14, parameter int B0_C2_B_ADDR_W=7,
    parameter int B0_SK_W_ADDR_W=7,  parameter int B0_SK_B_ADDR_W=7,
    parameter int B1_C1_W_ADDR_W=14, parameter int B1_C1_B_ADDR_W=7,
    parameter int B1_C2_W_ADDR_W=14, parameter int B1_C2_B_ADDR_W=7,
    parameter int B2_C1_W_ADDR_W=14, parameter int B2_C1_B_ADDR_W=7,
    parameter int B2_C2_W_ADDR_W=14, parameter int B2_C2_B_ADDR_W=7,

    // ── FNN BRAM addr widths ─────────────────────────────────────────
    parameter int FL0_W_ADDR_W = 14,  parameter int FL0_B_ADDR_W = 7,
    parameter int FL1_W_ADDR_W = 14,  parameter int FL1_B_ADDR_W = 7,
    parameter int FL2_W_ADDR_W = 10,  parameter int FL2_B_ADDR_W = 3
)(
    input  logic clk,
    input  logic rst_n,

    // ── TCN input stream (T_LEN pulses) ──────────────────────────────
    input  logic                    x_valid,
    input  logic signed [15:0]      x_data [TCN_IN],

    // ── Augmented features (stable before pool_valid) ────────────────
    input  logic signed [15:0]      aug_data [AUG_DIM],

    // ── Final output ─────────────────────────────────────────────────
    output logic                    y_valid,
    output logic signed [15:0]      y_data [D_OUT],

    // ── TCN pool intermediate (for debug / tree fusion) ──────────────
    output logic                    pool_valid,
    output logic signed [15:0]      pool_data [C],

    // ════════════════════════════════════════════════════════════════════
    // TCN backbone weight BRAM ports (read side)
    // ════════════════════════════════════════════════════════════════════
    output logic b0_c1_w_rd_en,  output logic [B0_C1_W_ADDR_W-1:0] b0_c1_w_rd_addr,  input logic signed [15:0] b0_c1_w_rd_data [N_PAR],
    output logic b0_c1_b_rd_en,  output logic [B0_C1_B_ADDR_W-1:0] b0_c1_b_rd_addr,  input logic signed [31:0] b0_c1_b_rd_data,
    output logic b0_c2_w_rd_en,  output logic [B0_C2_W_ADDR_W-1:0] b0_c2_w_rd_addr,  input logic signed [15:0] b0_c2_w_rd_data [N_PAR],
    output logic b0_c2_b_rd_en,  output logic [B0_C2_B_ADDR_W-1:0] b0_c2_b_rd_addr,  input logic signed [31:0] b0_c2_b_rd_data,
    output logic b0_sk_w_rd_en,  output logic [B0_SK_W_ADDR_W-1:0] b0_sk_w_rd_addr,  input logic signed [15:0] b0_sk_w_rd_data [N_PAR],
    output logic b0_sk_b_rd_en,  output logic [B0_SK_B_ADDR_W-1:0] b0_sk_b_rd_addr,  input logic signed [31:0] b0_sk_b_rd_data,
    output logic b1_c1_w_rd_en,  output logic [B1_C1_W_ADDR_W-1:0] b1_c1_w_rd_addr,  input logic signed [15:0] b1_c1_w_rd_data [N_PAR],
    output logic b1_c1_b_rd_en,  output logic [B1_C1_B_ADDR_W-1:0] b1_c1_b_rd_addr,  input logic signed [31:0] b1_c1_b_rd_data,
    output logic b1_c2_w_rd_en,  output logic [B1_C2_W_ADDR_W-1:0] b1_c2_w_rd_addr,  input logic signed [15:0] b1_c2_w_rd_data [N_PAR],
    output logic b1_c2_b_rd_en,  output logic [B1_C2_B_ADDR_W-1:0] b1_c2_b_rd_addr,  input logic signed [31:0] b1_c2_b_rd_data,
    output logic b2_c1_w_rd_en,  output logic [B2_C1_W_ADDR_W-1:0] b2_c1_w_rd_addr,  input logic signed [15:0] b2_c1_w_rd_data [N_PAR],
    output logic b2_c1_b_rd_en,  output logic [B2_C1_B_ADDR_W-1:0] b2_c1_b_rd_addr,  input logic signed [31:0] b2_c1_b_rd_data,
    output logic b2_c2_w_rd_en,  output logic [B2_C2_W_ADDR_W-1:0] b2_c2_w_rd_addr,  input logic signed [15:0] b2_c2_w_rd_data [N_PAR],
    output logic b2_c2_b_rd_en,  output logic [B2_C2_B_ADDR_W-1:0] b2_c2_b_rd_addr,  input logic signed [31:0] b2_c2_b_rd_data,

    // ════════════════════════════════════════════════════════════════════
    // FNN head weight BRAM ports (read side)
    // ════════════════════════════════════════════════════════════════════
    output logic fl0_w_rd_en,  output logic [FL0_W_ADDR_W-1:0] fl0_w_rd_addr,  input logic signed [15:0] fl0_w_rd_data,
    output logic fl0_b_rd_en,  output logic [FL0_B_ADDR_W-1:0] fl0_b_rd_addr,  input logic signed [31:0] fl0_b_rd_data,
    output logic fl1_w_rd_en,  output logic [FL1_W_ADDR_W-1:0] fl1_w_rd_addr,  input logic signed [15:0] fl1_w_rd_data,
    output logic fl1_b_rd_en,  output logic [FL1_B_ADDR_W-1:0] fl1_b_rd_addr,  input logic signed [31:0] fl1_b_rd_data,
    output logic fl2_w_rd_en,  output logic [FL2_W_ADDR_W-1:0] fl2_w_rd_addr,  input logic signed [15:0] fl2_w_rd_data,
    output logic fl2_b_rd_en,  output logic [FL2_B_ADDR_W-1:0] fl2_b_rd_addr,  input logic signed [31:0] fl2_b_rd_data
);

    localparam int D_IN_FNN = C + AUG_DIM;  // 88

    // ── Inter-stage signals ──────────────────────────────────────────
    logic                    tcn_pool_valid;
    logic signed [15:0]      tcn_pool_data [C];

    logic                    concat_valid;
    logic signed [15:0]      concat_data [D_IN_FNN];

    // ── Expose pool for debug / tree fusion ──────────────────────────
    assign pool_valid = tcn_pool_valid;
    assign pool_data  = tcn_pool_data;

    // ════════════════════════════════════════════════════════════════════
    // 1. TCN Backbone — resource-shared (Block 0 dedicated + Blocks 1&2 shared)
    // ════════════════════════════════════════════════════════════════════
    tcn_backbone_shared #(
        .TCN_IN(TCN_IN), .C(C), .K(K), .T_LEN(T_LEN), .N_PAR(N_PAR),
        .B0_IN_FRAC(B0_IN_FRAC), .B0_C1_W_FRAC(B0_C1_W_FRAC), .B0_C1_OUT_FRAC(B0_C1_OUT_FRAC),
        .B0_C2_W_FRAC(B0_C2_W_FRAC), .B0_C2_OUT_FRAC(B0_C2_OUT_FRAC),
        .B0_SK_W_FRAC(B0_SK_W_FRAC), .B0_SK_OUT_FRAC(B0_SK_OUT_FRAC),
        .B0_RES_A_SHIFT(B0_RES_A_SHIFT), .B0_RES_B_SHIFT(B0_RES_B_SHIFT),
        .B1_IN_FRAC(B1_IN_FRAC), .B1_C1_W_FRAC(B1_C1_W_FRAC), .B1_C1_OUT_FRAC(B1_C1_OUT_FRAC),
        .B1_C2_W_FRAC(B1_C2_W_FRAC), .B1_C2_OUT_FRAC(B1_C2_OUT_FRAC),
        .B1_RES_A_SHIFT(B1_RES_A_SHIFT), .B1_RES_B_SHIFT(B1_RES_B_SHIFT),
        .B2_IN_FRAC(B2_IN_FRAC), .B2_C1_W_FRAC(B2_C1_W_FRAC), .B2_C1_OUT_FRAC(B2_C1_OUT_FRAC),
        .B2_C2_W_FRAC(B2_C2_W_FRAC), .B2_C2_OUT_FRAC(B2_C2_OUT_FRAC),
        .B2_RES_A_SHIFT(B2_RES_A_SHIFT), .B2_RES_B_SHIFT(B2_RES_B_SHIFT),
        .POOL_IN_FRAC(POOL_IN_FRAC), .POOL_OUT_FRAC(POOL_OUT_FRAC),
        .B0_C1_W_ADDR_W(B0_C1_W_ADDR_W), .B0_C1_B_ADDR_W(B0_C1_B_ADDR_W),
        .B0_C2_W_ADDR_W(B0_C2_W_ADDR_W), .B0_C2_B_ADDR_W(B0_C2_B_ADDR_W),
        .B0_SK_W_ADDR_W(B0_SK_W_ADDR_W), .B0_SK_B_ADDR_W(B0_SK_B_ADDR_W),
        .B1_C1_W_ADDR_W(B1_C1_W_ADDR_W), .B1_C1_B_ADDR_W(B1_C1_B_ADDR_W),
        .B1_C2_W_ADDR_W(B1_C2_W_ADDR_W), .B1_C2_B_ADDR_W(B1_C2_B_ADDR_W),
        .B2_C1_W_ADDR_W(B2_C1_W_ADDR_W), .B2_C1_B_ADDR_W(B2_C1_B_ADDR_W),
        .B2_C2_W_ADDR_W(B2_C2_W_ADDR_W), .B2_C2_B_ADDR_W(B2_C2_B_ADDR_W)
    ) u_tcn (
        .clk(clk), .rst_n(rst_n),
        .x_valid(x_valid), .x_data(x_data),
        .y_valid(tcn_pool_valid), .y_data(tcn_pool_data),
        // Block 0
        .b0_c1_w_rd_en(b0_c1_w_rd_en), .b0_c1_w_rd_addr(b0_c1_w_rd_addr), .b0_c1_w_rd_data(b0_c1_w_rd_data),
        .b0_c1_b_rd_en(b0_c1_b_rd_en), .b0_c1_b_rd_addr(b0_c1_b_rd_addr), .b0_c1_b_rd_data(b0_c1_b_rd_data),
        .b0_c2_w_rd_en(b0_c2_w_rd_en), .b0_c2_w_rd_addr(b0_c2_w_rd_addr), .b0_c2_w_rd_data(b0_c2_w_rd_data),
        .b0_c2_b_rd_en(b0_c2_b_rd_en), .b0_c2_b_rd_addr(b0_c2_b_rd_addr), .b0_c2_b_rd_data(b0_c2_b_rd_data),
        .b0_sk_w_rd_en(b0_sk_w_rd_en), .b0_sk_w_rd_addr(b0_sk_w_rd_addr), .b0_sk_w_rd_data(b0_sk_w_rd_data),
        .b0_sk_b_rd_en(b0_sk_b_rd_en), .b0_sk_b_rd_addr(b0_sk_b_rd_addr), .b0_sk_b_rd_data(b0_sk_b_rd_data),
        // Block 1
        .b1_c1_w_rd_en(b1_c1_w_rd_en), .b1_c1_w_rd_addr(b1_c1_w_rd_addr), .b1_c1_w_rd_data(b1_c1_w_rd_data),
        .b1_c1_b_rd_en(b1_c1_b_rd_en), .b1_c1_b_rd_addr(b1_c1_b_rd_addr), .b1_c1_b_rd_data(b1_c1_b_rd_data),
        .b1_c2_w_rd_en(b1_c2_w_rd_en), .b1_c2_w_rd_addr(b1_c2_w_rd_addr), .b1_c2_w_rd_data(b1_c2_w_rd_data),
        .b1_c2_b_rd_en(b1_c2_b_rd_en), .b1_c2_b_rd_addr(b1_c2_b_rd_addr), .b1_c2_b_rd_data(b1_c2_b_rd_data),
        // Block 2
        .b2_c1_w_rd_en(b2_c1_w_rd_en), .b2_c1_w_rd_addr(b2_c1_w_rd_addr), .b2_c1_w_rd_data(b2_c1_w_rd_data),
        .b2_c1_b_rd_en(b2_c1_b_rd_en), .b2_c1_b_rd_addr(b2_c1_b_rd_addr), .b2_c1_b_rd_data(b2_c1_b_rd_data),
        .b2_c2_w_rd_en(b2_c2_w_rd_en), .b2_c2_w_rd_addr(b2_c2_w_rd_addr), .b2_c2_w_rd_data(b2_c2_w_rd_data),
        .b2_c2_b_rd_en(b2_c2_b_rd_en), .b2_c2_b_rd_addr(b2_c2_b_rd_addr), .b2_c2_b_rd_data(b2_c2_b_rd_data)
    );

    // ════════════════════════════════════════════════════════════════════
    // 2. Concat (pool + aug → 88-dim, all Q{CONCAT_FRAC})
    // ════════════════════════════════════════════════════════════════════
    aug_feature_concat #(
        .C(C), .AUG_DIM(AUG_DIM),
        .POOL_FRAC(POOL_OUT_FRAC), .AUG_FRAC(AUG_FRAC), .CONCAT_FRAC(CONCAT_FRAC)
    ) u_concat (
        .clk(clk), .rst_n(rst_n),
        .pool_valid(tcn_pool_valid), .pool_data(tcn_pool_data),
        .aug_data(aug_data),
        .y_valid(concat_valid), .y_data(concat_data)
    );

    // ════════════════════════════════════════════════════════════════════
    // 3. FNN Head (88 → 128 → 128 → 7)
    // ════════════════════════════════════════════════════════════════════
    fnn_head #(
        .D_IN(D_IN_FNN), .D_HIDDEN(D_HIDDEN), .D_OUT(D_OUT),
        .IN_FRAC(CONCAT_FRAC),
        .L0_W_FRAC(FNN_L0_W_FRAC), .L0_OUT_FRAC(FNN_L0_OUT_FRAC),
        .L1_W_FRAC(FNN_L1_W_FRAC), .L1_OUT_FRAC(FNN_L1_OUT_FRAC),
        .L2_W_FRAC(FNN_L2_W_FRAC), .L2_OUT_FRAC(FNN_L2_OUT_FRAC),
        .L0_W_ADDR_W(FL0_W_ADDR_W), .L0_B_ADDR_W(FL0_B_ADDR_W),
        .L1_W_ADDR_W(FL1_W_ADDR_W), .L1_B_ADDR_W(FL1_B_ADDR_W),
        .L2_W_ADDR_W(FL2_W_ADDR_W), .L2_B_ADDR_W(FL2_B_ADDR_W)
    ) u_fnn (
        .clk(clk), .rst_n(rst_n),
        .x_valid(concat_valid), .x_data(concat_data),
        .y_valid(y_valid), .y_data(y_data),
        .l0_w_rd_en(fl0_w_rd_en), .l0_w_rd_addr(fl0_w_rd_addr), .l0_w_rd_data(fl0_w_rd_data),
        .l0_b_rd_en(fl0_b_rd_en), .l0_b_rd_addr(fl0_b_rd_addr), .l0_b_rd_data(fl0_b_rd_data),
        .l1_w_rd_en(fl1_w_rd_en), .l1_w_rd_addr(fl1_w_rd_addr), .l1_w_rd_data(fl1_w_rd_data),
        .l1_b_rd_en(fl1_b_rd_en), .l1_b_rd_addr(fl1_b_rd_addr), .l1_b_rd_data(fl1_b_rd_data),
        .l2_w_rd_en(fl2_w_rd_en), .l2_w_rd_addr(fl2_w_rd_addr), .l2_w_rd_data(fl2_w_rd_data),
        .l2_b_rd_en(fl2_b_rd_en), .l2_b_rd_addr(fl2_b_rd_addr), .l2_b_rd_data(fl2_b_rd_data)
    );

endmodule
