// ============================================================================
// tcn_backbone_fast.sv — Speed-optimised TCN backbone
// ============================================================================
// Same structure as tcn_backbone.sv but uses temporal_block_fast with N_PAR
// parallel MACs per block for sub-millisecond inference.
//
// Chain: Block 0 (skip proj) → Block 1 (identity) → Block 2 (identity) → AvgPool
// ============================================================================

module tcn_backbone_fast
    import nn_pkg::*;
#(
    parameter int TCN_IN  = 1,
    parameter int C       = 64,
    parameter int K       = 3,
    parameter int T_LEN   = 64,
    parameter int N_PAR   = 16,   // parallel MACs (must divide C; 16 for Zynq-7020)
    // Q-format per block (same params as tcn_backbone.sv)
    parameter int B0_IN_FRAC=8, B0_C1_W_FRAC=8, B0_C1_OUT_FRAC=8,
    parameter int B0_C2_W_FRAC=8, B0_C2_OUT_FRAC=8,
    parameter int B0_SK_W_FRAC=8, B0_SK_OUT_FRAC=8,
    parameter int B0_RES_A_SHIFT=0, B0_RES_B_SHIFT=0,
    parameter int B1_IN_FRAC=8, B1_C1_W_FRAC=8, B1_C1_OUT_FRAC=8,
    parameter int B1_C2_W_FRAC=8, B1_C2_OUT_FRAC=8,
    parameter int B1_RES_A_SHIFT=0, B1_RES_B_SHIFT=0,
    parameter int B2_IN_FRAC=8, B2_C1_W_FRAC=8, B2_C1_OUT_FRAC=8,
    parameter int B2_C2_W_FRAC=8, B2_C2_OUT_FRAC=8,
    parameter int B2_RES_A_SHIFT=0, B2_RES_B_SHIFT=0,
    parameter int POOL_IN_FRAC=8, parameter int POOL_OUT_FRAC=8,
    // Per-bank BRAM addr widths
    parameter int B0_C1_W_ADDR_W=4, parameter int B0_C1_B_ADDR_W=7,
    parameter int B0_C2_W_ADDR_W=8, parameter int B0_C2_B_ADDR_W=7,
    parameter int B0_SK_W_ADDR_W=4, parameter int B0_SK_B_ADDR_W=7,
    parameter int B1_C1_W_ADDR_W=8, parameter int B1_C1_B_ADDR_W=7,
    parameter int B1_C2_W_ADDR_W=8, parameter int B1_C2_B_ADDR_W=7,
    parameter int B2_C1_W_ADDR_W=8, parameter int B2_C1_B_ADDR_W=7,
    parameter int B2_C2_W_ADDR_W=8, parameter int B2_C2_B_ADDR_W=7
)(
    input  logic clk,
    input  logic rst_n,

    input  logic                    x_valid,
    input  logic signed [15:0]      x_data [TCN_IN],
    output logic                    y_valid,
    output logic signed [15:0]      y_data [C],

    // ── Block 0 weight BRAMs (N_PAR-banked) ──────────────────────────
    output logic b0_c1_w_rd_en,  output logic [B0_C1_W_ADDR_W-1:0] b0_c1_w_rd_addr,  input logic signed [15:0] b0_c1_w_rd_data [N_PAR],
    output logic b0_c1_b_rd_en,  output logic [B0_C1_B_ADDR_W-1:0] b0_c1_b_rd_addr,  input logic signed [31:0] b0_c1_b_rd_data,
    output logic b0_c2_w_rd_en,  output logic [B0_C2_W_ADDR_W-1:0] b0_c2_w_rd_addr,  input logic signed [15:0] b0_c2_w_rd_data [N_PAR],
    output logic b0_c2_b_rd_en,  output logic [B0_C2_B_ADDR_W-1:0] b0_c2_b_rd_addr,  input logic signed [31:0] b0_c2_b_rd_data,
    output logic b0_sk_w_rd_en,  output logic [B0_SK_W_ADDR_W-1:0] b0_sk_w_rd_addr,  input logic signed [15:0] b0_sk_w_rd_data [N_PAR],
    output logic b0_sk_b_rd_en,  output logic [B0_SK_B_ADDR_W-1:0] b0_sk_b_rd_addr,  input logic signed [31:0] b0_sk_b_rd_data,

    // ── Block 1 weight BRAMs ─────────────────────────────────────────
    output logic b1_c1_w_rd_en,  output logic [B1_C1_W_ADDR_W-1:0] b1_c1_w_rd_addr,  input logic signed [15:0] b1_c1_w_rd_data [N_PAR],
    output logic b1_c1_b_rd_en,  output logic [B1_C1_B_ADDR_W-1:0] b1_c1_b_rd_addr,  input logic signed [31:0] b1_c1_b_rd_data,
    output logic b1_c2_w_rd_en,  output logic [B1_C2_W_ADDR_W-1:0] b1_c2_w_rd_addr,  input logic signed [15:0] b1_c2_w_rd_data [N_PAR],
    output logic b1_c2_b_rd_en,  output logic [B1_C2_B_ADDR_W-1:0] b1_c2_b_rd_addr,  input logic signed [31:0] b1_c2_b_rd_data,

    // ── Block 2 weight BRAMs ─────────────────────────────────────────
    output logic b2_c1_w_rd_en,  output logic [B2_C1_W_ADDR_W-1:0] b2_c1_w_rd_addr,  input logic signed [15:0] b2_c1_w_rd_data [N_PAR],
    output logic b2_c1_b_rd_en,  output logic [B2_C1_B_ADDR_W-1:0] b2_c1_b_rd_addr,  input logic signed [31:0] b2_c1_b_rd_data,
    output logic b2_c2_w_rd_en,  output logic [B2_C2_W_ADDR_W-1:0] b2_c2_w_rd_addr,  input logic signed [15:0] b2_c2_w_rd_data [N_PAR],
    output logic b2_c2_b_rd_en,  output logic [B2_C2_B_ADDR_W-1:0] b2_c2_b_rd_addr,  input logic signed [31:0] b2_c2_b_rd_data
);

    // ── Inter-block signals ──────────────────────────────────────────
    logic              b01_valid; logic signed [15:0] b01_data [C];
    logic              b12_valid; logic signed [15:0] b12_data [C];
    logic              b2p_valid; logic signed [15:0] b2p_data [C];
    // ── Tie-off for unused skip-projection ports (blocks 1 & 2) ──
    logic signed [15:0] sk_w_zero [N_PAR];
    for (genvar g = 0; g < N_PAR; g++) assign sk_w_zero[g] = 16'sd0;
    // ── Block 0 ──────────────────────────────────────────────────────
    temporal_block_fast #(
        .C_IN(TCN_IN), .C_OUT(C), .K(K), .DILATION(1), .T_LEN(T_LEN),
        .N_PAR(N_PAR), .HAS_SKIP_PROJ(1),
        .IN_FRAC(B0_IN_FRAC), .C1_W_FRAC(B0_C1_W_FRAC), .C1_OUT_FRAC(B0_C1_OUT_FRAC),
        .C2_W_FRAC(B0_C2_W_FRAC), .C2_OUT_FRAC(B0_C2_OUT_FRAC),
        .SK_W_FRAC(B0_SK_W_FRAC), .SK_OUT_FRAC(B0_SK_OUT_FRAC),
        .RES_A_SHIFT(B0_RES_A_SHIFT), .RES_B_SHIFT(B0_RES_B_SHIFT),
        .C1_W_ADDR_W(B0_C1_W_ADDR_W), .C1_B_ADDR_W(B0_C1_B_ADDR_W),
        .C2_W_ADDR_W(B0_C2_W_ADDR_W), .C2_B_ADDR_W(B0_C2_B_ADDR_W),
        .SK_W_ADDR_W(B0_SK_W_ADDR_W), .SK_B_ADDR_W(B0_SK_B_ADDR_W)
    ) u_blk0 (
        .clk(clk), .rst_n(rst_n),
        .x_valid(x_valid), .x_data(x_data),
        .y_valid(b01_valid), .y_data(b01_data),
        .c1_w_rd_en(b0_c1_w_rd_en), .c1_w_rd_addr(b0_c1_w_rd_addr), .c1_w_rd_data(b0_c1_w_rd_data),
        .c1_b_rd_en(b0_c1_b_rd_en), .c1_b_rd_addr(b0_c1_b_rd_addr), .c1_b_rd_data(b0_c1_b_rd_data),
        .c2_w_rd_en(b0_c2_w_rd_en), .c2_w_rd_addr(b0_c2_w_rd_addr), .c2_w_rd_data(b0_c2_w_rd_data),
        .c2_b_rd_en(b0_c2_b_rd_en), .c2_b_rd_addr(b0_c2_b_rd_addr), .c2_b_rd_data(b0_c2_b_rd_data),
        .sk_w_rd_en(b0_sk_w_rd_en), .sk_w_rd_addr(b0_sk_w_rd_addr), .sk_w_rd_data(b0_sk_w_rd_data),
        .sk_b_rd_en(b0_sk_b_rd_en), .sk_b_rd_addr(b0_sk_b_rd_addr), .sk_b_rd_data(b0_sk_b_rd_data)
    );

    // ── Block 1 ──────────────────────────────────────────────────────
    temporal_block_fast #(
        .C_IN(C), .C_OUT(C), .K(K), .DILATION(2), .T_LEN(T_LEN),
        .N_PAR(N_PAR), .HAS_SKIP_PROJ(0),
        .IN_FRAC(B1_IN_FRAC), .C1_W_FRAC(B1_C1_W_FRAC), .C1_OUT_FRAC(B1_C1_OUT_FRAC),
        .C2_W_FRAC(B1_C2_W_FRAC), .C2_OUT_FRAC(B1_C2_OUT_FRAC),
        .RES_A_SHIFT(B1_RES_A_SHIFT), .RES_B_SHIFT(B1_RES_B_SHIFT),
        .C1_W_ADDR_W(B1_C1_W_ADDR_W), .C1_B_ADDR_W(B1_C1_B_ADDR_W),
        .C2_W_ADDR_W(B1_C2_W_ADDR_W), .C2_B_ADDR_W(B1_C2_B_ADDR_W)
    ) u_blk1 (
        .clk(clk), .rst_n(rst_n),
        .x_valid(b01_valid), .x_data(b01_data),
        .y_valid(b12_valid), .y_data(b12_data),
        .c1_w_rd_en(b1_c1_w_rd_en), .c1_w_rd_addr(b1_c1_w_rd_addr), .c1_w_rd_data(b1_c1_w_rd_data),
        .c1_b_rd_en(b1_c1_b_rd_en), .c1_b_rd_addr(b1_c1_b_rd_addr), .c1_b_rd_data(b1_c1_b_rd_data),
        .c2_w_rd_en(b1_c2_w_rd_en), .c2_w_rd_addr(b1_c2_w_rd_addr), .c2_w_rd_data(b1_c2_w_rd_data),
        .c2_b_rd_en(b1_c2_b_rd_en), .c2_b_rd_addr(b1_c2_b_rd_addr), .c2_b_rd_data(b1_c2_b_rd_data),
        .sk_w_rd_en(), .sk_w_rd_addr(), .sk_w_rd_data(sk_w_zero),
        .sk_b_rd_en(), .sk_b_rd_addr(), .sk_b_rd_data(32'sd0)
    );

    // ── Block 2 ──────────────────────────────────────────────────────
    temporal_block_fast #(
        .C_IN(C), .C_OUT(C), .K(K), .DILATION(4), .T_LEN(T_LEN),
        .N_PAR(N_PAR), .HAS_SKIP_PROJ(0),
        .IN_FRAC(B2_IN_FRAC), .C1_W_FRAC(B2_C1_W_FRAC), .C1_OUT_FRAC(B2_C1_OUT_FRAC),
        .C2_W_FRAC(B2_C2_W_FRAC), .C2_OUT_FRAC(B2_C2_OUT_FRAC),
        .RES_A_SHIFT(B2_RES_A_SHIFT), .RES_B_SHIFT(B2_RES_B_SHIFT),
        .C1_W_ADDR_W(B2_C1_W_ADDR_W), .C1_B_ADDR_W(B2_C1_B_ADDR_W),
        .C2_W_ADDR_W(B2_C2_W_ADDR_W), .C2_B_ADDR_W(B2_C2_B_ADDR_W)
    ) u_blk2 (
        .clk(clk), .rst_n(rst_n),
        .x_valid(b12_valid), .x_data(b12_data),
        .y_valid(b2p_valid), .y_data(b2p_data),
        .c1_w_rd_en(b2_c1_w_rd_en), .c1_w_rd_addr(b2_c1_w_rd_addr), .c1_w_rd_data(b2_c1_w_rd_data),
        .c1_b_rd_en(b2_c1_b_rd_en), .c1_b_rd_addr(b2_c1_b_rd_addr), .c1_b_rd_data(b2_c1_b_rd_data),
        .c2_w_rd_en(b2_c2_w_rd_en), .c2_w_rd_addr(b2_c2_w_rd_addr), .c2_w_rd_data(b2_c2_w_rd_data),
        .c2_b_rd_en(b2_c2_b_rd_en), .c2_b_rd_addr(b2_c2_b_rd_addr), .c2_b_rd_data(b2_c2_b_rd_data),
        .sk_w_rd_en(), .sk_w_rd_addr(), .sk_w_rd_data(sk_w_zero),
        .sk_b_rd_en(), .sk_b_rd_addr(), .sk_b_rd_data(32'sd0)
    );

    // ── Average pool ─────────────────────────────────────────────────
    avg_pool #(
        .C(C), .T(T_LEN), .IN_FRAC(POOL_IN_FRAC), .OUT_FRAC(POOL_OUT_FRAC)
    ) u_pool (
        .clk(clk), .rst_n(rst_n),
        .x_valid(b2p_valid), .x_data(b2p_data),
        .y_valid(y_valid), .y_data(y_data)
    );

endmodule
