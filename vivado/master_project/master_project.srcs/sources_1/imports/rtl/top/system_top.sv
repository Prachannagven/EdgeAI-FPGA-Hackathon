// ============================================================================
// system_top.sv — Full system integration wrapper
// ============================================================================
// Wires together:
//   1. axi_lite_ctrl    — PS↔PL register interface
//   2. aug_feature_compute — sample buffer + augmented features + TCN stream
//   3. inference_top    — TCN backbone → concat → FNN head
//
// Weight memories can be sourced either from external BRAM ports (legacy)
// or internal HEX-initialised memories (default, synthesis-friendly).
//
// PS flow:  push samples → write timestamps → trigger → poll done → read results
// ============================================================================

module system_top
    import nn_pkg::*;
#(
    // ── Architecture ─────────────────────────────────────────────────
    parameter int TCN_IN  = 1,
    parameter int C       = 64,
    parameter int K       = 3,
    parameter int T_LEN   = 64,
    parameter int N_PAR   = 8,
    parameter int AUG_DIM = 24,
    parameter int D_HIDDEN= 128,
    parameter int D_OUT   = 7,

    // ── AXI ──────────────────────────────────────────────────────────
    parameter int AXI_ADDR_W = 12,

    // ── TCN Q-format ─────────────────────────────────────────────────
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

    // ── TCN BRAM addr widths (defaults tuned for N_PAR=8) ────────────
    parameter int B0_C1_W_ADDR_W=5,  parameter int B0_C1_B_ADDR_W=7,
    parameter int B0_C2_W_ADDR_W=11, parameter int B0_C2_B_ADDR_W=7,
    parameter int B0_SK_W_ADDR_W=3,  parameter int B0_SK_B_ADDR_W=7,
    parameter int B1_C1_W_ADDR_W=11, parameter int B1_C1_B_ADDR_W=7,
    parameter int B1_C2_W_ADDR_W=11, parameter int B1_C2_B_ADDR_W=7,
    parameter int B2_C1_W_ADDR_W=11, parameter int B2_C1_B_ADDR_W=7,
    parameter int B2_C2_W_ADDR_W=11, parameter int B2_C2_B_ADDR_W=7,

    // ── FNN BRAM addr widths ─────────────────────────────────────────
    parameter int FL0_W_ADDR_W = 14,  parameter int FL0_B_ADDR_W = 7,
    parameter int FL1_W_ADDR_W = 14,  parameter int FL1_B_ADDR_W = 7,
    parameter int FL2_W_ADDR_W = 10,  parameter int FL2_B_ADDR_W = 3,

    // ── Internal weight memory control (HEX/MEM preload) ─────────────
    parameter bit USE_INTERNAL_WEIGHT_MEM = 1'b1,
    parameter bit USE_BANKED_TCN_WEIGHT_MEM = 1'b0,
    parameter WEIGHT_HEX_DIR = "",
    parameter TCN_BANK_HEX_DIR = "",
    parameter B0_C1_W_HEX = "b0_c1_w.hex",
    parameter B0_C1_B_HEX = "b0_c1_b.hex",
    parameter B0_C2_W_HEX = "b0_c2_w.hex",
    parameter B0_C2_B_HEX = "b0_c2_b.hex",
    parameter B0_SK_W_HEX = "b0_sk_w.hex",
    parameter B0_SK_B_HEX = "b0_sk_b.hex",
    parameter B1_C1_W_HEX = "b1_c1_w.hex",
    parameter B1_C1_B_HEX = "b1_c1_b.hex",
    parameter B1_C2_W_HEX = "b1_c2_w.hex",
    parameter B1_C2_B_HEX = "b1_c2_b.hex",
    parameter B2_C1_W_HEX = "b2_c1_w.hex",
    parameter B2_C1_B_HEX = "b2_c1_b.hex",
    parameter B2_C2_W_HEX = "b2_c2_w.hex",
    parameter B2_C2_B_HEX = "b2_c2_b.hex",
    parameter FL0_W_HEX   = "fnn_l0_w.hex",
    parameter FL0_B_HEX   = "fnn_l0_b.hex",
    parameter FL1_W_HEX   = "fnn_l1_w.hex",
    parameter FL1_B_HEX   = "fnn_l1_b.hex",
    parameter FL2_W_HEX   = "fnn_l2_w.hex",
    parameter FL2_B_HEX   = "fnn_l2_b.hex"
)(
    input  logic clk,
    input  logic rst_n,

    // ── AXI4-Lite slave interface ────────────────────────────────────
    input  logic [AXI_ADDR_W-1:0] s_awaddr,
    input  logic                   s_awvalid,
    output logic                   s_awready,
    input  logic [31:0]            s_wdata,
    input  logic [3:0]             s_wstrb,
    input  logic                   s_wvalid,
    output logic                   s_wready,
    output logic [1:0]             s_bresp,
    output logic                   s_bvalid,
    input  logic                   s_bready,
    input  logic [AXI_ADDR_W-1:0] s_araddr,
    input  logic                   s_arvalid,
    output logic                   s_arready,
    output logic [31:0]            s_rdata,
    output logic [1:0]             s_rresp,
    output logic                   s_rvalid,
    input  logic                   s_rready,

    // ── Weight BRAM ports (read side, exposed to testbench / BD) ─────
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
    output logic fl0_w_rd_en,  output logic [FL0_W_ADDR_W-1:0] fl0_w_rd_addr,  input logic signed [15:0] fl0_w_rd_data,
    output logic fl0_b_rd_en,  output logic [FL0_B_ADDR_W-1:0] fl0_b_rd_addr,  input logic signed [31:0] fl0_b_rd_data,
    output logic fl1_w_rd_en,  output logic [FL1_W_ADDR_W-1:0] fl1_w_rd_addr,  input logic signed [15:0] fl1_w_rd_data,
    output logic fl1_b_rd_en,  output logic [FL1_B_ADDR_W-1:0] fl1_b_rd_addr,  input logic signed [31:0] fl1_b_rd_data,
    output logic fl2_w_rd_en,  output logic [FL2_W_ADDR_W-1:0] fl2_w_rd_addr,  input logic signed [15:0] fl2_w_rd_data,
    output logic fl2_b_rd_en,  output logic [FL2_B_ADDR_W-1:0] fl2_b_rd_addr,  input logic signed [31:0] fl2_b_rd_data
);

    // ── Internal wires ───────────────────────────────────────────────
    logic                    push_valid;
    logic signed [15:0]      push_data;
    logic                    trigger;
    logic                    clear_buffer;
    logic [7:0]              ts_month, ts_day, ts_hour, ts_minute, ts_dow, ts_week;
    logic signed [15:0]      aug_feats [AUG_DIM];
    logic                    feat_busy, feat_done;
    logic [6:0]              fill_count;

    logic                    tcn_x_valid;
    logic signed [15:0]      tcn_x_data;

    logic                    y_valid;
    logic signed [15:0]      y_data [D_OUT];
    logic                    pool_valid;
    logic signed [15:0]      pool_data [C];

    // Muxed BRAM read data presented to inference_top.
    logic signed [15:0] b0_c1_w_rd_data_mux [N_PAR];
    logic signed [31:0] b0_c1_b_rd_data_mux;
    logic signed [15:0] b0_c2_w_rd_data_mux [N_PAR];
    logic signed [31:0] b0_c2_b_rd_data_mux;
    logic signed [15:0] b0_sk_w_rd_data_mux [N_PAR];
    logic signed [31:0] b0_sk_b_rd_data_mux;
    logic signed [15:0] b1_c1_w_rd_data_mux [N_PAR];
    logic signed [31:0] b1_c1_b_rd_data_mux;
    logic signed [15:0] b1_c2_w_rd_data_mux [N_PAR];
    logic signed [31:0] b1_c2_b_rd_data_mux;
    logic signed [15:0] b2_c1_w_rd_data_mux [N_PAR];
    logic signed [31:0] b2_c1_b_rd_data_mux;
    logic signed [15:0] b2_c2_w_rd_data_mux [N_PAR];
    logic signed [31:0] b2_c2_b_rd_data_mux;
    logic signed [15:0] fl0_w_rd_data_mux;
    logic signed [31:0] fl0_b_rd_data_mux;
    logic signed [15:0] fl1_w_rd_data_mux;
    logic signed [31:0] fl1_b_rd_data_mux;
    logic signed [15:0] fl2_w_rd_data_mux;
    logic signed [31:0] fl2_b_rd_data_mux;

    // Internal memory read data (used when USE_INTERNAL_WEIGHT_MEM=1).
    logic signed [15:0] b0_c1_w_rd_data_int [N_PAR];
    logic signed [31:0] b0_c1_b_rd_data_int;
    logic signed [15:0] b0_c2_w_rd_data_int [N_PAR];
    logic signed [31:0] b0_c2_b_rd_data_int;
    logic signed [15:0] b0_sk_w_rd_data_int [N_PAR];
    logic signed [31:0] b0_sk_b_rd_data_int;
    logic signed [15:0] b1_c1_w_rd_data_int [N_PAR];
    logic signed [31:0] b1_c1_b_rd_data_int;
    logic signed [15:0] b1_c2_w_rd_data_int [N_PAR];
    logic signed [31:0] b1_c2_b_rd_data_int;
    logic signed [15:0] b2_c1_w_rd_data_int [N_PAR];
    logic signed [31:0] b2_c1_b_rd_data_int;
    logic signed [15:0] b2_c2_w_rd_data_int [N_PAR];
    logic signed [31:0] b2_c2_b_rd_data_int;
    logic signed [15:0] fl0_w_rd_data_int;
    logic signed [31:0] fl0_b_rd_data_int;
    logic signed [15:0] fl1_w_rd_data_int;
    logic signed [31:0] fl1_b_rd_data_int;
    logic signed [15:0] fl2_w_rd_data_int;
    logic signed [31:0] fl2_b_rd_data_int;

    localparam int B0_C1_TAPS = TCN_IN * K;
    localparam int B0_C2_TAPS = C * K;
    localparam int B0_SK_TAPS = TCN_IN;
    localparam int B1_C1_TAPS = C * K;
    localparam int B1_C2_TAPS = C * K;
    localparam int B2_C1_TAPS = C * K;
    localparam int B2_C2_TAPS = C * K;

    localparam int B0_C1_W_COUNT = C * B0_C1_TAPS;
    localparam int B0_C2_W_COUNT = C * B0_C2_TAPS;
    localparam int B0_SK_W_COUNT = C * B0_SK_TAPS;
    localparam int B1_C1_W_COUNT = C * B1_C1_TAPS;
    localparam int B1_C2_W_COUNT = C * B1_C2_TAPS;
    localparam int B2_C1_W_COUNT = C * B2_C1_TAPS;
    localparam int B2_C2_W_COUNT = C * B2_C2_TAPS;

    localparam int B0_C1_W_BANK_DEPTH = B0_C1_W_COUNT / N_PAR;
    localparam int B0_C2_W_BANK_DEPTH = B0_C2_W_COUNT / N_PAR;
    localparam int B0_SK_W_BANK_DEPTH = B0_SK_W_COUNT / N_PAR;
    localparam int B1_C1_W_BANK_DEPTH = B1_C1_W_COUNT / N_PAR;
    localparam int B1_C2_W_BANK_DEPTH = B1_C2_W_COUNT / N_PAR;
    localparam int B2_C1_W_BANK_DEPTH = B2_C1_W_COUNT / N_PAR;
    localparam int B2_C2_W_BANK_DEPTH = B2_C2_W_COUNT / N_PAR;

    localparam int FL0_W_COUNT = D_HIDDEN * (C + AUG_DIM);
    localparam int FL1_W_COUNT = D_HIDDEN * D_HIDDEN;
    localparam int FL2_W_COUNT = D_OUT * D_HIDDEN;

    // Map compact N_PAR address (group, tap) to flat row-major index.
    function automatic int remap_idx(input int addr, input int lane, input int taps);
        int grp;
        begin
            grp = addr / taps;
            remap_idx = ((grp * N_PAR + lane) * taps) + (addr - grp * taps);
        end
    endfunction

    generate
        for (genvar p = 0; p < N_PAR; p++) begin : g_wdata_mux
            assign b0_c1_w_rd_data_mux[p] = USE_INTERNAL_WEIGHT_MEM ? b0_c1_w_rd_data_int[p] : b0_c1_w_rd_data[p];
            assign b0_c2_w_rd_data_mux[p] = USE_INTERNAL_WEIGHT_MEM ? b0_c2_w_rd_data_int[p] : b0_c2_w_rd_data[p];
            assign b0_sk_w_rd_data_mux[p] = USE_INTERNAL_WEIGHT_MEM ? b0_sk_w_rd_data_int[p] : b0_sk_w_rd_data[p];
            assign b1_c1_w_rd_data_mux[p] = USE_INTERNAL_WEIGHT_MEM ? b1_c1_w_rd_data_int[p] : b1_c1_w_rd_data[p];
            assign b1_c2_w_rd_data_mux[p] = USE_INTERNAL_WEIGHT_MEM ? b1_c2_w_rd_data_int[p] : b1_c2_w_rd_data[p];
            assign b2_c1_w_rd_data_mux[p] = USE_INTERNAL_WEIGHT_MEM ? b2_c1_w_rd_data_int[p] : b2_c1_w_rd_data[p];
            assign b2_c2_w_rd_data_mux[p] = USE_INTERNAL_WEIGHT_MEM ? b2_c2_w_rd_data_int[p] : b2_c2_w_rd_data[p];
        end
    endgenerate
    assign b0_c1_b_rd_data_mux = USE_INTERNAL_WEIGHT_MEM ? b0_c1_b_rd_data_int : b0_c1_b_rd_data;
    assign b0_c2_b_rd_data_mux = USE_INTERNAL_WEIGHT_MEM ? b0_c2_b_rd_data_int : b0_c2_b_rd_data;
    assign b0_sk_b_rd_data_mux = USE_INTERNAL_WEIGHT_MEM ? b0_sk_b_rd_data_int : b0_sk_b_rd_data;
    assign b1_c1_b_rd_data_mux = USE_INTERNAL_WEIGHT_MEM ? b1_c1_b_rd_data_int : b1_c1_b_rd_data;
    assign b1_c2_b_rd_data_mux = USE_INTERNAL_WEIGHT_MEM ? b1_c2_b_rd_data_int : b1_c2_b_rd_data;
    assign b2_c1_b_rd_data_mux = USE_INTERNAL_WEIGHT_MEM ? b2_c1_b_rd_data_int : b2_c1_b_rd_data;
    assign b2_c2_b_rd_data_mux = USE_INTERNAL_WEIGHT_MEM ? b2_c2_b_rd_data_int : b2_c2_b_rd_data;
    assign fl0_w_rd_data_mux   = USE_INTERNAL_WEIGHT_MEM ? fl0_w_rd_data_int   : fl0_w_rd_data;
    assign fl0_b_rd_data_mux   = USE_INTERNAL_WEIGHT_MEM ? fl0_b_rd_data_int   : fl0_b_rd_data;
    assign fl1_w_rd_data_mux   = USE_INTERNAL_WEIGHT_MEM ? fl1_w_rd_data_int   : fl1_w_rd_data;
    assign fl1_b_rd_data_mux   = USE_INTERNAL_WEIGHT_MEM ? fl1_b_rd_data_int   : fl1_b_rd_data;
    assign fl2_w_rd_data_mux   = USE_INTERNAL_WEIGHT_MEM ? fl2_w_rd_data_int   : fl2_w_rd_data;
    assign fl2_b_rd_data_mux   = USE_INTERNAL_WEIGHT_MEM ? fl2_b_rd_data_int   : fl2_b_rd_data;

    generate
        if (USE_INTERNAL_WEIGHT_MEM) begin : g_internal_weight_mem
            (* ram_style = "block" *) logic signed [31:0] b0_c1_bmem [0:C-1];
            (* ram_style = "block" *) logic signed [31:0] b0_c2_bmem [0:C-1];
            (* ram_style = "block" *) logic signed [31:0] b0_sk_bmem [0:C-1];
            (* ram_style = "block" *) logic signed [31:0] b1_c1_bmem [0:C-1];
            (* ram_style = "block" *) logic signed [31:0] b1_c2_bmem [0:C-1];
            (* ram_style = "block" *) logic signed [31:0] b2_c1_bmem [0:C-1];
            (* ram_style = "block" *) logic signed [31:0] b2_c2_bmem [0:C-1];

            (* ram_style = "block" *) logic signed [15:0] fl0_wmem [0:FL0_W_COUNT-1];
            (* ram_style = "block" *) logic signed [15:0] fl1_wmem [0:FL1_W_COUNT-1];
            (* ram_style = "block" *) logic signed [15:0] fl2_wmem [0:FL2_W_COUNT-1];
            (* ram_style = "block" *) logic signed [31:0] fl0_bmem [0:D_HIDDEN-1];
            (* ram_style = "block" *) logic signed [31:0] fl1_bmem [0:D_HIDDEN-1];
            (* ram_style = "block" *) logic signed [31:0] fl2_bmem [0:D_OUT-1];

            initial begin
                if (B0_C1_B_HEX != "") $readmemh({WEIGHT_HEX_DIR, B0_C1_B_HEX}, b0_c1_bmem);
                if (B0_C2_B_HEX != "") $readmemh({WEIGHT_HEX_DIR, B0_C2_B_HEX}, b0_c2_bmem);
                if (B0_SK_B_HEX != "") $readmemh({WEIGHT_HEX_DIR, B0_SK_B_HEX}, b0_sk_bmem);
                if (B1_C1_B_HEX != "") $readmemh({WEIGHT_HEX_DIR, B1_C1_B_HEX}, b1_c1_bmem);
                if (B1_C2_B_HEX != "") $readmemh({WEIGHT_HEX_DIR, B1_C2_B_HEX}, b1_c2_bmem);
                if (B2_C1_B_HEX != "") $readmemh({WEIGHT_HEX_DIR, B2_C1_B_HEX}, b2_c1_bmem);
                if (B2_C2_B_HEX != "") $readmemh({WEIGHT_HEX_DIR, B2_C2_B_HEX}, b2_c2_bmem);
                if (FL0_W_HEX   != "") $readmemh({WEIGHT_HEX_DIR, FL0_W_HEX}, fl0_wmem);
                if (FL0_B_HEX   != "") $readmemh({WEIGHT_HEX_DIR, FL0_B_HEX}, fl0_bmem);
                if (FL1_W_HEX   != "") $readmemh({WEIGHT_HEX_DIR, FL1_W_HEX}, fl1_wmem);
                if (FL1_B_HEX   != "") $readmemh({WEIGHT_HEX_DIR, FL1_B_HEX}, fl1_bmem);
                if (FL2_W_HEX   != "") $readmemh({WEIGHT_HEX_DIR, FL2_W_HEX}, fl2_wmem);
                if (FL2_B_HEX   != "") $readmemh({WEIGHT_HEX_DIR, FL2_B_HEX}, fl2_bmem);
            end

            if (USE_BANKED_TCN_WEIGHT_MEM) begin : g_banked_tcn_weight_mem
                for (genvar p = 0; p < N_PAR; p++) begin : g_tcn_wbank
                    (* ram_style = "block" *) logic signed [15:0] b0_c1_wmem [0:B0_C1_W_BANK_DEPTH-1];
                    (* ram_style = "block" *) logic signed [15:0] b0_c2_wmem [0:B0_C2_W_BANK_DEPTH-1];
                    (* ram_style = "block" *) logic signed [15:0] b0_sk_wmem [0:B0_SK_W_BANK_DEPTH-1];
                    (* ram_style = "block" *) logic signed [15:0] b1_c1_wmem [0:B1_C1_W_BANK_DEPTH-1];
                    (* ram_style = "block" *) logic signed [15:0] b1_c2_wmem [0:B1_C2_W_BANK_DEPTH-1];
                    (* ram_style = "block" *) logic signed [15:0] b2_c1_wmem [0:B2_C1_W_BANK_DEPTH-1];
                    (* ram_style = "block" *) logic signed [15:0] b2_c2_wmem [0:B2_C2_W_BANK_DEPTH-1];
                    if (p == 0) begin : g_init
                        initial begin
                            if (B0_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C1_W_HEX, ".b0"}, b0_c1_wmem);
                            if (B0_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C2_W_HEX, ".b0"}, b0_c2_wmem);
                            if (B0_SK_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_SK_W_HEX, ".b0"}, b0_sk_wmem);
                            if (B1_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C1_W_HEX, ".b0"}, b1_c1_wmem);
                            if (B1_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C2_W_HEX, ".b0"}, b1_c2_wmem);
                            if (B2_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C1_W_HEX, ".b0"}, b2_c1_wmem);
                            if (B2_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C2_W_HEX, ".b0"}, b2_c2_wmem);
                        end
                    end else if (p == 1) begin : g_init
                        initial begin
                            if (B0_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C1_W_HEX, ".b1"}, b0_c1_wmem);
                            if (B0_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C2_W_HEX, ".b1"}, b0_c2_wmem);
                            if (B0_SK_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_SK_W_HEX, ".b1"}, b0_sk_wmem);
                            if (B1_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C1_W_HEX, ".b1"}, b1_c1_wmem);
                            if (B1_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C2_W_HEX, ".b1"}, b1_c2_wmem);
                            if (B2_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C1_W_HEX, ".b1"}, b2_c1_wmem);
                            if (B2_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C2_W_HEX, ".b1"}, b2_c2_wmem);
                        end
                    end else if (p == 2) begin : g_init
                        initial begin
                            if (B0_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C1_W_HEX, ".b2"}, b0_c1_wmem);
                            if (B0_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C2_W_HEX, ".b2"}, b0_c2_wmem);
                            if (B0_SK_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_SK_W_HEX, ".b2"}, b0_sk_wmem);
                            if (B1_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C1_W_HEX, ".b2"}, b1_c1_wmem);
                            if (B1_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C2_W_HEX, ".b2"}, b1_c2_wmem);
                            if (B2_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C1_W_HEX, ".b2"}, b2_c1_wmem);
                            if (B2_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C2_W_HEX, ".b2"}, b2_c2_wmem);
                        end
                    end else if (p == 3) begin : g_init
                        initial begin
                            if (B0_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C1_W_HEX, ".b3"}, b0_c1_wmem);
                            if (B0_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C2_W_HEX, ".b3"}, b0_c2_wmem);
                            if (B0_SK_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_SK_W_HEX, ".b3"}, b0_sk_wmem);
                            if (B1_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C1_W_HEX, ".b3"}, b1_c1_wmem);
                            if (B1_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C2_W_HEX, ".b3"}, b1_c2_wmem);
                            if (B2_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C1_W_HEX, ".b3"}, b2_c1_wmem);
                            if (B2_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C2_W_HEX, ".b3"}, b2_c2_wmem);
                        end
                    end else if (p == 4) begin : g_init
                        initial begin
                            if (B0_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C1_W_HEX, ".b4"}, b0_c1_wmem);
                            if (B0_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C2_W_HEX, ".b4"}, b0_c2_wmem);
                            if (B0_SK_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_SK_W_HEX, ".b4"}, b0_sk_wmem);
                            if (B1_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C1_W_HEX, ".b4"}, b1_c1_wmem);
                            if (B1_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C2_W_HEX, ".b4"}, b1_c2_wmem);
                            if (B2_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C1_W_HEX, ".b4"}, b2_c1_wmem);
                            if (B2_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C2_W_HEX, ".b4"}, b2_c2_wmem);
                        end
                    end else if (p == 5) begin : g_init
                        initial begin
                            if (B0_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C1_W_HEX, ".b5"}, b0_c1_wmem);
                            if (B0_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C2_W_HEX, ".b5"}, b0_c2_wmem);
                            if (B0_SK_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_SK_W_HEX, ".b5"}, b0_sk_wmem);
                            if (B1_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C1_W_HEX, ".b5"}, b1_c1_wmem);
                            if (B1_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C2_W_HEX, ".b5"}, b1_c2_wmem);
                            if (B2_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C1_W_HEX, ".b5"}, b2_c1_wmem);
                            if (B2_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C2_W_HEX, ".b5"}, b2_c2_wmem);
                        end
                    end else if (p == 6) begin : g_init
                        initial begin
                            if (B0_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C1_W_HEX, ".b6"}, b0_c1_wmem);
                            if (B0_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C2_W_HEX, ".b6"}, b0_c2_wmem);
                            if (B0_SK_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_SK_W_HEX, ".b6"}, b0_sk_wmem);
                            if (B1_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C1_W_HEX, ".b6"}, b1_c1_wmem);
                            if (B1_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C2_W_HEX, ".b6"}, b1_c2_wmem);
                            if (B2_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C1_W_HEX, ".b6"}, b2_c1_wmem);
                            if (B2_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C2_W_HEX, ".b6"}, b2_c2_wmem);
                        end
                    end else if (p == 7) begin : g_init
                        initial begin
                            if (B0_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C1_W_HEX, ".b7"}, b0_c1_wmem);
                            if (B0_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C2_W_HEX, ".b7"}, b0_c2_wmem);
                            if (B0_SK_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_SK_W_HEX, ".b7"}, b0_sk_wmem);
                            if (B1_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C1_W_HEX, ".b7"}, b1_c1_wmem);
                            if (B1_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C2_W_HEX, ".b7"}, b1_c2_wmem);
                            if (B2_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C1_W_HEX, ".b7"}, b2_c1_wmem);
                            if (B2_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C2_W_HEX, ".b7"}, b2_c2_wmem);
                        end
                    end else if (p == 8) begin : g_init
                        initial begin
                            if (B0_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C1_W_HEX, ".b8"}, b0_c1_wmem);
                            if (B0_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C2_W_HEX, ".b8"}, b0_c2_wmem);
                            if (B0_SK_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_SK_W_HEX, ".b8"}, b0_sk_wmem);
                            if (B1_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C1_W_HEX, ".b8"}, b1_c1_wmem);
                            if (B1_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C2_W_HEX, ".b8"}, b1_c2_wmem);
                            if (B2_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C1_W_HEX, ".b8"}, b2_c1_wmem);
                            if (B2_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C2_W_HEX, ".b8"}, b2_c2_wmem);
                        end
                    end else if (p == 9) begin : g_init
                        initial begin
                            if (B0_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C1_W_HEX, ".b9"}, b0_c1_wmem);
                            if (B0_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C2_W_HEX, ".b9"}, b0_c2_wmem);
                            if (B0_SK_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_SK_W_HEX, ".b9"}, b0_sk_wmem);
                            if (B1_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C1_W_HEX, ".b9"}, b1_c1_wmem);
                            if (B1_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C2_W_HEX, ".b9"}, b1_c2_wmem);
                            if (B2_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C1_W_HEX, ".b9"}, b2_c1_wmem);
                            if (B2_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C2_W_HEX, ".b9"}, b2_c2_wmem);
                        end
                    end else if (p == 10) begin : g_init
                        initial begin
                            if (B0_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C1_W_HEX, ".b10"}, b0_c1_wmem);
                            if (B0_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C2_W_HEX, ".b10"}, b0_c2_wmem);
                            if (B0_SK_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_SK_W_HEX, ".b10"}, b0_sk_wmem);
                            if (B1_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C1_W_HEX, ".b10"}, b1_c1_wmem);
                            if (B1_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C2_W_HEX, ".b10"}, b1_c2_wmem);
                            if (B2_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C1_W_HEX, ".b10"}, b2_c1_wmem);
                            if (B2_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C2_W_HEX, ".b10"}, b2_c2_wmem);
                        end
                    end else if (p == 11) begin : g_init
                        initial begin
                            if (B0_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C1_W_HEX, ".b11"}, b0_c1_wmem);
                            if (B0_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C2_W_HEX, ".b11"}, b0_c2_wmem);
                            if (B0_SK_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_SK_W_HEX, ".b11"}, b0_sk_wmem);
                            if (B1_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C1_W_HEX, ".b11"}, b1_c1_wmem);
                            if (B1_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C2_W_HEX, ".b11"}, b1_c2_wmem);
                            if (B2_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C1_W_HEX, ".b11"}, b2_c1_wmem);
                            if (B2_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C2_W_HEX, ".b11"}, b2_c2_wmem);
                        end
                    end else if (p == 12) begin : g_init
                        initial begin
                            if (B0_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C1_W_HEX, ".b12"}, b0_c1_wmem);
                            if (B0_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C2_W_HEX, ".b12"}, b0_c2_wmem);
                            if (B0_SK_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_SK_W_HEX, ".b12"}, b0_sk_wmem);
                            if (B1_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C1_W_HEX, ".b12"}, b1_c1_wmem);
                            if (B1_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C2_W_HEX, ".b12"}, b1_c2_wmem);
                            if (B2_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C1_W_HEX, ".b12"}, b2_c1_wmem);
                            if (B2_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C2_W_HEX, ".b12"}, b2_c2_wmem);
                        end
                    end else if (p == 13) begin : g_init
                        initial begin
                            if (B0_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C1_W_HEX, ".b13"}, b0_c1_wmem);
                            if (B0_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C2_W_HEX, ".b13"}, b0_c2_wmem);
                            if (B0_SK_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_SK_W_HEX, ".b13"}, b0_sk_wmem);
                            if (B1_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C1_W_HEX, ".b13"}, b1_c1_wmem);
                            if (B1_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C2_W_HEX, ".b13"}, b1_c2_wmem);
                            if (B2_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C1_W_HEX, ".b13"}, b2_c1_wmem);
                            if (B2_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C2_W_HEX, ".b13"}, b2_c2_wmem);
                        end
                    end else if (p == 14) begin : g_init
                        initial begin
                            if (B0_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C1_W_HEX, ".b14"}, b0_c1_wmem);
                            if (B0_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C2_W_HEX, ".b14"}, b0_c2_wmem);
                            if (B0_SK_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_SK_W_HEX, ".b14"}, b0_sk_wmem);
                            if (B1_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C1_W_HEX, ".b14"}, b1_c1_wmem);
                            if (B1_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C2_W_HEX, ".b14"}, b1_c2_wmem);
                            if (B2_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C1_W_HEX, ".b14"}, b2_c1_wmem);
                            if (B2_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C2_W_HEX, ".b14"}, b2_c2_wmem);
                        end
                    end else begin : g_init
                        initial begin
                            if (B0_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C1_W_HEX, ".b15"}, b0_c1_wmem);
                            if (B0_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_C2_W_HEX, ".b15"}, b0_c2_wmem);
                            if (B0_SK_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B0_SK_W_HEX, ".b15"}, b0_sk_wmem);
                            if (B1_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C1_W_HEX, ".b15"}, b1_c1_wmem);
                            if (B1_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B1_C2_W_HEX, ".b15"}, b1_c2_wmem);
                            if (B2_C1_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C1_W_HEX, ".b15"}, b2_c1_wmem);
                            if (B2_C2_W_HEX != "") $readmemh({TCN_BANK_HEX_DIR, B2_C2_W_HEX, ".b15"}, b2_c2_wmem);
                        end
                    end

                    always_ff @(posedge clk) begin
                        if (b0_c1_w_rd_en) b0_c1_w_rd_data_int[p] <= b0_c1_wmem[int'(b0_c1_w_rd_addr)];
                        if (b0_c2_w_rd_en) b0_c2_w_rd_data_int[p] <= b0_c2_wmem[int'(b0_c2_w_rd_addr)];
                        if (b0_sk_w_rd_en) b0_sk_w_rd_data_int[p] <= b0_sk_wmem[int'(b0_sk_w_rd_addr)];
                        if (b1_c1_w_rd_en) b1_c1_w_rd_data_int[p] <= b1_c1_wmem[int'(b1_c1_w_rd_addr)];
                        if (b1_c2_w_rd_en) b1_c2_w_rd_data_int[p] <= b1_c2_wmem[int'(b1_c2_w_rd_addr)];
                        if (b2_c1_w_rd_en) b2_c1_w_rd_data_int[p] <= b2_c1_wmem[int'(b2_c1_w_rd_addr)];
                        if (b2_c2_w_rd_en) b2_c2_w_rd_data_int[p] <= b2_c2_wmem[int'(b2_c2_w_rd_addr)];
                    end
                end

                always_ff @(posedge clk) begin
                    if (b0_c1_b_rd_en) b0_c1_b_rd_data_int <= b0_c1_bmem[int'(b0_c1_b_rd_addr)];
                    if (b0_c2_b_rd_en) b0_c2_b_rd_data_int <= b0_c2_bmem[int'(b0_c2_b_rd_addr)];
                    if (b0_sk_b_rd_en) b0_sk_b_rd_data_int <= b0_sk_bmem[int'(b0_sk_b_rd_addr)];
                    if (b1_c1_b_rd_en) b1_c1_b_rd_data_int <= b1_c1_bmem[int'(b1_c1_b_rd_addr)];
                    if (b1_c2_b_rd_en) b1_c2_b_rd_data_int <= b1_c2_bmem[int'(b1_c2_b_rd_addr)];
                    if (b2_c1_b_rd_en) b2_c1_b_rd_data_int <= b2_c1_bmem[int'(b2_c1_b_rd_addr)];
                    if (b2_c2_b_rd_en) b2_c2_b_rd_data_int <= b2_c2_bmem[int'(b2_c2_b_rd_addr)];

                    if (fl0_w_rd_en) fl0_w_rd_data_int <= fl0_wmem[int'(fl0_w_rd_addr)];
                    if (fl0_b_rd_en) fl0_b_rd_data_int <= fl0_bmem[int'(fl0_b_rd_addr)];
                    if (fl1_w_rd_en) fl1_w_rd_data_int <= fl1_wmem[int'(fl1_w_rd_addr)];
                    if (fl1_b_rd_en) fl1_b_rd_data_int <= fl1_bmem[int'(fl1_b_rd_addr)];
                    if (fl2_w_rd_en) fl2_w_rd_data_int <= fl2_wmem[int'(fl2_w_rd_addr)];
                    if (fl2_b_rd_en) fl2_b_rd_data_int <= fl2_bmem[int'(fl2_b_rd_addr)];
                end
            end else begin : g_flat_tcn_weight_mem
                (* ram_style = "block" *) logic signed [15:0] b0_c1_wmem [0:B0_C1_W_COUNT-1];
                (* ram_style = "block" *) logic signed [15:0] b0_c2_wmem [0:B0_C2_W_COUNT-1];
                (* ram_style = "block" *) logic signed [15:0] b0_sk_wmem [0:B0_SK_W_COUNT-1];
                (* ram_style = "block" *) logic signed [15:0] b1_c1_wmem [0:B1_C1_W_COUNT-1];
                (* ram_style = "block" *) logic signed [15:0] b1_c2_wmem [0:B1_C2_W_COUNT-1];
                (* ram_style = "block" *) logic signed [15:0] b2_c1_wmem [0:B2_C1_W_COUNT-1];
                (* ram_style = "block" *) logic signed [15:0] b2_c2_wmem [0:B2_C2_W_COUNT-1];

                initial begin
                    if (B0_C1_W_HEX != "") $readmemh({WEIGHT_HEX_DIR, B0_C1_W_HEX}, b0_c1_wmem);
                    if (B0_C2_W_HEX != "") $readmemh({WEIGHT_HEX_DIR, B0_C2_W_HEX}, b0_c2_wmem);
                    if (B0_SK_W_HEX != "") $readmemh({WEIGHT_HEX_DIR, B0_SK_W_HEX}, b0_sk_wmem);
                    if (B1_C1_W_HEX != "") $readmemh({WEIGHT_HEX_DIR, B1_C1_W_HEX}, b1_c1_wmem);
                    if (B1_C2_W_HEX != "") $readmemh({WEIGHT_HEX_DIR, B1_C2_W_HEX}, b1_c2_wmem);
                    if (B2_C1_W_HEX != "") $readmemh({WEIGHT_HEX_DIR, B2_C1_W_HEX}, b2_c1_wmem);
                    if (B2_C2_W_HEX != "") $readmemh({WEIGHT_HEX_DIR, B2_C2_W_HEX}, b2_c2_wmem);
                end

                always_ff @(posedge clk) begin
                    if (b0_c1_w_rd_en) for (int p = 0; p < N_PAR; p++) b0_c1_w_rd_data_int[p] <= b0_c1_wmem[remap_idx(int'(b0_c1_w_rd_addr), p, B0_C1_TAPS)];
                    if (b0_c2_w_rd_en) for (int p = 0; p < N_PAR; p++) b0_c2_w_rd_data_int[p] <= b0_c2_wmem[remap_idx(int'(b0_c2_w_rd_addr), p, B0_C2_TAPS)];
                    if (b0_sk_w_rd_en) for (int p = 0; p < N_PAR; p++) b0_sk_w_rd_data_int[p] <= b0_sk_wmem[remap_idx(int'(b0_sk_w_rd_addr), p, B0_SK_TAPS)];
                    if (b1_c1_w_rd_en) for (int p = 0; p < N_PAR; p++) b1_c1_w_rd_data_int[p] <= b1_c1_wmem[remap_idx(int'(b1_c1_w_rd_addr), p, B1_C1_TAPS)];
                    if (b1_c2_w_rd_en) for (int p = 0; p < N_PAR; p++) b1_c2_w_rd_data_int[p] <= b1_c2_wmem[remap_idx(int'(b1_c2_w_rd_addr), p, B1_C2_TAPS)];
                    if (b2_c1_w_rd_en) for (int p = 0; p < N_PAR; p++) b2_c1_w_rd_data_int[p] <= b2_c1_wmem[remap_idx(int'(b2_c1_w_rd_addr), p, B2_C1_TAPS)];
                    if (b2_c2_w_rd_en) for (int p = 0; p < N_PAR; p++) b2_c2_w_rd_data_int[p] <= b2_c2_wmem[remap_idx(int'(b2_c2_w_rd_addr), p, B2_C2_TAPS)];

                    if (b0_c1_b_rd_en) b0_c1_b_rd_data_int <= b0_c1_bmem[int'(b0_c1_b_rd_addr)];
                    if (b0_c2_b_rd_en) b0_c2_b_rd_data_int <= b0_c2_bmem[int'(b0_c2_b_rd_addr)];
                    if (b0_sk_b_rd_en) b0_sk_b_rd_data_int <= b0_sk_bmem[int'(b0_sk_b_rd_addr)];
                    if (b1_c1_b_rd_en) b1_c1_b_rd_data_int <= b1_c1_bmem[int'(b1_c1_b_rd_addr)];
                    if (b1_c2_b_rd_en) b1_c2_b_rd_data_int <= b1_c2_bmem[int'(b1_c2_b_rd_addr)];
                    if (b2_c1_b_rd_en) b2_c1_b_rd_data_int <= b2_c1_bmem[int'(b2_c1_b_rd_addr)];
                    if (b2_c2_b_rd_en) b2_c2_b_rd_data_int <= b2_c2_bmem[int'(b2_c2_b_rd_addr)];

                    if (fl0_w_rd_en) fl0_w_rd_data_int <= fl0_wmem[int'(fl0_w_rd_addr)];
                    if (fl0_b_rd_en) fl0_b_rd_data_int <= fl0_bmem[int'(fl0_b_rd_addr)];
                    if (fl1_w_rd_en) fl1_w_rd_data_int <= fl1_wmem[int'(fl1_w_rd_addr)];
                    if (fl1_b_rd_en) fl1_b_rd_data_int <= fl1_bmem[int'(fl1_b_rd_addr)];
                    if (fl2_w_rd_en) fl2_w_rd_data_int <= fl2_wmem[int'(fl2_w_rd_addr)];
                    if (fl2_b_rd_en) fl2_b_rd_data_int <= fl2_bmem[int'(fl2_b_rd_addr)];
                end
            end
        end
    endgenerate

    // Inference busy = feature compute busy OR TCN/FNN still running
    // Use a simple latch: set on trigger, clear on y_valid
    logic inf_running;
    always_ff @(posedge clk) begin
        if (!rst_n)    inf_running <= 1'b0;
        else if (trigger) inf_running <= 1'b1;
        else if (y_valid) inf_running <= 1'b0;
    end

    // ════════════════════════════════════════════════════════════════════
    // 1. AXI-Lite Control Slave
    // ════════════════════════════════════════════════════════════════════
    axi_lite_ctrl #(
        .AXI_ADDR_W(AXI_ADDR_W), .AUG_DIM(AUG_DIM), .D_OUT(D_OUT)
    ) u_axi (
        .aclk(clk), .aresetn(rst_n),
        // AXI bus
        .s_awaddr(s_awaddr), .s_awvalid(s_awvalid), .s_awready(s_awready),
        .s_wdata(s_wdata), .s_wstrb(s_wstrb), .s_wvalid(s_wvalid), .s_wready(s_wready),
        .s_bresp(s_bresp), .s_bvalid(s_bvalid), .s_bready(s_bready),
        .s_araddr(s_araddr), .s_arvalid(s_arvalid), .s_arready(s_arready),
        .s_rdata(s_rdata), .s_rresp(s_rresp), .s_rvalid(s_rvalid), .s_rready(s_rready),
        // Controls
        .push_valid(push_valid), .push_data(push_data),
        .trigger_inference(trigger),
        .clear_buffer(clear_buffer),
        // Timestamps
        .ts_month(ts_month), .ts_day(ts_day),
        .ts_hour(ts_hour), .ts_minute(ts_minute),
        .ts_dow(ts_dow), .ts_week(ts_week),
        // Feature readback
        .aug_feat_in(aug_feats),
        // Status
        .inf_busy(inf_running), .inf_done(feat_done),
        .fill_count(fill_count),
        // Results
        .y_valid(y_valid), .y_data(y_data)
    );

    // ════════════════════════════════════════════════════════════════════
    // 2. Augmented Feature Compute + Sample Buffer
    // ════════════════════════════════════════════════════════════════════
    // Convert push_data (scalar) to array[1] for inference_top
    logic signed [15:0] x_data_arr [TCN_IN];
    assign x_data_arr[0] = tcn_x_data;

    aug_feature_compute #(
        .T_LEN(T_LEN), .AUG_DIM(AUG_DIM),
        .IN_FRAC(B0_IN_FRAC), .AUG_FRAC(AUG_FRAC)
    ) u_feat (
        .clk(clk), .rst_n(rst_n),
        .push_valid(push_valid), .push_data(push_data),
        .ts_month(ts_month), .ts_day(ts_day),
        .ts_hour(ts_hour), .ts_minute(ts_minute),
        .ts_dow(ts_dow), .ts_week(ts_week),
        .trigger(trigger), .clear_buffer(clear_buffer),
        .busy(feat_busy), .done(feat_done),
        .aug_data(aug_feats),
        .x_valid(tcn_x_valid), .x_data(tcn_x_data),
        .fill_count(fill_count)
    );

    // ════════════════════════════════════════════════════════════════════
    // 3. Inference Pipeline  (TCN → concat → FNN)
    // ════════════════════════════════════════════════════════════════════
    inference_top #(
        .TCN_IN(TCN_IN), .C(C), .K(K), .T_LEN(T_LEN), .N_PAR(N_PAR),
        .AUG_DIM(AUG_DIM), .D_HIDDEN(D_HIDDEN), .D_OUT(D_OUT),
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
        .AUG_FRAC(AUG_FRAC), .CONCAT_FRAC(CONCAT_FRAC),
        .FNN_L0_W_FRAC(FNN_L0_W_FRAC), .FNN_L0_OUT_FRAC(FNN_L0_OUT_FRAC),
        .FNN_L1_W_FRAC(FNN_L1_W_FRAC), .FNN_L1_OUT_FRAC(FNN_L1_OUT_FRAC),
        .FNN_L2_W_FRAC(FNN_L2_W_FRAC), .FNN_L2_OUT_FRAC(FNN_L2_OUT_FRAC),
        .B0_C1_W_ADDR_W(B0_C1_W_ADDR_W), .B0_C1_B_ADDR_W(B0_C1_B_ADDR_W),
        .B0_C2_W_ADDR_W(B0_C2_W_ADDR_W), .B0_C2_B_ADDR_W(B0_C2_B_ADDR_W),
        .B0_SK_W_ADDR_W(B0_SK_W_ADDR_W), .B0_SK_B_ADDR_W(B0_SK_B_ADDR_W),
        .B1_C1_W_ADDR_W(B1_C1_W_ADDR_W), .B1_C1_B_ADDR_W(B1_C1_B_ADDR_W),
        .B1_C2_W_ADDR_W(B1_C2_W_ADDR_W), .B1_C2_B_ADDR_W(B1_C2_B_ADDR_W),
        .B2_C1_W_ADDR_W(B2_C1_W_ADDR_W), .B2_C1_B_ADDR_W(B2_C1_B_ADDR_W),
        .B2_C2_W_ADDR_W(B2_C2_W_ADDR_W), .B2_C2_B_ADDR_W(B2_C2_B_ADDR_W),
        .FL0_W_ADDR_W(FL0_W_ADDR_W), .FL0_B_ADDR_W(FL0_B_ADDR_W),
        .FL1_W_ADDR_W(FL1_W_ADDR_W), .FL1_B_ADDR_W(FL1_B_ADDR_W),
        .FL2_W_ADDR_W(FL2_W_ADDR_W), .FL2_B_ADDR_W(FL2_B_ADDR_W)
    ) u_inf (
        .clk(clk), .rst_n(rst_n),
        .x_valid(tcn_x_valid), .x_data(x_data_arr),
        .aug_data(aug_feats),
        .y_valid(y_valid), .y_data(y_data),
        .pool_valid(pool_valid), .pool_data(pool_data),
        // Weight BRAM read interface (internal-memory muxed by default)
        .b0_c1_w_rd_en(b0_c1_w_rd_en), .b0_c1_w_rd_addr(b0_c1_w_rd_addr), .b0_c1_w_rd_data(b0_c1_w_rd_data_mux),
        .b0_c1_b_rd_en(b0_c1_b_rd_en), .b0_c1_b_rd_addr(b0_c1_b_rd_addr), .b0_c1_b_rd_data(b0_c1_b_rd_data_mux),
        .b0_c2_w_rd_en(b0_c2_w_rd_en), .b0_c2_w_rd_addr(b0_c2_w_rd_addr), .b0_c2_w_rd_data(b0_c2_w_rd_data_mux),
        .b0_c2_b_rd_en(b0_c2_b_rd_en), .b0_c2_b_rd_addr(b0_c2_b_rd_addr), .b0_c2_b_rd_data(b0_c2_b_rd_data_mux),
        .b0_sk_w_rd_en(b0_sk_w_rd_en), .b0_sk_w_rd_addr(b0_sk_w_rd_addr), .b0_sk_w_rd_data(b0_sk_w_rd_data_mux),
        .b0_sk_b_rd_en(b0_sk_b_rd_en), .b0_sk_b_rd_addr(b0_sk_b_rd_addr), .b0_sk_b_rd_data(b0_sk_b_rd_data_mux),
        .b1_c1_w_rd_en(b1_c1_w_rd_en), .b1_c1_w_rd_addr(b1_c1_w_rd_addr), .b1_c1_w_rd_data(b1_c1_w_rd_data_mux),
        .b1_c1_b_rd_en(b1_c1_b_rd_en), .b1_c1_b_rd_addr(b1_c1_b_rd_addr), .b1_c1_b_rd_data(b1_c1_b_rd_data_mux),
        .b1_c2_w_rd_en(b1_c2_w_rd_en), .b1_c2_w_rd_addr(b1_c2_w_rd_addr), .b1_c2_w_rd_data(b1_c2_w_rd_data_mux),
        .b1_c2_b_rd_en(b1_c2_b_rd_en), .b1_c2_b_rd_addr(b1_c2_b_rd_addr), .b1_c2_b_rd_data(b1_c2_b_rd_data_mux),
        .b2_c1_w_rd_en(b2_c1_w_rd_en), .b2_c1_w_rd_addr(b2_c1_w_rd_addr), .b2_c1_w_rd_data(b2_c1_w_rd_data_mux),
        .b2_c1_b_rd_en(b2_c1_b_rd_en), .b2_c1_b_rd_addr(b2_c1_b_rd_addr), .b2_c1_b_rd_data(b2_c1_b_rd_data_mux),
        .b2_c2_w_rd_en(b2_c2_w_rd_en), .b2_c2_w_rd_addr(b2_c2_w_rd_addr), .b2_c2_w_rd_data(b2_c2_w_rd_data_mux),
        .b2_c2_b_rd_en(b2_c2_b_rd_en), .b2_c2_b_rd_addr(b2_c2_b_rd_addr), .b2_c2_b_rd_data(b2_c2_b_rd_data_mux),
        .fl0_w_rd_en(fl0_w_rd_en), .fl0_w_rd_addr(fl0_w_rd_addr), .fl0_w_rd_data(fl0_w_rd_data_mux),
        .fl0_b_rd_en(fl0_b_rd_en), .fl0_b_rd_addr(fl0_b_rd_addr), .fl0_b_rd_data(fl0_b_rd_data_mux),
        .fl1_w_rd_en(fl1_w_rd_en), .fl1_w_rd_addr(fl1_w_rd_addr), .fl1_w_rd_data(fl1_w_rd_data_mux),
        .fl1_b_rd_en(fl1_b_rd_en), .fl1_b_rd_addr(fl1_b_rd_addr), .fl1_b_rd_data(fl1_b_rd_data_mux),
        .fl2_w_rd_en(fl2_w_rd_en), .fl2_w_rd_addr(fl2_w_rd_addr), .fl2_w_rd_data(fl2_w_rd_data_mux),
        .fl2_b_rd_en(fl2_b_rd_en), .fl2_b_rd_addr(fl2_b_rd_addr), .fl2_b_rd_data(fl2_b_rd_data_mux)
    );

endmodule
