// ============================================================================
// tcn_backbone_shared.sv — Resource-shared TCN backbone
// ============================================================================
// Same function as tcn_backbone_fast but uses a SINGLE temporal_block_rt
// instance for Blocks 1 and 2, saving ~20K LUTs on Zynq-7020.
//
// Architecture:
//   Block 0: dedicated temporal_block_fast (C_IN=1, skip projection)
//   Blocks 1+2: shared temporal_block_rt (C_IN=C_OUT=64)
//     – Pass 1: configured as Block 1 (dilation=2, Block 1 Q-format)
//     – Intermediate result stored in BRAM inter-pass buffer
//     – Pass 2: configured as Block 2 (dilation=4, Block 2 Q-format)
//   AvgPool: same as before
//
// Latency impact: +~4K cycles for replay (~1.5% overhead).
// Resource savings: eliminates one full 64-ch temporal block (~20K LUTs).
//
// Port interface is IDENTICAL to tcn_backbone_fast — drop-in replacement.
// ============================================================================

module tcn_backbone_shared
    import nn_pkg::*;
#(
    parameter int TCN_IN  = 1,
    parameter int C       = 64,
    parameter int K       = 3,
    parameter int T_LEN   = 64,
    parameter int N_PAR   = 16,
    // Q-format per block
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

    // ── Block 0 weight BRAMs ─────────────────────────────────────────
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

    // ── Derived constants ────────────────────────────────────────────
    localparam int SH_C1_W_AW = (B1_C1_W_ADDR_W > B2_C1_W_ADDR_W) ? B1_C1_W_ADDR_W : B2_C1_W_ADDR_W;
    localparam int SH_C1_B_AW = (B1_C1_B_ADDR_W > B2_C1_B_ADDR_W) ? B1_C1_B_ADDR_W : B2_C1_B_ADDR_W;
    localparam int SH_C2_W_AW = (B1_C2_W_ADDR_W > B2_C2_W_ADDR_W) ? B1_C2_W_ADDR_W : B2_C2_W_ADDR_W;
    localparam int SH_C2_B_AW = (B1_C2_B_ADDR_W > B2_C2_B_ADDR_W) ? B1_C2_B_ADDR_W : B2_C2_B_ADDR_W;

    // Q-format shifts for shared block
    localparam int B1_SHIFT_C1 = B1_IN_FRAC + B1_C1_W_FRAC - B1_C1_OUT_FRAC;
    localparam int B2_SHIFT_C1 = B2_IN_FRAC + B2_C1_W_FRAC - B2_C1_OUT_FRAC;

    // Verify C2 shift and RES_B_SHIFT are same for both (required for sharing)
    localparam int B1_SHIFT_C2 = B1_C1_OUT_FRAC + B1_C2_W_FRAC - B1_C2_OUT_FRAC;
    localparam int B2_SHIFT_C2 = B2_C1_OUT_FRAC + B2_C2_W_FRAC - B2_C2_OUT_FRAC;
    initial begin
        if (B1_SHIFT_C2 != B2_SHIFT_C2)
            $fatal(1, "tcn_backbone_shared: SHIFT_C2 must be same for B1/B2");
        if (B1_RES_B_SHIFT != B2_RES_B_SHIFT)
            $fatal(1, "tcn_backbone_shared: RES_B_SHIFT must be same for B1/B2");
        if (B1_C1_OUT_FRAC != B2_C1_OUT_FRAC)
            $fatal(1, "tcn_backbone_shared: C1_OUT_FRAC must be same for B1/B2");
    end

    // ── Inter-pass buffer (BRAM, sequential channel access) ──────────
    // Stores Block 1 output for replay as Block 2 input.
    // addr = t * C + ch, depth = T_LEN * C
    localparam int IBUF_DEPTH = T_LEN * C;      // 4096
    localparam int IBUF_AW    = $clog2(IBUF_DEPTH);

    (* ram_style = "block" *) logic [15:0] ibuf [IBUF_DEPTH];

    logic               ibuf_wen;
    logic [IBUF_AW-1:0] ibuf_waddr;
    logic [15:0]         ibuf_wdata;
    logic               ibuf_ren;
    logic [IBUF_AW-1:0] ibuf_raddr;
    logic [15:0]         ibuf_rdata;

    always_ff @(posedge clk) begin
        if (ibuf_wen) ibuf[ibuf_waddr] <= ibuf_wdata;
        if (ibuf_ren) ibuf_rdata       <= ibuf[ibuf_raddr];
    end

    // ── Block 0 ──────────────────────────────────────────────────────
    logic              b01_valid; logic signed [15:0] b01_data [C];

    // Tie-off for unused skip-projection ports (blocks 1 & 2 don't have skip)
    logic signed [15:0] sk_w_zero [N_PAR];
    for (genvar g = 0; g < N_PAR; g++) assign sk_w_zero[g] = 16'sd0;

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

    // ── Shared block (Blocks 1 & 2) ─────────────────────────────────
    logic                    sh_cfg_sel;  // 0 = Block 1 (config A), 1 = Block 2 (config B)

    logic                    sh_x_valid;
    logic signed [15:0]      sh_x_data [C];
    logic                    sh_y_valid;
    logic signed [15:0]      sh_y_data [C];

    // Shared block BRAM ports (internal wires)
    logic                    sh_c1_w_rd_en;
    logic [SH_C1_W_AW-1:0]  sh_c1_w_rd_addr;
    logic signed [15:0]      sh_c1_w_rd_data [N_PAR];
    logic                    sh_c1_b_rd_en;
    logic [SH_C1_B_AW-1:0]  sh_c1_b_rd_addr;
    logic signed [31:0]      sh_c1_b_rd_data;
    logic                    sh_c2_w_rd_en;
    logic [SH_C2_W_AW-1:0]  sh_c2_w_rd_addr;
    logic signed [15:0]      sh_c2_w_rd_data [N_PAR];
    logic                    sh_c2_b_rd_en;
    logic [SH_C2_B_AW-1:0]  sh_c2_b_rd_addr;
    logic signed [31:0]      sh_c2_b_rd_data;

    temporal_block_rt #(
        .C(C), .K(K), .T_LEN(T_LEN), .N_PAR(N_PAR),
        .DILATION_A(2), .DILATION_B(4),
        .SHIFT_C1_A(B1_SHIFT_C1), .SHIFT_C1_B(B2_SHIFT_C1),
        .RES_A_SHIFT_A(B1_RES_A_SHIFT), .RES_A_SHIFT_B(B2_RES_A_SHIFT),
        .SHIFT_C2(B1_SHIFT_C2), .RES_B_SHIFT(B1_RES_B_SHIFT),
        .C1_W_ADDR_W(SH_C1_W_AW), .C1_B_ADDR_W(SH_C1_B_AW),
        .C2_W_ADDR_W(SH_C2_W_AW), .C2_B_ADDR_W(SH_C2_B_AW)
    ) u_shared (
        .clk(clk), .rst_n(rst_n),
        .cfg_sel(sh_cfg_sel),
        .x_valid(sh_x_valid), .x_data(sh_x_data),
        .y_valid(sh_y_valid), .y_data(sh_y_data),
        .c1_w_rd_en(sh_c1_w_rd_en), .c1_w_rd_addr(sh_c1_w_rd_addr), .c1_w_rd_data(sh_c1_w_rd_data),
        .c1_b_rd_en(sh_c1_b_rd_en), .c1_b_rd_addr(sh_c1_b_rd_addr), .c1_b_rd_data(sh_c1_b_rd_data),
        .c2_w_rd_en(sh_c2_w_rd_en), .c2_w_rd_addr(sh_c2_w_rd_addr), .c2_w_rd_data(sh_c2_w_rd_data),
        .c2_b_rd_en(sh_c2_b_rd_en), .c2_b_rd_addr(sh_c2_b_rd_addr), .c2_b_rd_data(sh_c2_b_rd_data)
    );

    // ── Average pool ─────────────────────────────────────────────────
    logic              pool_in_valid;
    logic signed [15:0] pool_in_data [C];

    avg_pool #(
        .C(C), .T(T_LEN), .IN_FRAC(POOL_IN_FRAC), .OUT_FRAC(POOL_OUT_FRAC)
    ) u_pool (
        .clk(clk), .rst_n(rst_n),
        .x_valid(pool_in_valid), .x_data(pool_in_data),
        .y_valid(y_valid), .y_data(y_data)
    );

    // ══════════════════════════════════════════════════════════════════
    // Backbone FSM — manages two passes through shared block
    // ══════════════════════════════════════════════════════════════════
    typedef enum logic [2:0] {
        BB_IDLE,          // Block 0 running (or waiting)
        BB_PASS1,         // Shared block processing as Block 1
        BB_CAPTURE,       // Writing shared block output to ibuf
        BB_REPLAY_LOAD,   // Reading ibuf channel-by-channel
        BB_REPLAY_EMIT,   // Presenting full vector to shared block
        BB_PASS2          // Shared block processing as Block 2
    } bb_state_t;

    bb_state_t bb_state;
    logic       pass;               // 0 = Block 1, 1 = Block 2
    logic [6:0] sh_yv_cnt;          // count shared block y_valid pulses (0..63)
    logic [6:0] cap_ch;             // capture channel counter
    logic [6:0] cap_t;              // capture timestep
    logic       cap_busy;           // capture in progress
    logic [6:0] rpl_t;              // replay timestep counter
    logic [6:0] rpl_ch;             // replay channel counter
    logic signed [15:0] rpl_data [C]; // replay holding register
    logic       rpl_rd_valid;       // ibuf read data valid (1-cycle delayed)
    logic       rpl_vec_valid;      // replay vector has been fully loaded

    // ── BRAM MUX: route shared block ports to Block 1 or Block 2 ────
    always_comb begin
        // Default: tie off all external BRAM ports
        b1_c1_w_rd_en = 1'b0; b1_c1_w_rd_addr = '0;
        b1_c1_b_rd_en = 1'b0; b1_c1_b_rd_addr = '0;
        b1_c2_w_rd_en = 1'b0; b1_c2_w_rd_addr = '0;
        b1_c2_b_rd_en = 1'b0; b1_c2_b_rd_addr = '0;
        b2_c1_w_rd_en = 1'b0; b2_c1_w_rd_addr = '0;
        b2_c1_b_rd_en = 1'b0; b2_c1_b_rd_addr = '0;
        b2_c2_w_rd_en = 1'b0; b2_c2_w_rd_addr = '0;
        b2_c2_b_rd_en = 1'b0; b2_c2_b_rd_addr = '0;

        // Read data defaults
        sh_c1_w_rd_data = b1_c1_w_rd_data;
        sh_c1_b_rd_data = b1_c1_b_rd_data;
        sh_c2_w_rd_data = b1_c2_w_rd_data;
        sh_c2_b_rd_data = b1_c2_b_rd_data;

        if (!pass) begin
            // Pass 0: Block 1 BRAMs
            b1_c1_w_rd_en   = sh_c1_w_rd_en;
            b1_c1_w_rd_addr = B1_C1_W_ADDR_W'(sh_c1_w_rd_addr);
            b1_c1_b_rd_en   = sh_c1_b_rd_en;
            b1_c1_b_rd_addr = B1_C1_B_ADDR_W'(sh_c1_b_rd_addr);
            b1_c2_w_rd_en   = sh_c2_w_rd_en;
            b1_c2_w_rd_addr = B1_C2_W_ADDR_W'(sh_c2_w_rd_addr);
            b1_c2_b_rd_en   = sh_c2_b_rd_en;
            b1_c2_b_rd_addr = B1_C2_B_ADDR_W'(sh_c2_b_rd_addr);

            sh_c1_w_rd_data = b1_c1_w_rd_data;
            sh_c1_b_rd_data = b1_c1_b_rd_data;
            sh_c2_w_rd_data = b1_c2_w_rd_data;
            sh_c2_b_rd_data = b1_c2_b_rd_data;
        end else begin
            // Pass 1: Block 2 BRAMs
            b2_c1_w_rd_en   = sh_c1_w_rd_en;
            b2_c1_w_rd_addr = B2_C1_W_ADDR_W'(sh_c1_w_rd_addr);
            b2_c1_b_rd_en   = sh_c1_b_rd_en;
            b2_c1_b_rd_addr = B2_C1_B_ADDR_W'(sh_c1_b_rd_addr);
            b2_c2_w_rd_en   = sh_c2_w_rd_en;
            b2_c2_w_rd_addr = B2_C2_W_ADDR_W'(sh_c2_w_rd_addr);
            b2_c2_b_rd_en   = sh_c2_b_rd_en;
            b2_c2_b_rd_addr = B2_C2_B_ADDR_W'(sh_c2_b_rd_addr);

            sh_c1_w_rd_data = b2_c1_w_rd_data;
            sh_c1_b_rd_data = b2_c1_b_rd_data;
            sh_c2_w_rd_data = b2_c2_w_rd_data;
            sh_c2_b_rd_data = b2_c2_b_rd_data;
        end
    end

    // ── Config selector (pass drives cfg_sel) ────────────────────────
    assign sh_cfg_sel = pass;  // 0 = Block 1, 1 = Block 2

    // ── Inter-pass capture: write shared block output to ibuf ────────
    // When shared block emits y_valid during pass 0, we write the 64
    // channels sequentially over 64 cycles.
    always_comb begin
        ibuf_wen   = 1'b0;
        ibuf_waddr = '0;
        ibuf_wdata = '0;
        if (cap_busy) begin
            ibuf_wen   = 1'b1;
            ibuf_waddr = IBUF_AW'(int'(cap_t) * C + int'(cap_ch));
            ibuf_wdata = sh_y_data[cap_ch];
        end
    end

    // ── Inter-pass replay: read ibuf into rpl_data ───────────────────
    always_comb begin
        ibuf_ren   = (bb_state == BB_REPLAY_LOAD);
        ibuf_raddr = IBUF_AW'(int'(rpl_t) * C + int'(rpl_ch));
    end

    // ── Shared block input MUX ───────────────────────────────────────
    always_comb begin
        sh_x_valid = 1'b0;
        for (int c = 0; c < C; c++) sh_x_data[c] = '0;

        if (!pass) begin
            // Pass 0: Block 0 output feeds shared block
            sh_x_valid = b01_valid;
            sh_x_data  = b01_data;
        end else if (bb_state == BB_REPLAY_EMIT) begin
            // Pass 1: replay from ibuf
            sh_x_valid = rpl_vec_valid;
            sh_x_data  = rpl_data;
        end
    end

    // ── Pool input: only from pass 1 (Block 2) output ────────────────
    always_comb begin
        pool_in_valid = pass && sh_y_valid;
        pool_in_data  = sh_y_data;
    end

    // ── Backbone FSM ─────────────────────────────────────────────────
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            bb_state     <= BB_IDLE;
            pass         <= 1'b0;
            sh_yv_cnt    <= '0;
            cap_ch       <= '0;
            cap_t        <= '0;
            cap_busy     <= 1'b0;
            rpl_t        <= '0;
            rpl_ch       <= '0;
            rpl_rd_valid <= 1'b0;
            rpl_vec_valid <= 1'b0;
        end else begin

            unique case (bb_state)

            // ── Wait for Block 0 to start ────────────────────────────
            BB_IDLE: begin
                if (x_valid) begin
                    pass      <= 1'b0;
                    sh_yv_cnt <= '0;
                    bb_state  <= BB_PASS1;
                end
            end

            // ── Block 1 processing (shared block autonomous) ─────────
            BB_PASS1: begin
                // While shared block is running as Block 1, capture
                // each y_valid output to ibuf
                if (cap_busy) begin
                    if (int'(cap_ch) == C - 1) begin
                        cap_busy <= 1'b0;
                        cap_t    <= cap_t + 1'b1;
                    end else begin
                        cap_ch <= cap_ch + 1'b1;
                    end
                end

                if (sh_y_valid && !pass) begin
                    // Start sequential capture of this timestep
                    cap_ch   <= '0;
                    cap_busy <= 1'b1;
                    sh_yv_cnt <= sh_yv_cnt + 1'b1;
                end

                // All 64 timesteps captured?
                if (sh_yv_cnt == 7'(T_LEN) && !cap_busy) begin
                    // Switch to Block 2 pass
                    pass    <= 1'b1;
                    rpl_t   <= '0;
                    rpl_ch  <= '0;
                    rpl_rd_valid <= 1'b0;
                    rpl_vec_valid <= 1'b0;
                    bb_state <= BB_REPLAY_LOAD;
                end
            end

            // ── Replay: read channels from ibuf sequentially ─────────
            BB_REPLAY_LOAD: begin
                rpl_rd_valid <= 1'b1;

                // Latch arriving data (1-cycle BRAM latency)
                if (rpl_rd_valid) begin
                    rpl_data[rpl_ch - 1'b1] <= signed'(ibuf_rdata);
                end

                if (int'(rpl_ch) == C) begin
                    // All C channels loaded for this timestep
                    rpl_rd_valid <= 1'b0;
                    rpl_vec_valid <= 1'b1;
                    bb_state <= BB_REPLAY_EMIT;
                end else begin
                    rpl_ch <= rpl_ch + 1'b1;
                end
            end

            // ── Replay: present full vector to shared block ──────────
            BB_REPLAY_EMIT: begin
                // sh_x_valid driven combinationally from bb_state
                // Shared block will capture this in its S_RECV
                if (int'(rpl_t) == T_LEN - 1) begin
                    // Last timestep replayed
                    sh_yv_cnt <= '0;
                    rpl_vec_valid <= 1'b0;
                    bb_state  <= BB_PASS2;
                end else begin
                    rpl_t    <= rpl_t + 1'b1;
                    rpl_ch   <= '0;
                    rpl_rd_valid <= 1'b0;
                    rpl_vec_valid <= 1'b0;
                    bb_state <= BB_REPLAY_LOAD;
                end
            end

            // ── Block 2 processing (shared block autonomous) ─────────
            BB_PASS2: begin
                // Pool input is driven combinationally from pass && sh_y_valid
                if (sh_y_valid) begin
                    sh_yv_cnt <= sh_yv_cnt + 1'b1;
                end
                if (sh_yv_cnt == 7'(T_LEN)) begin
                    bb_state <= BB_IDLE;
                end
            end

            default: bb_state <= BB_IDLE;
            endcase
        end
    end

endmodule
