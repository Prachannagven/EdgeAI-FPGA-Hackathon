// ============================================================================
// temporal_block_rt.sv — Runtime-configurable TCN temporal block (shared)
// ============================================================================
// Variant of temporal_block_fast for resource-sharing between TCN blocks that
// have identical C_IN=C_OUT architecture but differ in dilation and Q-format.
//
// Key design: uses TWO compile-time-constant shift/dilation configs (A and B)
// with a 1-bit runtime selector (cfg_sel). This avoids barrel shifters —
// both paths are fixed-shift wiring, selected by a 2:1 MUX. Zero timing
// penalty vs parameterised temporal_block_fast.
//
// Differences from temporal_block_fast:
//   * No skip projection (identity skip always, C_IN == C_OUT)
//   * cfg_sel selects between config A (Block 1) and config B (Block 2)
//   * Circular buffers sized for max(DILATION_A, DILATION_B)
//   * On-the-fly bias BRAM reads during MAC phase (no S_PRELOAD)
//
// Used by tcn_backbone_shared for Blocks 1 & 2 (shared single instance).
// Block 0 (C_IN=1, skip projection) uses standard temporal_block_fast.
// ============================================================================

module temporal_block_rt
    import nn_pkg::*;
#(
    parameter int C            = 64,     // C_IN = C_OUT
    parameter int K            = 3,
    parameter int T_LEN        = 64,
    parameter int N_PAR        = 16,
    // Config A (Block 1)
    parameter int DILATION_A    = 2,
    parameter int SHIFT_C1_A    = 14,
    parameter int RES_A_SHIFT_A = 0,
    parameter int RES_B_SHIFT_A = 0,
    // Config B (Block 2)
    parameter int DILATION_B    = 4,
    parameter int SHIFT_C1_B    = 14,
    parameter int RES_A_SHIFT_B = -1,
    parameter int RES_B_SHIFT_B = -1,
    // Fixed Q-format (same for A and B)
    parameter int SHIFT_C2      = 15,
    // Per-bank BRAM addr widths (max of A,B)
    parameter int C1_W_ADDR_W   = 14,
    parameter int C1_B_ADDR_W   = 7,
    parameter int C2_W_ADDR_W   = 14,
    parameter int C2_B_ADDR_W   = 7
)(
    input  logic clk,
    input  logic rst_n,

    // ── Runtime configuration (1-bit selector, set before x_valid) ───
    input  logic cfg_sel,   // 0 = config A (Block 1), 1 = config B (Block 2)

    // ── Streaming input / output ─────────────────────────────────────
    input  logic                    x_valid,
    input  logic signed [15:0]      x_data [C],
    output logic                    y_valid,
    output logic signed [15:0]      y_data [C],

    // ── Conv1 weight BRAM (N_PAR-banked) ─────────────────────────────
    output logic                    c1_w_rd_en,
    output logic [C1_W_ADDR_W-1:0]  c1_w_rd_addr,
    input  logic signed [15:0]      c1_w_rd_data [N_PAR],

    // ── Conv1 bias BRAM (read on-the-fly during MAC) ─────────────────
    output logic                    c1_b_rd_en,
    output logic [C1_B_ADDR_W-1:0]  c1_b_rd_addr,
    input  logic signed [31:0]      c1_b_rd_data,

    // ── Conv2 weight BRAM (N_PAR-banked) ─────────────────────────────
    output logic                    c2_w_rd_en,
    output logic [C2_W_ADDR_W-1:0]  c2_w_rd_addr,
    input  logic signed [15:0]      c2_w_rd_data [N_PAR],

    // ── Conv2 bias BRAM (read on-the-fly during MAC) ─────────────────
    output logic                    c2_b_rd_en,
    output logic [C2_B_ADDR_W-1:0]  c2_b_rd_addr,
    input  logic signed [31:0]      c2_b_rd_data
);

    // ── Compile-time checks ──────────────────────────────────────────
    initial begin
        if (C % N_PAR != 0)
            $fatal(1, "temporal_block_rt: N_PAR must divide C");
    end

    // ── Constants ────────────────────────────────────────────────────
    localparam int N_GROUPS   = C / N_PAR;
    localparam int TAPS_C1    = C * K;             // 192
    localparam int TAPS_C2    = C * K;             // 192
    localparam int MAX_DIL    = (DILATION_A > DILATION_B) ? DILATION_A : DILATION_B;
    localparam int MAX_WIN_D  = (K - 1) * MAX_DIL + 1;
    localparam int WIN_D_A    = (K - 1) * DILATION_A + 1;
    localparam int WIN_D_B    = (K - 1) * DILATION_B + 1;
    localparam int PTR_W      = $clog2(MAX_WIN_D);
    localparam int FILL_W     = $clog2(MAX_WIN_D + 1);
    localparam int XB_W       = 16 * C;

    // Counter widths
    localparam int T_W        = $clog2(T_LEN + 1) + 1;
    localparam int SUB_W      = $clog2(TAPS_C2 + 4) + 1;
    localparam int GRP_W      = $clog2(N_GROUPS + 1) + 1;
    localparam int K_W        = (K > 1) ? $clog2(K) + 1 : 1;
    localparam int IC_W       = $clog2(C + 1) + 1;

    // ── MAC array ────────────────────────────────────────────────────
    logic               mac_clr, mac_en;
    logic signed [15:0] mac_a [N_PAR];
    logic signed [15:0] mac_b;
    logic signed [47:0] mac_acc [N_PAR];
    logic signed [15:0] c1_w_lat [N_PAR];
    logic signed [15:0] c2_w_lat [N_PAR];

    mac_array #(.N_MACS(N_PAR), .DATA_WIDTH(16), .ACC_WIDTH(48)) u_mac (
        .clk(clk), .rst_n(rst_n),
        .clr(mac_clr), .en(mac_en),
        .a_vec(mac_a), .b_broadcast(mac_b),
        .acc_vec(mac_acc)
    );

    // ── Circular-buffer windows (sized for max dilation) ─────────────
    logic signed [15:0] c1_circ [MAX_WIN_D][C];
    logic signed [15:0] c2_circ [MAX_WIN_D][C];
    logic [PTR_W-1:0]   c1_head, c2_head;
    logic [FILL_W-1:0]  c1_fill, c2_fill;

    // ── Latched config selector ──────────────────────────────────────
    logic sel_r;  // latched cfg_sel at start of inference

    // ── On-the-fly bias buffer ───────────────────────────────────────
    logic signed [31:0] c1_bias_buf [N_PAR];
    logic signed [31:0] c2_bias_buf [N_PAR];

    // ── Input buffer (BRAM) ──────────────────────────────────────────
    (* ram_style = "block" *) logic [XB_W-1:0] x_buf [T_LEN];
    logic [XB_W-1:0]    xb_rdata_pack;
    logic signed [15:0]  x_buf_rdata [C];

    // ── Working registers ────────────────────────────────────────────
    logic signed [15:0] x_saved    [C];
    logic signed [15:0] c1_out     [C];
    logic signed [15:0] c1_val_lat [N_PAR];
    logic signed [15:0] c2_val_lat [N_PAR];
    logic signed [47:0] y_sum_lat  [N_PAR];

    // ── FSM ──────────────────────────────────────────────────────────
    typedef enum logic [2:0] {S_IDLE, S_RECV, S_RST, S_PROC} state_t;
    typedef enum logic [2:0] {PS_RD, PS_RD2, PS_C1, PS_C1_POST, PS_UPD2, PS_C2, PS_C2_POST, PS_RA} pstate_t;
    state_t  state;
    pstate_t pstate;

    logic [T_W-1:0]    t_in, t_proc;
    logic [1:0]        rst_cnt;
    logic [GRP_W-1:0]  grp;
    logic [SUB_W-1:0]  sub;
    logic [K_W-1:0]    k_addr;
    logic [IC_W-1:0]   ic_addr;

    logic [C1_W_ADDR_W-1:0] c1_w_base;
    logic [C2_W_ADDR_W-1:0] c2_w_base;

    // ── x_buf write/read ─────────────────────────────────────────────
    logic               xb_wen, xb_ren;
    logic [T_W-1:0]     xb_waddr, xb_raddr;

    always_comb begin
        xb_wen   = ((state == S_IDLE) || (state == S_RECV)) && x_valid;
        xb_waddr = (state == S_IDLE) ? T_W'(0) : t_in;
        xb_ren   = (state == S_PROC) && (pstate == PS_RD);
        xb_raddr = T_W'(t_proc);
    end

    logic [XB_W-1:0] xb_wdata_pack;
    always_comb begin
        for (int c = 0; c < C; c++)
            xb_wdata_pack[16*c +: 16] = x_data[c];
    end

    always_ff @(posedge clk) begin
        if (xb_wen)  x_buf[xb_waddr] <= xb_wdata_pack;
        if (xb_ren)  xb_rdata_pack   <= x_buf[xb_raddr];
    end

    always_comb begin
        for (int c = 0; c < C; c++)
            x_buf_rdata[c] = signed'(xb_rdata_pack[16*c +: 16]);
    end

    // ── Pre-computed tap positions (registered per timestep) ─────────
    // Computed once at PS_RD2/PS_UPD2, indexed by k_addr during MAC.
    // Eliminates carry-chain from critical path (c1_head → tap → circ_buf).
    logic signed [15:0] c1_act_r, c2_act_r;
    logic [PTR_W-1:0]   c1_taps_a [K];   // config A taps for conv1
    logic [PTR_W-1:0]   c1_taps_b [K];   // config B taps for conv1
    logic [PTR_W-1:0]   c2_taps_a [K];   // config A taps for conv2
    logic [PTR_W-1:0]   c2_taps_b [K];   // config B taps for conv2
    logic [PTR_W-1:0]   c1_tap_a, c1_tap_b, c2_tap_a, c2_tap_b;
    logic [PTR_W-1:0]   c1_tap_sel_r, c2_tap_sel_r;
    logic [IC_W-1:0]    c1_ic_sel_r, c2_ic_sel_r;
    logic [PTR_W:0]     win_d_sel;
    logic [K_W-1:0]     dil_sel;
    logic               c1_tap_valid, c2_tap_valid;
    logic               c1_tap_valid_r, c2_tap_valid_r;

    always_comb begin
        win_d_sel = sel_r ? (PTR_W + 1)'(WIN_D_B) : (PTR_W + 1)'(WIN_D_A);
        dil_sel   = sel_r ? K_W'(DILATION_B) : K_W'(DILATION_A);
    end

    // Tap lookup is now just a K:1 MUX on pre-registered values
    always_comb begin : tap_pos_calc
        c1_tap_a = c1_taps_a[k_addr];
        c1_tap_b = c1_taps_b[k_addr];
        c2_tap_a = c2_taps_a[k_addr];
        c2_tap_b = c2_taps_b[k_addr];
        c1_tap_valid = (int'(k_addr) * int'(dil_sel)) < int'(c1_fill);
        c2_tap_valid = (int'(k_addr) * int'(dil_sel)) < int'(c2_fill);
    end

    // ── MAC input MUX ────────────────────────────────────────────────
    always_comb begin
        mac_clr = 1'b0;
        mac_en  = 1'b0;
        for (int p = 0; p < N_PAR; p++) mac_a[p] = '0;
        mac_b = '0;

        if (state == S_PROC) begin
            case (pstate)
                PS_C1: begin
                    if (sub == '0) mac_clr = 1'b1;
                    if (sub >= SUB_W'(2) && sub <= SUB_W'(TAPS_C1 + 1)) begin
                        mac_en = 1'b1;
                        for (int p = 0; p < N_PAR; p++) mac_a[p] = c1_w_lat[p];
                        mac_b = c1_act_r;
                    end
                end
                PS_C2: begin
                    if (sub == '0) mac_clr = 1'b1;
                    if (sub >= SUB_W'(2) && sub <= SUB_W'(TAPS_C2 + 1)) begin
                        mac_en = 1'b1;
                        for (int p = 0; p < N_PAR; p++) mac_a[p] = c2_w_lat[p];
                        mac_b = c2_act_r;
                    end
                end
                default: ;
            endcase
        end
    end

    // ── Weight BRAM addressing ───────────────────────────────────────
    always_comb begin
        c1_w_rd_en   = (state == S_PROC && pstate == PS_C1)
                     && (sub <= SUB_W'(TAPS_C1 - 1));
        c1_w_rd_addr = c1_w_base + C1_W_ADDR_W'(sub);

        c2_w_rd_en   = (state == S_PROC && pstate == PS_C2)
                     && (sub <= SUB_W'(TAPS_C2 - 1));
        c2_w_rd_addr = c2_w_base + C2_W_ADDR_W'(sub);
    end

    // ── On-the-fly bias BRAM addressing ──────────────────────────────
    always_comb begin
        c1_b_rd_en   = 1'b0;
        c1_b_rd_addr = '0;
        c2_b_rd_en   = 1'b0;
        c2_b_rd_addr = '0;

        if (state == S_PROC) begin
            if (pstate == PS_C1 && sub >= SUB_W'(TAPS_C1 - N_PAR)
                                && sub <= SUB_W'(TAPS_C1 - 1)) begin
                c1_b_rd_en   = 1'b1;
                c1_b_rd_addr = C1_B_ADDR_W'(int'(grp) * N_PAR
                             + int'(sub) - (TAPS_C1 - N_PAR));
            end
            if (pstate == PS_C2 && sub >= SUB_W'(TAPS_C2 - N_PAR)
                                && sub <= SUB_W'(TAPS_C2 - 1)) begin
                c2_b_rd_en   = 1'b1;
                c2_b_rd_addr = C2_B_ADDR_W'(int'(grp) * N_PAR
                             + int'(sub) - (TAPS_C2 - N_PAR));
            end
        end
    end

    // ── Main FSM ─────────────────────────────────────────────────────
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state    <= S_IDLE;
            pstate   <= PS_RD;
            t_in     <= '0;
            t_proc   <= '0;
            y_valid  <= 1'b0;
            rst_cnt  <= '0;
            grp      <= '0;
            sub      <= '0;
            k_addr   <= '0;
            ic_addr  <= '0;
            sel_r    <= 1'b0;
            c1_head   <= '0;
            c2_head   <= '0;
            c1_fill   <= '0;
            c2_fill   <= '0;
            c1_w_base <= '0;
            c2_w_base <= '0;
            for (int p = 0; p < N_PAR; p++)
                c1_val_lat[p] <= '0;
            for (int p = 0; p < N_PAR; p++) begin
                c2_val_lat[p] <= '0;
                c1_w_lat[p]   <= '0;
                c2_w_lat[p]   <= '0;
                y_sum_lat[p]  <= '0;
            end
            c1_tap_sel_r   <= '0;
            c2_tap_sel_r   <= '0;
            c1_ic_sel_r    <= '0;
            c2_ic_sel_r    <= '0;
            c1_tap_valid_r <= 1'b0;
            c2_tap_valid_r <= 1'b0;
        end else begin
            y_valid <= 1'b0;

            // Stage 1: register the selected tap and channel index.
            // Stage 2: use only registered addresses for the circular-buffer read.
            c1_tap_sel_r   <= sel_r ? c1_tap_b : c1_tap_a;
            c2_tap_sel_r   <= sel_r ? c2_tap_b : c2_tap_a;
            c1_ic_sel_r    <= ic_addr;
            c2_ic_sel_r    <= ic_addr;
            c1_tap_valid_r <= c1_tap_valid;
            c2_tap_valid_r <= c2_tap_valid;
            for (int p = 0; p < N_PAR; p++) begin
                c1_w_lat[p] <= c1_w_rd_data[p];
                c2_w_lat[p] <= c2_w_rd_data[p];
            end

            c1_act_r <= c1_tap_valid_r
                      ? c1_circ[c1_tap_sel_r][c1_ic_sel_r]
                      : '0;
            c2_act_r <= c2_tap_valid_r
                      ? c2_circ[c2_tap_sel_r][c2_ic_sel_r]
                      : '0;

            // Bias pipeline: latch arriving data 1 cycle after request
            if (state == S_PROC && pstate == PS_C1) begin
                if (sub >= SUB_W'(TAPS_C1 - N_PAR + 1)
                    && sub <= SUB_W'(TAPS_C1)) begin
                    c1_bias_buf[int'(sub) - (TAPS_C1 - N_PAR + 1)] <= c1_b_rd_data;
                end
            end
            if (state == S_PROC && pstate == PS_C2) begin
                if (sub >= SUB_W'(TAPS_C2 - N_PAR + 1)
                    && sub <= SUB_W'(TAPS_C2)) begin
                    c2_bias_buf[int'(sub) - (TAPS_C2 - N_PAR + 1)] <= c2_b_rd_data;
                end
            end

            unique case (state)

            // ─────────────────────────────────────────────────────────
            S_IDLE: begin
                if (x_valid) begin
                    sel_r <= cfg_sel;
                    if (T_LEN == 1) begin
                        rst_cnt <= '0;
                        state   <= S_RST;
                    end else begin
                        t_in  <= T_W'(1);
                        state <= S_RECV;
                    end
                end
            end

            // ─────────────────────────────────────────────────────────
            S_RECV: begin
                if (x_valid) begin
                    if (int'(t_in) == T_LEN - 1) begin
                        rst_cnt <= '0;
                        state   <= S_RST;
                    end else begin
                        t_in <= T_W'(int'(t_in) + 1);
                    end
                end
            end

            // ─────────────────────────────────────────────────────────
            S_RST: begin
                rst_cnt <= rst_cnt + 1'b1;
                if (rst_cnt == 2'd2) begin
                    c1_head <= '0;
                    c2_head <= '0;
                    c1_fill <= '0;
                    c2_fill <= '0;
                    t_proc  <= '0;
                    pstate  <= PS_RD;
                    state   <= S_PROC;
                end
            end

            // ─────────────────────────────────────────────────────────
            S_PROC: begin
                unique case (pstate)

                // ── Read x_buf entry ─────────────────────────────────
                PS_RD: pstate <= PS_RD2;

                // ── Capture x_saved, update circ buf ─────────────────
                PS_RD2: begin
                    for (int c = 0; c < C; c++) x_saved[c] <= x_buf_rdata[c];
                    for (int c = 0; c < C; c++)
                        c1_circ[c1_head][c] <= x_buf_rdata[c];
                    // Head wrap with compile-time constant comparison + MUX
                    if (sel_r)
                        c1_head <= (int'(c1_head) + 1 >= WIN_D_B)
                                   ? '0 : PTR_W'(int'(c1_head) + 1);
                    else
                        c1_head <= (int'(c1_head) + 1 >= WIN_D_A)
                                   ? '0 : PTR_W'(int'(c1_head) + 1);
                    if (int'(c1_fill) < int'(win_d_sel))
                        c1_fill <= FILL_W'(int'(c1_fill) + 1);

                    // Pre-compute conv1 tap positions for all K values
                    // tap[k] = c1_head - k * DILATION (c1_head = new_head-1)
                    for (int k = 0; k < K; k++) begin
                        automatic int ra, rb;
                        ra = int'(c1_head) - k * DILATION_A;
                        c1_taps_a[k] <= (ra >= 0) ? PTR_W'(ra) : PTR_W'(ra + WIN_D_A);
                        rb = int'(c1_head) - k * DILATION_B;
                        c1_taps_b[k] <= (rb >= 0) ? PTR_W'(rb) : PTR_W'(rb + WIN_D_B);
                    end

                    grp <= '0; sub <= '0;
                    k_addr <= '0; ic_addr <= '0;
                    c1_w_base <= '0;
                    pstate <= PS_C1;
                end

                // ── Conv1 MAC sequence ───────────────────────────────
                PS_C1: begin
                    if (sub < SUB_W'(TAPS_C1)) begin
                        if (int'(k_addr) == K - 1) begin
                            k_addr  <= '0;
                            ic_addr <= IC_W'(int'(ic_addr) + 1);
                        end else begin
                            k_addr <= K_W'(int'(k_addr) + 1);
                        end
                    end

                    if (sub == SUB_W'(TAPS_C1 + 3)) begin
                        // Requant with compile-time-constant shifts + 2:1 MUX
                        for (int p = 0; p < N_PAR; p++) begin
                            automatic logic signed [47:0] total;
                            automatic logic signed [15:0] rq_a, rq_b;
                            total = mac_acc[p] + 48'(signed'(c1_bias_buf[p]));
                            rq_a = q_round_shift_sat16(total, SHIFT_C1_A);
                            rq_b = q_round_shift_sat16(total, SHIFT_C1_B);
                            c1_val_lat[p] <= sel_r ? rq_b : rq_a;
                        end
                        sub <= SUB_W'(int'(sub) + 1);
                    end else if (sub == SUB_W'(TAPS_C1 + 4)) begin
                        for (int p = 0; p < N_PAR; p++) begin
                            automatic int oc;
                            oc = int'(grp) * N_PAR + p;
                            c1_out[oc] <= (c1_val_lat[p] >= 0) ? c1_val_lat[p] : '0;
                        end
                        if (int'(grp) == N_GROUPS - 1) begin
                            grp <= '0; sub <= '0;
                            k_addr <= '0; ic_addr <= '0;
                            pstate <= PS_UPD2;
                        end else begin
                            grp <= GRP_W'(int'(grp) + 1);
                            sub <= '0;
                            k_addr <= '0; ic_addr <= '0;
                            c1_w_base <= C1_W_ADDR_W'((int'(grp) + 1) * TAPS_C1);
                        end
                    end else begin
                        sub <= SUB_W'(int'(sub) + 1);
                    end
                end

                // ── Update conv2 circ buf ────────────────────────────
                PS_UPD2: begin
                    for (int c = 0; c < C; c++)
                        c2_circ[c2_head][c] <= c1_out[c];
                    if (sel_r)
                        c2_head <= (int'(c2_head) + 1 >= WIN_D_B)
                                   ? '0 : PTR_W'(int'(c2_head) + 1);
                    else
                        c2_head <= (int'(c2_head) + 1 >= WIN_D_A)
                                   ? '0 : PTR_W'(int'(c2_head) + 1);
                    if (int'(c2_fill) < int'(win_d_sel))
                        c2_fill <= FILL_W'(int'(c2_fill) + 1);

                    // Pre-compute conv2 tap positions for all K values
                    for (int k = 0; k < K; k++) begin
                        automatic int ra, rb;
                        ra = int'(c2_head) - k * DILATION_A;
                        c2_taps_a[k] <= (ra >= 0) ? PTR_W'(ra) : PTR_W'(ra + WIN_D_A);
                        rb = int'(c2_head) - k * DILATION_B;
                        c2_taps_b[k] <= (rb >= 0) ? PTR_W'(rb) : PTR_W'(rb + WIN_D_B);
                    end

                    grp <= '0; sub <= '0;
                    k_addr <= '0; ic_addr <= '0;
                    c2_w_base <= '0;
                    pstate <= PS_C2;
                end

                // ── Conv2 MAC sequence ───────────────────────────────
                PS_C2: begin
                    if (sub < SUB_W'(TAPS_C2)) begin
                        if (int'(k_addr) == K - 1) begin
                            k_addr  <= '0;
                            ic_addr <= IC_W'(int'(ic_addr) + 1);
                        end else begin
                            k_addr <= K_W'(int'(k_addr) + 1);
                        end
                    end

                    if (sub == SUB_W'(TAPS_C2 + 3)) begin
                        // Conv2 requant → pipeline latch (SHIFT_C2 is constant)
                        for (int p = 0; p < N_PAR; p++) begin
                            automatic int oc;
                            automatic logic signed [47:0] c2_total;
                            oc = int'(grp) * N_PAR + p;
                            c2_total = mac_acc[p] + 48'(signed'(c2_bias_buf[p]));
                            c2_val_lat[p] <= q_round_shift_sat16(c2_total, SHIFT_C2);
                        end
                        sub <= SUB_W'(int'(sub) + 1);
                    end else if (sub == SUB_W'(TAPS_C2 + 4)) begin
                        // Stage 1: form residual sum on a dedicated cycle.
                        for (int p = 0; p < N_PAR; p++) begin
                            automatic int oc;
                            automatic logic signed [47:0] a64, b64, ra_a, ra_b, ra_sum;
                            oc = int'(grp) * N_PAR + p;
                            // Conv2 value
                            a64 = 48'(signed'(c2_val_lat[p]));
                            // Skip path (identity)
                            b64 = 48'(signed'(x_saved[oc]));

                            // Config A residual: fixed shifts (RES_A_SHIFT_A, RES_B_SHIFT_A)
                            if (RES_A_SHIFT_A > 0)
                                ra_a = (a64 >>> RES_A_SHIFT_A);
                            else
                                ra_a = (a64 <<< (-RES_A_SHIFT_A));
                            if (RES_B_SHIFT_A > 0)
                                ra_a = ra_a + (b64 >>> RES_B_SHIFT_A);
                            else if (RES_B_SHIFT_A < 0)
                                ra_a = ra_a + (b64 <<< (-RES_B_SHIFT_A));
                            else
                                ra_a = ra_a + b64;

                            // Config B residual: fixed shifts (RES_A_SHIFT_B, RES_B_SHIFT_B)
                            if (RES_A_SHIFT_B > 0)
                                ra_b = (a64 >>> RES_A_SHIFT_B);
                            else
                                ra_b = (a64 <<< (-RES_A_SHIFT_B));
                            if (RES_B_SHIFT_B > 0)
                                ra_b = ra_b + (b64 >>> RES_B_SHIFT_B);
                            else if (RES_B_SHIFT_B < 0)
                                ra_b = ra_b + (b64 <<< (-RES_B_SHIFT_B));
                            else
                                ra_b = ra_b + b64;

                            ra_sum = sel_r ? ra_b : ra_a;
                            y_sum_lat[p] <= ra_sum;
                        end
                        pstate <= PS_C2_POST;
                    end else begin
                        sub <= SUB_W'(int'(sub) + 1);
                    end
                end

                // ── Final output write after registered residual sum ─────
                PS_C2_POST: begin
                    for (int p = 0; p < N_PAR; p++) begin
                        automatic int oc;
                        oc = int'(grp) * N_PAR + p;
                        y_data[oc] <= (y_sum_lat[p] >= 0) ? sat16(y_sum_lat[p]) : '0;
                    end

                    if (int'(grp) == N_GROUPS - 1) begin
                        pstate <= PS_RA;
                    end else begin
                        grp <= GRP_W'(int'(grp) + 1);
                        sub <= '0;
                        k_addr <= '0; ic_addr <= '0;
                        c2_w_base <= C2_W_ADDR_W'((int'(grp) + 1) * TAPS_C2);
                        pstate <= PS_C2;
                    end
                end

                // ── Emit result ──────────────────────────────────────
                PS_RA: begin
                    y_valid <= 1'b1;
                    t_proc <= T_W'(int'(t_proc) + 1);
                    if (int'(t_proc) == T_LEN - 1)
                        state <= S_IDLE;
                    else
                        pstate <= PS_RD;
                end

                default: pstate <= PS_RD;
                endcase
            end

            default: state <= S_IDLE;
            endcase
        end
    end

endmodule
