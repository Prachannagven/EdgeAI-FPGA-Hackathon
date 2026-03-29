// ============================================================================
// temporal_block_fast.sv — Speed-optimised TCN residual temporal block
// ============================================================================
// Same function as temporal_block.sv but with N_PAR parallel MACs for
// computing N_PAR output channels simultaneously, and a SINGLE mac_array
// shared (time-multiplexed) between conv1, conv2, and skip conv.
//
// ── Architecture ──────────────────────────────────────────────────────────
//   • ONE mac_array(N_PAR) shared between conv1, conv2, and skip conv
//   • N_PAR-banked weight reads: all banks share one address; parent
//     provides N_PAR values per cycle (one per bank/MAC lane)
//   • Bias registers: preloaded from BRAM once per inference (S_PRELOAD)
//   • Circular-buffer windows for dilated convolution taps
//     (no shifting, no modulo — head pointer + offset, no generate)
//   • BRAM base-address registers (multiply only on group change)
//   • Nested (k, ic) counters with 1-cycle pipeline register
//     (no division or modulo for index decomposition)
//   • Batch-sequential processing: buffer T_LEN inputs → process all
//
// ── Weight BRAM layout ────────────────────────────────────────────────────
//   Per output-channel group of N_PAR, flat address offset = ic * K + k
//   (ic outer, k inner — same convention as serial temporal_block)
//
// ── Resource usage (default N_PAR=16, 3 blocks in backbone) ───────────
//   DSPs: N_PAR per block × 3 = 48 out of 220 (Zynq-7020) ✅
//   Latency: ~4× more cycles than N_PAR=64 but still sub-ms ✅
// ============================================================================

module temporal_block_fast
    import nn_pkg::*;
#(
    parameter int C_IN          = 1,
    parameter int C_OUT         = 1,
    parameter int K             = 3,
    parameter int DILATION      = 1,
    parameter int T_LEN         = 64,
    parameter int N_PAR         = 1,      // parallel MAC lanes (must divide C_OUT; 16 for production)
    parameter int HAS_SKIP_PROJ = 0,
    // Q-format fractional bits
    parameter int IN_FRAC       = 8,
    parameter int C1_W_FRAC     = 8,
    parameter int C1_OUT_FRAC   = 8,
    parameter int C2_W_FRAC     = 8,
    parameter int C2_OUT_FRAC   = 8,
    parameter int SK_W_FRAC     = 8,
    parameter int SK_OUT_FRAC   = 8,
    parameter int RES_A_SHIFT   = 0,
    parameter int RES_B_SHIFT   = 0,
    // Per-bank weight BRAM addr widths
    parameter int C1_W_ADDR_W   = 4,
    parameter int C2_W_ADDR_W   = 8,
    parameter int SK_W_ADDR_W   = 4,
    // Bias BRAM addr widths (single, for preload)
    parameter int C1_B_ADDR_W   = 7,
    parameter int C2_B_ADDR_W   = 7,
    parameter int SK_B_ADDR_W   = 7
)(
    input  logic clk,
    input  logic rst_n,

    // ── Streaming input / output ─────────────────────────────────────
    input  logic                    x_valid,
    input  logic signed [15:0]      x_data [C_IN],
    output logic                    y_valid,
    output logic signed [15:0]      y_data [C_OUT],

    // ── Conv1 N_PAR-banked weight BRAM ───────────────────────────────
    output logic                    c1_w_rd_en,
    output logic [C1_W_ADDR_W-1:0]  c1_w_rd_addr,
    input  logic signed [15:0]      c1_w_rd_data [N_PAR],

    // ── Conv1 bias BRAM (single port, preload) ───────────────────────
    output logic                    c1_b_rd_en,
    output logic [C1_B_ADDR_W-1:0]  c1_b_rd_addr,
    input  logic signed [31:0]      c1_b_rd_data,

    // ── Conv2 N_PAR-banked weight BRAM ───────────────────────────────
    output logic                    c2_w_rd_en,
    output logic [C2_W_ADDR_W-1:0]  c2_w_rd_addr,
    input  logic signed [15:0]      c2_w_rd_data [N_PAR],

    output logic                    c2_b_rd_en,
    output logic [C2_B_ADDR_W-1:0]  c2_b_rd_addr,
    input  logic signed [31:0]      c2_b_rd_data,

    // ── Skip conv N_PAR-banked weight BRAM ───────────────────────────
    output logic                    sk_w_rd_en,
    output logic [SK_W_ADDR_W-1:0]  sk_w_rd_addr,
    input  logic signed [15:0]      sk_w_rd_data [N_PAR],

    output logic                    sk_b_rd_en,
    output logic [SK_B_ADDR_W-1:0]  sk_b_rd_addr,
    input  logic signed [31:0]      sk_b_rd_data
);

    // ── Compile-time assertions ──────────────────────────────────────
    initial begin
        if (C_OUT % N_PAR != 0)
            $fatal(1, "temporal_block_fast: N_PAR must divide C_OUT");
        if (!HAS_SKIP_PROJ && C_IN != C_OUT)
            $fatal(1, "temporal_block_fast: identity skip requires C_IN == C_OUT");
    end

    // ── Constants ────────────────────────────────────────────────────
    localparam int N_GROUPS   = C_OUT / N_PAR;
    localparam int TAPS_C1    = C_IN  * K;
    localparam int TAPS_C2    = C_OUT * K;
    localparam int TAPS_SK    = C_IN;          // skip K=1
    localparam int C1_WIN_D   = (K - 1) * DILATION + 1;  // circular buffer depth
    localparam int C2_WIN_D   = (K - 1) * DILATION + 1;
    localparam int C1_PTR_W   = (C1_WIN_D <= 1) ? 1 : $clog2(C1_WIN_D);
    localparam int C2_PTR_W   = (C2_WIN_D <= 1) ? 1 : $clog2(C2_WIN_D);
    localparam int C1_FILL_W  = $clog2(C1_WIN_D + 1);
    localparam int C2_FILL_W  = $clog2(C2_WIN_D + 1);
    localparam int SHIFT_C1   = IN_FRAC      + C1_W_FRAC - C1_OUT_FRAC;
    localparam int SHIFT_C2   = C1_OUT_FRAC  + C2_W_FRAC - C2_OUT_FRAC;
    localparam int SHIFT_SK   = IN_FRAC      + SK_W_FRAC - SK_OUT_FRAC;
    localparam int XB_W       = 16 * C_IN;   // packed word width for x_buf BRAM

    // Counter widths
    localparam int T_W       = $clog2(T_LEN + 1) + 1;
    localparam int MAX_TAPS  = (TAPS_C2 > TAPS_C1) ? TAPS_C2 : TAPS_C1;
    localparam int SUB_W     = $clog2(MAX_TAPS + 4) + 1;
    localparam int GRP_W     = $clog2(N_GROUPS + 1) + 1;
    localparam int MAX_IC    = (C_OUT > C_IN) ? C_OUT : C_IN;
    localparam int K_W       = (K > 1) ? $clog2(K) + 1 : 1;
    localparam int IC_W      = $clog2(MAX_IC + 1) + 1;

    // ── MAC array ────────────────────────────────────────────────────
    logic               mac_clr, mac_en;
    logic signed [15:0] mac_a [N_PAR];
    logic signed [15:0] mac_b;
    logic signed [47:0] mac_acc [N_PAR];

    mac_array #(.N_MACS(N_PAR), .DATA_WIDTH(16), .ACC_WIDTH(48)) u_mac (
        .clk(clk), .rst_n(rst_n),
        .clr(mac_clr), .en(mac_en),
        .a_vec(mac_a), .b_broadcast(mac_b),
        .acc_vec(mac_acc)
    );

    // ── Circular-buffer windows (write at head, read via offset) ─────
    // No shifting — only head pointer advances.  Taps read at
    // compile-time-known offsets relative to head (wrap via if, no %).
    logic signed [15:0] c1_circ [C1_WIN_D][C_IN];
    logic signed [15:0] c2_circ [C2_WIN_D][C_OUT];
    logic [C1_PTR_W-1:0] c1_head;   // next-write position
    logic [C2_PTR_W-1:0] c2_head;
    logic [C1_FILL_W-1:0] c1_fill;  // valid depth in c1_circ (saturating)
    logic [C2_FILL_W-1:0] c2_fill;  // valid depth in c2_circ (saturating)

    // ── Bias register arrays (preloaded from BRAM) ───────────────────
    logic signed [31:0] c1_bias [C_OUT];
    logic signed [31:0] c2_bias [C_OUT];
    logic signed [31:0] sk_bias [C_OUT];

    // ── Input buffer (packed wide word → single BRAM address) ─────────
    (* ram_style = "block" *) logic [XB_W-1:0] x_buf [T_LEN];
    logic [XB_W-1:0]    xb_rdata_pack;
    logic signed [15:0] x_buf_rdata [C_IN];

    // ── Working registers ────────────────────────────────────────────
    logic signed [15:0] x_saved    [C_IN];
    logic signed [15:0] c1_out     [C_OUT];
    logic signed [15:0] sk_latch   [C_OUT];
    logic signed [15:0] c1_val_lat [N_PAR];  // pipeline reg: conv1 requant → relu
    logic signed [15:0] c2_val_lat [N_PAR];  // pipeline reg: conv2 requant → res-add

    // ── FSM state ────────────────────────────────────────────────────
    typedef enum logic [2:0] {S_IDLE, S_RECV, S_RST, S_PRELOAD, S_PROC} state_t;
    typedef enum logic [2:0] {PS_RD, PS_RD2, PS_SK, PS_C1, PS_C1_POST, PS_UPD2, PS_C2, PS_RA} pstate_t;
    state_t  state;
    pstate_t pstate;

    logic [T_W-1:0]    t_in, t_proc;
    logic [1:0]        rst_cnt;

    // ── Preload state ────────────────────────────────────────────────
    localparam int PL_PHASES = HAS_SKIP_PROJ ? 3 : 2;
    logic [1:0]        pl_phase;
    logic [C2_B_ADDR_W:0] pl_addr;
    logic              pl_valid;

    // ── Conv-phase MAC sequencing ────────────────────────────────────
    logic [GRP_W-1:0]  grp;
    logic [SUB_W-1:0]  sub;

    // Nested (k, ic) counters — address side
    logic [K_W-1:0]    k_addr;
    logic [IC_W-1:0]   ic_addr;

    // ── BRAM base-address registers (grp × TAPS, computed once per group)
    logic [C1_W_ADDR_W-1:0] c1_w_base;
    logic [C2_W_ADDR_W-1:0] c2_w_base;
    logic [SK_W_ADDR_W-1:0] sk_w_base;

    // ── x_buf write/read ─────────────────────────────────────────────
    logic               xb_wen;
    logic [T_W-1:0]     xb_waddr;
    logic               xb_ren;
    logic [T_W-1:0]     xb_raddr;

    always_comb begin
        xb_wen   = ((state == S_IDLE) || (state == S_RECV)) && x_valid;
        xb_waddr = (state == S_IDLE) ? T_W'(0) : t_in;
        xb_ren   = (state == S_PROC) && (pstate == PS_RD);
        xb_raddr = T_W'(t_proc);
    end

    // Pack input channels into single wide word for BRAM write
    logic [XB_W-1:0] xb_wdata_pack;
    always_comb begin
        for (int c = 0; c < C_IN; c++)
            xb_wdata_pack[16*c +: 16] = x_data[c];
    end

    always_ff @(posedge clk) begin
        if (xb_wen)
            x_buf[xb_waddr] <= xb_wdata_pack;
        if (xb_ren)
            xb_rdata_pack <= x_buf[xb_raddr];
    end

    // Unpack BRAM read data
    always_comb begin
        for (int c = 0; c < C_IN; c++)
            x_buf_rdata[c] = signed'(xb_rdata_pack[16*c +: 16]);
    end

    // ── Activation: circular-buffer tap lookup (registered output) ────
    // Tap position computed from address-side (k_addr, ic_addr).
    // Circ buffer output registered → breaks deep MUX-to-DSP48 path.
    // Registered data arrives aligned with BRAM weight data (both 1-cycle).
    logic signed [15:0] c1_act_r, c2_act_r, sk_act_r;
    logic [C1_PTR_W-1:0] c1_tap_pos;
    logic [C2_PTR_W-1:0] c2_tap_pos;
    logic c1_tap_valid;
    logic c2_tap_valid;

    always_comb begin : tap_pos_calc
        int r1, r2;
        r1 = int'(c1_head) - 1 - int'(k_addr) * DILATION;
        c1_tap_pos = (r1 >= 0) ? C1_PTR_W'(r1) : C1_PTR_W'(r1 + C1_WIN_D);
        r2 = int'(c2_head) - 1 - int'(k_addr) * DILATION;
        c2_tap_pos = (r2 >= 0) ? C2_PTR_W'(r2) : C2_PTR_W'(r2 + C2_WIN_D);
        c1_tap_valid = (int'(k_addr) * DILATION) < int'(c1_fill);
        c2_tap_valid = (int'(k_addr) * DILATION) < int'(c2_fill);
    end

    // ── MAC input MUX (combinational) ────────────────────────────────
    always_comb begin
        mac_clr = 1'b0;
        mac_en  = 1'b0;
        for (int p = 0; p < N_PAR; p++) mac_a[p] = '0;
        mac_b = '0;

        if (state == S_PROC) begin
            case (pstate)
                PS_SK: begin
                    if (sub == '0) mac_clr = 1'b1;
                    if (sub >= SUB_W'(1) && sub <= SUB_W'(TAPS_SK)) begin
                        mac_en = 1'b1;
                        for (int p = 0; p < N_PAR; p++) mac_a[p] = sk_w_rd_data[p];
                        mac_b = sk_act_r;
                    end
                end
                PS_C1: begin
                    if (sub == '0) mac_clr = 1'b1;
                    if (sub >= SUB_W'(1) && sub <= SUB_W'(TAPS_C1)) begin
                        mac_en = 1'b1;
                        for (int p = 0; p < N_PAR; p++) mac_a[p] = c1_w_rd_data[p];
                        mac_b = c1_act_r;
                    end
                end
                PS_C2: begin
                    if (sub == '0) mac_clr = 1'b1;
                    if (sub >= SUB_W'(1) && sub <= SUB_W'(TAPS_C2)) begin
                        mac_en = 1'b1;
                        for (int p = 0; p < N_PAR; p++) mac_a[p] = c2_w_rd_data[p];
                        mac_b = c2_act_r;
                    end
                end
                default: ;
            endcase
        end
    end

    // ── Weight BRAM addressing (combinational) ───────────────────────
    always_comb begin
        c1_w_rd_en   = (state == S_PROC && pstate == PS_C1)
                     && (sub <= SUB_W'(TAPS_C1 - 1));
        c1_w_rd_addr = c1_w_base + C1_W_ADDR_W'(sub);

        c2_w_rd_en   = (state == S_PROC && pstate == PS_C2)
                     && (sub <= SUB_W'(TAPS_C2 - 1));
        c2_w_rd_addr = c2_w_base + C2_W_ADDR_W'(sub);

        sk_w_rd_en   = (state == S_PROC && pstate == PS_SK)
                     && (sub <= SUB_W'(TAPS_SK - 1));
        sk_w_rd_addr = sk_w_base + SK_W_ADDR_W'(sub);
    end

    // ── Bias BRAM addressing (for S_PRELOAD only) ────────────────────
    always_comb begin
        c1_b_rd_en   = (state == S_PRELOAD) && (pl_phase == 2'd0);
        c1_b_rd_addr = C1_B_ADDR_W'(pl_addr);
        c2_b_rd_en   = (state == S_PRELOAD) && (pl_phase == 2'd1);
        c2_b_rd_addr = C2_B_ADDR_W'(pl_addr);
        sk_b_rd_en   = (state == S_PRELOAD) && (pl_phase == 2'd2);
        sk_b_rd_addr = SK_B_ADDR_W'(pl_addr);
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
            pl_phase <= '0;
            pl_addr  <= '0;
            pl_valid <= 1'b0;
            k_addr   <= '0;
            ic_addr  <= '0;
            for (int c = 0; c < C_OUT; c++) begin
                c1_out[c]   <= '0;
                sk_latch[c] <= '0;
                y_data[c]   <= '0;
                c1_bias[c]  <= '0;
                c2_bias[c]  <= '0;
                sk_bias[c]  <= '0;
            end
            for (int p = 0; p < N_PAR; p++)
                c1_val_lat[p] <= '0;
            for (int c = 0; c < C_IN; c++) x_saved[c] <= '0;
            c1_head   <= '0;
            c2_head   <= '0;
            c1_fill   <= '0;
            c2_fill   <= '0;
            c1_w_base <= '0;
            c2_w_base <= '0;
            sk_w_base <= '0;
        end else begin
            // Defaults
            y_valid <= 1'b0;

            // Register circ-buffer reads: breaks deep MUX → DSP48 path.
            // tap_pos computed combinationally from k_addr; registered
            // output arrives next cycle aligned with BRAM weight data.
            c1_act_r <= c1_tap_valid ? c1_circ[c1_tap_pos][ic_addr] : '0;
            c2_act_r <= c2_tap_valid ? c2_circ[c2_tap_pos][ic_addr] : '0;
            sk_act_r <= x_saved[ic_addr];

            unique case (state)

            // ─────────────────────────────────────────────────────────────
            S_IDLE: begin
                if (x_valid) begin
                    if (T_LEN == 1) begin
                        rst_cnt <= '0;
                        state   <= S_RST;
                    end else begin
                        t_in  <= T_W'(1);
                        state <= S_RECV;
                    end
                end
            end

            // ─────────────────────────────────────────────────────────────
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

            // ─────────────────────────────────────────────────────────────
            S_RST: begin
                rst_cnt <= rst_cnt + 1'b1;
                if (rst_cnt == 2'd2) begin
                    c1_head <= '0;
                    c2_head <= '0;
                    c1_fill <= '0;
                    c2_fill <= '0;
                    // Start bias preload
                    pl_phase <= '0;
                    pl_addr  <= '0;
                    pl_valid <= 1'b0;
                    state    <= S_PRELOAD;
                end
            end

            // ─────────────────────────────────────────────────────────────
            // Preload bias registers from BRAM (C_OUT reads per conv phase)
            S_PRELOAD: begin
                pl_valid <= 1'b1;

                if (pl_valid) begin
                    case (pl_phase)
                        2'd0: c1_bias[pl_addr - 1] <= c1_b_rd_data;
                        2'd1: c2_bias[pl_addr - 1] <= c2_b_rd_data;
                        2'd2: sk_bias[pl_addr - 1] <= sk_b_rd_data;
                        default: ;
                    endcase
                end

                if (int'(pl_addr) == C_OUT) begin
                    if (int'(pl_phase) == PL_PHASES - 1) begin
                        t_proc  <= '0;
                        pstate  <= PS_RD;
                        state   <= S_PROC;
                    end else begin
                        pl_phase <= pl_phase + 1'b1;
                        pl_addr  <= '0;
                        pl_valid <= 1'b0;
                    end
                end else begin
                    pl_addr <= pl_addr + 1'b1;
                end
            end

            // ─────────────────────────────────────────────────────────────
            S_PROC: begin
                unique case (pstate)

                // ── Read x_buf entry ─────────────────────────────────
                PS_RD: begin
                    pstate <= PS_RD2;
                end

                // ── Capture x_saved, write circ buf, set up skip ─────
                PS_RD2: begin
                    for (int c = 0; c < C_IN; c++) x_saved[c] <= x_buf_rdata[c];

                    // Write to conv1 circular buffer at head (no shift)
                    for (int c = 0; c < C_IN; c++)
                        c1_circ[c1_head][c] <= x_buf_rdata[c];
                    c1_head <= (int'(c1_head) + 1 >= C1_WIN_D)
                               ? '0 : C1_PTR_W'(int'(c1_head) + 1);
                    if (int'(c1_fill) < C1_WIN_D)
                        c1_fill <= C1_FILL_W'(int'(c1_fill) + 1);

                    grp     <= '0;
                    sub     <= '0;
                    k_addr  <= '0;
                    ic_addr <= '0;

                    if (HAS_SKIP_PROJ) begin
                        sk_w_base <= '0;
                        pstate <= PS_SK;
                    end else begin
                        for (int c = 0; c < C_OUT; c++)
                            sk_latch[c] <= x_buf_rdata[c];
                        c1_w_base <= '0;
                        pstate <= PS_C1;
                    end
                end

                // ── Skip conv MAC sequence ───────────────────────────
                PS_SK: begin
                    // Counter advancement: skip has K=1 → only ic varies
                    if (sub < SUB_W'(TAPS_SK))
                        ic_addr <= IC_W'(int'(ic_addr) + 1);

                    if (sub == SUB_W'(TAPS_SK + 2)) begin
                        // Group complete: requant + store
                        for (int p = 0; p < N_PAR; p++) begin
                            int oc;
                            logic signed [47:0] total;
                            oc = int'(grp) * N_PAR + p;
                            total = mac_acc[p] + 48'(signed'(sk_bias[oc]));
                            sk_latch[oc] <= q_round_shift_sat16(total, SHIFT_SK);
                        end
                        if (int'(grp) == N_GROUPS - 1) begin
                            grp <= '0; sub <= '0;
                            k_addr <= '0; ic_addr <= '0;
                            c1_w_base <= '0;
                            pstate <= PS_C1;
                        end else begin
                            grp <= GRP_W'(int'(grp) + 1);
                            sub <= '0;
                            k_addr <= '0; ic_addr <= '0;
                            sk_w_base <= SK_W_ADDR_W'((int'(grp) + 1) * TAPS_SK);
                        end
                    end else begin
                        sub <= SUB_W'(int'(sub) + 1);
                    end
                end

                // ── Conv1 MAC sequence ───────────────────────────────
                PS_C1: begin
                    // Counter advancement: k inner (0..K-1), ic outer
                    if (sub < SUB_W'(TAPS_C1)) begin
                        if (int'(k_addr) == K - 1) begin
                            k_addr  <= '0;
                            ic_addr <= IC_W'(int'(ic_addr) + 1);
                        end else begin
                            k_addr <= K_W'(int'(k_addr) + 1);
                        end
                    end

                    if (sub == SUB_W'(TAPS_C1 + 2)) begin
                        for (int p = 0; p < N_PAR; p++) begin
                            int oc;
                            logic signed [47:0] total;
                            oc = int'(grp) * N_PAR + p;
                            total = mac_acc[p] + 48'(signed'(c1_bias[oc]));
                            c1_val_lat[p] <= q_round_shift_sat16(total, SHIFT_C1);
                        end
                        sub <= SUB_W'(int'(sub) + 1);
                    end else if (sub == SUB_W'(TAPS_C1 + 3)) begin
                        for (int p = 0; p < N_PAR; p++) begin
                            int oc;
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

                // ── Update conv2 circular buffer with conv1 output ───
                PS_UPD2: begin
                    // Write to conv2 circular buffer at head (no shift)
                    for (int c = 0; c < C_OUT; c++)
                        c2_circ[c2_head][c] <= c1_out[c];
                    c2_head <= (int'(c2_head) + 1 >= C2_WIN_D)
                               ? '0 : C2_PTR_W'(int'(c2_head) + 1);
                    if (int'(c2_fill) < C2_WIN_D)
                        c2_fill <= C2_FILL_W'(int'(c2_fill) + 1);
                    grp <= '0; sub <= '0;
                    k_addr <= '0; ic_addr <= '0;
                    c2_w_base <= '0;
                    pstate <= PS_C2;
                end

                // ── Conv2 MAC sequence ───────────────────────────────
                PS_C2: begin
                    // Counter advancement: k inner (0..K-1), ic outer
                    if (sub < SUB_W'(TAPS_C2)) begin
                        if (int'(k_addr) == K - 1) begin
                            k_addr  <= '0;
                            ic_addr <= IC_W'(int'(ic_addr) + 1);
                        end else begin
                            k_addr <= K_W'(int'(k_addr) + 1);
                        end
                    end

                    if (sub == SUB_W'(TAPS_C2 + 2)) begin
                        // Stage 1: requant conv2 MAC → pipeline latch
                        for (int p = 0; p < N_PAR; p++) begin
                            int oc;
                            logic signed [47:0] c2_total;
                            oc = int'(grp) * N_PAR + p;
                            c2_total = mac_acc[p] + 48'(signed'(c2_bias[oc]));
                            c2_val_lat[p] <= q_round_shift_sat16(c2_total, SHIFT_C2);
                        end
                        sub <= SUB_W'(int'(sub) + 1);
                    end else if (sub == SUB_W'(TAPS_C2 + 3)) begin
                        // Stage 2: residual add + ReLU (from registered c2_val)
                        for (int p = 0; p < N_PAR; p++) begin
                            int oc;
                            logic signed [47:0] a64, b64, ra_sum;
                            oc = int'(grp) * N_PAR + p;
                            a64 = 48'(signed'(c2_val_lat[p]));
                            b64 = 48'(signed'(sk_latch[oc]));
                            if (RES_A_SHIFT > 0) a64 = a64 >>> RES_A_SHIFT;
                            else if (RES_A_SHIFT < 0) a64 = a64 <<< (-RES_A_SHIFT);
                            if (RES_B_SHIFT > 0) b64 = b64 >>> RES_B_SHIFT;
                            else if (RES_B_SHIFT < 0) b64 = b64 <<< (-RES_B_SHIFT);
                            ra_sum = a64 + b64;
                            y_data[oc] <= (ra_sum >= 0) ? sat16(ra_sum) : '0;
                        end
                        if (int'(grp) == N_GROUPS - 1) begin
                            pstate <= PS_RA;
                        end else begin
                            grp <= GRP_W'(int'(grp) + 1);
                            sub <= '0;
                            k_addr <= '0; ic_addr <= '0;
                            c2_w_base <= C2_W_ADDR_W'((int'(grp) + 1) * TAPS_C2);
                        end
                    end else begin
                        sub <= SUB_W'(int'(sub) + 1);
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
