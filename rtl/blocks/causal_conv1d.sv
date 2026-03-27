// ============================================================================
// causal_conv1d.sv — Streaming INT16 causal Conv1d
// ============================================================================
// Implements one Conv1d(C_in→C_out, K, dilation=D, causal padding) layer.
// Matches quantize_tcnlite.py INT16 integer arithmetic exactly:
//   acc[oc] = sum_{ic=0..C_IN-1, k=0..K-1} w[oc,ic,k] * x[ic, t - k*D]
//   out[oc] = relu_if_EN( q_round_shift_sat16(acc[oc] + bias[oc], SHIFT) )
//   SHIFT   = IN_FRAC + W_FRAC - OUT_FRAC
//
// ── Weight memory interface ──────────────────────────────────────────────────
// Weights and biases live in parent-owned weight_bram instances (Port A loaded
// by axi_lite_weight_loader at boot; Port B read here).
//
//   Weight BRAM layout (INT16, row-major):
//     addr = oc * C_IN * K + ic * K + k
//   Bias BRAM layout (INT32):
//     addr = oc
//
// ── Dataflow (fully serial) ───────────────────────────────────────────────────
// One MAC unit is shared across all (oc, ic, k) combinations.
// Throughput: 1 output time-step every (C_OUT*C_IN*K + C_OUT + overhead) cycles.
// This is suitable for offline/batch inference on Zynq-7020 PL.
//
// Pipeline stages in S_MAC:
//   cycle N  : issue w_rd_addr, capture delay_buf tap into x_tap_r
//   cycle N+1: w_rd_data valid; drive MAC with (w_rd_data, x_tap_r)
//              → mac accumulates from N+1 onward; first cycle is bubble (OK
//                because smac_clr fires on cycle 0's registered result)
//
// ── Causal delay buffer ───────────────────────────────────────────────────────
// Ring buffer of depth DELAY_DEPTH = (K-1)*DILATION+1 per input channel.
// buf_head points to the slot that was LAST written (newest sample).
//   tap k accesses: offset (buf_head - k*DILATION + DELAY_DEPTH) % DELAY_DEPTH
//
// Parameters:
//   C_IN, C_OUT : channel counts
//   K           : kernel size
//   DILATION    : dilation factor (must be power-of-2 for TCN)
//   IN_FRAC     : input activation Q-format frac bits
//   W_FRAC      : weight Q-format frac bits
//   OUT_FRAC    : output activation Q-format frac bits
//   EN_RELU     : 1=apply ReLU after requant, 0=linear
//   W_ADDR_W    : weight BRAM address width (≥ clog2(C_OUT*C_IN*K))
//   B_ADDR_W    : bias  BRAM address width (≥ clog2(C_OUT))
// ============================================================================

module causal_conv1d
    import nn_pkg::*;
#(
    parameter int C_IN     = 1,
    parameter int C_OUT    = 64,
    parameter int K        = 3,
    parameter int DILATION = 1,
    parameter int IN_FRAC  = 8,
    parameter int W_FRAC   = 8,
    parameter int OUT_FRAC = 8,
    parameter int EN_RELU  = 1,
    parameter int W_ADDR_W = 14,
    parameter int B_ADDR_W = 7
)(
    input  logic clk,
    input  logic rst_n,

    // ── Streaming input (one time-step per valid) ─────────────────────
    input  logic                    x_valid,
    input  logic signed [15:0]      x_data [C_IN],

    // ── Streaming output ───────────────────────────────────────────────
    output logic                    y_valid,
    output logic signed [15:0]      y_data [C_OUT],

    // ── Weight BRAM Port B ─────────────────────────────────────────────
    output logic                    w_rd_en,
    output logic [W_ADDR_W-1:0]     w_rd_addr,
    input  logic signed [15:0]      w_rd_data,

    // ── Bias BRAM Port B ───────────────────────────────────────────────
    output logic                    b_rd_en,
    output logic [B_ADDR_W-1:0]     b_rd_addr,
    input  logic signed [31:0]      b_rd_data
);

    // ── Constants ──────────────────────────────────────────────────────
    localparam int DELAY_DEPTH  = (K - 1) * DILATION + 1;
    localparam int TAPS_PER_OUT = C_IN * K;
    // sub counter: 0=CLR, 1..TAPS_PER_OUT=MAC fires, TAPS_PER_OUT+1=settle,
    //              TAPS_PER_OUT+2=write y_reg
    localparam int CYCS_PER_OC  = TAPS_PER_OUT + 3;
    localparam int SHIFT        = IN_FRAC + W_FRAC - OUT_FRAC;

    // Counter widths
    localparam int SUB_W = $clog2(CYCS_PER_OC + 1) + 1;
    localparam int OC_W  = $clog2(C_OUT + 1) + 1;
    localparam int DD_W  = $clog2(DELAY_DEPTH + 1) + 1;
    localparam int TAP_W = $clog2(TAPS_PER_OUT + 1) + 1;

    // ── Delay buffer ───────────────────────────────────────────────────
    logic signed [15:0]  delay_buf [C_IN][DELAY_DEPTH];
    logic [DD_W-1:0]     buf_head; // index of newest sample

    // ── MAC instance ───────────────────────────────────────────────────
    logic                smac_clr, smac_en;
    logic signed [15:0]  smac_a, smac_b;
    logic signed [47:0]  smac_acc;

    mac #(.DATA_WIDTH(16), .ACC_WIDTH(48)) u_smac (
        .clk     (clk),
        .rst_n   (rst_n),
        .clr     (smac_clr),
        .en      (smac_en),
        .a       (smac_a),
        .b       (smac_b),
        .acc_out (smac_acc)
    );

    // ── FSM ────────────────────────────────────────────────────────────
    typedef enum logic [1:0] {S_IDLE, S_WAIT, S_MAC, S_BIAS} state_t;
    state_t state;

    logic [OC_W-1:0]  cur_oc; // output channel being computed
    logic [SUB_W-1:0] sub;    // position within one output channel

    // Output registers
    logic signed [15:0]  y_reg [C_OUT];
    // Latched bias for current oc
    logic signed [31:0]  b_latch;

    // Decode tap index within current oc from sub (sub=1..TAPS_PER_OUT)
    // tap_idx = sub - 1 (0-based), valid when sub in [1, TAPS_PER_OUT]
    logic [TAP_W-1:0] tap_idx;   // sub - 1
    logic [OC_W-1:0]  mac_ic;
    logic [OC_W-1:0]  mac_k;
    always_comb begin
        tap_idx = TAP_W'(sub >= 1 ? int'(sub) - 1 : 0);
        mac_ic  = OC_W'(int'(tap_idx) / K);
        mac_k   = OC_W'(int'(tap_idx) % K);
    end

    // Delay buffer read index for tap k (combinational from mac_k)
    // buf_head points to next-empty slot; newest sample is at buf_head-1
    // tap k: buf_head - 1 - k*DILATION (mod DELAY_DEPTH)
    logic [DD_W-1:0] tap_pos;
    always_comb begin : tap_pos_calc
        automatic logic signed [DD_W:0] raw;
        raw     = signed'({{1{1'b0}}, buf_head}) - 1
                  - signed'({{1{1'b0}}, OC_W'(mac_k)}) * DILATION;
        tap_pos = DD_W'((raw % DELAY_DEPTH + DELAY_DEPTH) % DELAY_DEPTH);
    end

    // Weight BRAM:
    //   At sub=0: issue w_rd_addr for tap=0 so data arrives at sub=1
    //   At sub=1..TAPS_PER_OUT-1: issue for next tap (tap=sub), data arrives sub+1
    //   At sub=TAPS_PER_OUT: stop (last tap's data already in pipeline)
    assign w_rd_en   = (state == S_MAC) && (sub <= SUB_W'(TAPS_PER_OUT - 1));
    assign w_rd_addr = W_ADDR_W'(int'(cur_oc) * TAPS_PER_OUT + int'(sub)); // sub=tap addr

    // Bias BRAM: issue at sub=0, data arrives at sub=1, latch at sub=1
    assign b_rd_en   = (state == S_MAC) && (sub == '0);
    assign b_rd_addr = B_ADDR_W'(cur_oc);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state    <= S_IDLE;
            cur_oc   <= '0;
            sub      <= '0;
            buf_head <= '0;
            y_valid  <= 1'b0;
            smac_clr <= 1'b1;
            smac_en  <= 1'b0;
            smac_a   <= '0;
            smac_b   <= '0;
            b_latch  <= '0;
            for (int c = 0; c < C_IN; c++)
                for (int d = 0; d < DELAY_DEPTH; d++)
                    delay_buf[c][d] <= '0;
            for (int o = 0; o < C_OUT; o++) begin
                y_reg[o]  <= '0;
                y_data[o] <= '0;
            end
        end else begin
            smac_clr <= 1'b0;
            smac_en  <= 1'b0;
            y_valid  <= 1'b0;

            unique case (state)

                // ──────────────────────────────────────────────────────
                S_IDLE: begin
                    if (x_valid) begin
                        // Write new sample into delay buffer ring
                        for (int c = 0; c < C_IN; c++)
                            delay_buf[c][buf_head] <= x_data[c];
                        buf_head <= DD_W'((int'(buf_head) + 1) % DELAY_DEPTH);
                        cur_oc   <= '0;
                        sub      <= '0;
                        state    <= S_WAIT;
                    end
                end

                // ──────────────────────────────────────────────────────
                // S_WAIT: one cycle so buf_head update is registered
                S_WAIT: begin
                    sub   <= '0;
                    state <= S_MAC;
                end

                // ──────────────────────────────────────────────────────
                S_MAC: begin
                    // sub=0: CLR mac, issue w[tap=0], issue b_rd (handled above)
                    if (sub == '0) begin
                        smac_clr <= 1'b1;
                    end

                    // sub=1: b_rd_data valid → latch bias
                    if (sub == SUB_W'(1)) begin
                        b_latch <= b_rd_data;
                    end

                    // sub=1..TAPS_PER_OUT: fire MAC with w_rd_data (from sub-1 addr)
                    //   and delay_buf sample for that tap
                    if (sub >= SUB_W'(1) && sub <= SUB_W'(TAPS_PER_OUT)) begin
                        smac_en <= 1'b1;
                        smac_a  <= w_rd_data;                          // tap_idx = sub-1
                        smac_b  <= delay_buf[int'(mac_ic)][tap_pos];   // tap_idx decoded above
                    end

                    // sub=TAPS_PER_OUT+2: smac_acc has all TAPS_PER_OUT products
                    if (sub == SUB_W'(TAPS_PER_OUT + 2)) begin
                        automatic logic signed [47:0] total;
                        total = smac_acc + 48'(signed'(b_latch));
                        if (EN_RELU)
                            y_reg[cur_oc] <= (total >= 0)
                                ? q_round_shift_sat16(total, SHIFT)
                                : '0;
                        else
                            y_reg[cur_oc] <= q_round_shift_sat16(total, SHIFT);

                        if (int'(cur_oc) == C_OUT - 1) begin
                            state <= S_BIAS;
                        end else begin
                            cur_oc <= OC_W'(int'(cur_oc) + 1);
                            sub    <= '0;
                        end
                    end else begin
                        sub <= SUB_W'(int'(sub) + 1);
                    end
                end

                // ──────────────────────────────────────────────────────
                S_BIAS: begin
                    for (int o = 0; o < C_OUT; o++)
                        y_data[o] <= y_reg[o];
                    y_valid <= 1'b1;
                    state   <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
