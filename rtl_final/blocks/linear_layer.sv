// ============================================================================
// linear_layer.sv — Streaming INT16 fully-connected (Linear) layer
// ============================================================================
// Implements y = relu_if_EN( q_round_shift_sat16(W·x + b, SHIFT) )
// where SHIFT = IN_FRAC + W_FRAC - OUT_FRAC.
//
// ── Weight memory interface ──────────────────────────────────────────────────
// Weight BRAM layout (INT16, row-major):
//   addr = oc * D_IN + ic      → INT16 weight W[oc][ic]
// Bias BRAM layout (INT32):
//   addr = oc
//
// ── Dataflow (serial) ────────────────────────────────────────────────────────
// Input:  x_valid + x_data[D_IN]  — full vector presented in one cycle
//         (input is already registered by previous layer)
// Output: y_valid + y_data[D_OUT] — after D_OUT × D_IN + D_OUT + overhead cycles
//
// One mac unit, serialised over oc=0..D_OUT-1, tap=0..D_IN-1.
// Throughput: D_OUT*(D_IN+1) cycles per inference step.
//
// Parameters:
//   D_IN     : input dimension  (88 for FNN input, 128 for hidden)
//   D_OUT    : output dimension (128 or 7)
//   IN_FRAC  : input  Q-format frac bits
//   W_FRAC   : weight Q-format frac bits
//   OUT_FRAC : output Q-format frac bits
//   EN_RELU  : 1=apply ReLU after requant, 0=linear (last layer uses 0)
//   W_ADDR_W : weight BRAM addr width (≥ clog2(D_OUT*D_IN))
//   B_ADDR_W : bias   BRAM addr width (≥ clog2(D_OUT))
// ============================================================================

module linear_layer
    import nn_pkg::*;
#(
    parameter int D_IN     = 88,
    parameter int D_OUT    = 128,
    parameter int IN_FRAC  = 8,
    parameter int W_FRAC   = 8,
    parameter int OUT_FRAC = 8,
    parameter int EN_RELU  = 1,
    parameter int W_ADDR_W = 14,   // ≥ clog2(D_OUT * D_IN)
    parameter int B_ADDR_W = 7     // ≥ clog2(D_OUT)
)(
    input  logic clk,
    input  logic rst_n,

    // ── Input (full vector in one cycle) ──────────────────────────────
    input  logic                    x_valid,
    input  logic signed [15:0]      x_data [D_IN],

    // ── Output ────────────────────────────────────────────────────────
    output logic                    y_valid,
    output logic signed [15:0]      y_data [D_OUT],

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
    localparam int SHIFT       = IN_FRAC + W_FRAC - OUT_FRAC;
    // Total cycles per output channel: D_IN+4
    //   sub=0         : clear MAC
    //   sub=1..D_IN   : MAC fires for ic=0..D_IN-1
    //   sub=D_IN+1    : smac_acc has all D_IN products registered (settle)
    //   sub=D_IN+2    : read smac_acc, add bias, requant into y_val_lat
    //   sub=D_IN+3    : write y_reg[oc] from y_val_lat
    localparam int CYCS_PER_OC = D_IN + 4;
    localparam int OC_W        = $clog2(D_OUT + 1) + 1;
    localparam int SUB_W       = $clog2(CYCS_PER_OC + 1) + 1;

    // ── Pipeline layout per oc (sub-cycle within each oc) ───────────────
    // sub=0       : smac_clr=1; issue w_rd_addr[oc][0]; issue b_rd_addr[oc]
    // sub=1       : smac_clr=0 (bubble — w_data not ready yet; no en)
    // sub=2..D_IN+1: smac_en=1 with w_rd_data (ic=sub-2), x_reg[sub-2]
    //              w_rd_addr advances to ic=sub-1 (data arrives next cycle)
    // sub=D_IN+1  : last MAC fires (ic=D_IN-1); b_rd_data valid (from sub=1 delay)
    // Wait — b_rd_addr issued at sub=0; b_rd_data valid at sub=1.
    // We need b at sub=D_IN+2 (after all MACs). So latch b at sub=1.
    //
    // Actually simpler: issue b_rd_addr at sub=CYCS_PER_OC-2=D_IN.
    //   b_rd_data valid at sub=D_IN+1 (last MAC cycle).
    //   At sub=D_IN+1: smac_en fires last MAC. smac_acc has D_IN-1 products.
    //   At the NEXT clock edge (sub=0 of next oc or end of OC): smac_acc has all D_IN.
    // So we need ONE more cycle: CYCS_PER_OC must be D_IN+3:
    //   sub=0       : smac_clr
    //   sub=1..D_IN : smac_en (MAC fires for ic=0..D_IN-1)
    //                 w_rd_addr for sub: addr=ic=sub-1 (so w_data arrives at sub+1=sub+1)
    // Hmm, let me redo this precisely.
    //
    // ── Clean pipeline definition ─────────────────────────────────────
    // BRAM has 1-cycle latency: addr at cycle T → data at cycle T+1.
    // We issue w_rd_addr for ic=sub at SUB-ADDR cycle:
    //   sub_addr = sub (addr_cycle = absolute seq)
    //   w_rd_data for ic=sub arrives at sub_addr+1.
    // We fire MAC for ic=sub at MAC cycle = sub_addr+1.
    //   Before MAC fires, we need smac to be cleared. Don't clear AND en in same cycle.
    //
    // FINAL clean schedule per oc (CYCS_PER_OC = D_IN + 2):
    //   sub=0              : smac_clr=1 only; w_rd_addr=ic=0; b_rd_addr=oc
    //   sub=1..D_IN        : smac_en=1; a/b = w_rd_data(ic=sub-1), x_reg[sub-1]
    //                        (sub=1 uses w_rd_data from sub=0's addr → ic=0 ✓)
    //                        for sub<D_IN: w_rd_addr = ic=sub (prefetch next)
    //                        for sub=D_IN: w_rd_addr = don't care (last data in flight)
    //   sub=D_IN+1 (FINAL) : smac_acc has all D_IN products; b_rd_data valid
    //                        (b_rd_en at sub=0 → b arrives sub=1; hold in b_latch);
    //                        compute total=acc+bias; write y_reg[oc]
    //
    // b_rd_data arrives at sub=1; save it in b_latch for sub=D_IN+1.
    // At sub=D_IN+1, smac_acc = registered result of all D_IN MAC fires.

    // ── Input register ─────────────────────────────────────────────────
    logic signed [15:0] x_reg [D_IN];

    // ── Output register ────────────────────────────────────────────────
    logic signed [15:0] y_reg [D_OUT];

    // ── MAC unit ────────────────────────────────────────────────────────
    logic               smac_clr, smac_en;
    logic signed [15:0] smac_a, smac_b;
    logic signed [47:0] smac_acc;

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
    typedef enum logic [1:0] {S_IDLE, S_MAC, S_OUT} state_t;
    state_t state;

    logic [OC_W-1:0]   cur_oc;  // which output channel (registered counter)
    logic [SUB_W-1:0]  sub;     // sub-cycle within cur_oc (registered counter)
    logic [W_ADDR_W-1:0] w_base; // base weight addr for cur_oc (= cur_oc*D_IN)
    logic              y_reg_valid;

    logic signed [31:0] b_latch; // holds bias data latched at sub=1
    logic signed [15:0] y_val_lat;

    // Weight BRAM — address uses registered w_base to avoid multiplication
    assign w_rd_en   = (state == S_MAC) && (sub <= SUB_W'(D_IN - 1));
    assign w_rd_addr = (sub == '0)
                       ? w_base                                       // ic=0
                       : W_ADDR_W'(int'(w_base) + int'(sub));        // ic=sub

    // Bias BRAM: issue at sub=0 for current oc
    assign b_rd_en   = (state == S_MAC) && (sub == '0);
    assign b_rd_addr = B_ADDR_W'(cur_oc);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state    <= S_IDLE;
            cur_oc   <= '0;
            sub      <= '0;
            w_base   <= '0;
            y_valid  <= 1'b0;
            smac_clr <= 1'b0;
            smac_en  <= 1'b0;
            smac_a   <= '0;
            smac_b   <= '0;
            b_latch  <= '0;
            y_val_lat <= '0;
            y_reg_valid <= 1'b0;
        end else begin
            smac_clr <= 1'b0;
            smac_en  <= 1'b0;
            y_valid  <= 1'b0;

            unique case (state)

                // ──────────────────────────────────────────────────────
                S_IDLE: begin
                    if (x_valid) begin
                        for (int i = 0; i < D_IN; i++) x_reg[i] <= x_data[i];
                        cur_oc <= '0;
                        sub    <= '0;
                        w_base <= '0;
                        y_reg_valid <= 1'b0;
                        state  <= S_MAC;
                    end
                end

                // ──────────────────────────────────────────────────────
                S_MAC: begin
                    // sub=0: clear MAC for this oc (no multiply yet)
                    if (sub == '0) begin
                        smac_clr <= 1'b1;
                    end
                    // sub=1: b_rd_data is now valid (latency-1 from sub=0 addr)
                    else if (sub == SUB_W'(1)) begin
                        b_latch <= b_rd_data;
                    end
                    // sub=1..D_IN: fire MAC for ic=sub-1
                    if (sub >= SUB_W'(1) && sub <= SUB_W'(D_IN)) begin
                        smac_a  <= w_rd_data;            // w[cur_oc][sub-1]
                        smac_b  <= x_reg[sub - 1'b1];   // x[sub-1]
                        smac_en <= 1'b1;
                    end
                    // sub=D_IN+2: smac_acc = sum of all D_IN products (settled)
                    if (sub == SUB_W'(D_IN + 2)) begin
                        automatic logic signed [47:0] total;
                        total = smac_acc + 48'(signed'(b_latch));
                        if (EN_RELU)
                            y_val_lat <= (total >= 0)
                                ? q_round_shift_sat16(total, SHIFT)
                                : '0;
                        else
                            y_val_lat <= q_round_shift_sat16(total, SHIFT);
                    end

                    if (sub == SUB_W'(D_IN + 3)) begin
                        y_reg[cur_oc] <= y_val_lat;
                        if (cur_oc == OC_W'(D_OUT - 1))
                            y_reg_valid <= 1'b1;
                    end

                    // Advance sub / oc counters
                    if (sub == SUB_W'(CYCS_PER_OC - 1)) begin
                        sub <= '0;
                        if (cur_oc == OC_W'(D_OUT - 1))
                            state <= S_OUT;
                        else begin
                            cur_oc <= cur_oc + 1'b1;
                            w_base <= W_ADDR_W'(int'(w_base) + D_IN);
                        end
                    end else begin
                        sub <= sub + 1'b1;
                    end
                end

                // ──────────────────────────────────────────────────────
                S_OUT: begin
                    if (y_reg_valid) begin
                        for (int o = 0; o < D_OUT; o++) y_data[o] <= y_reg[o];
                        y_valid <= 1'b1;
                    end
                    y_reg_valid <= 1'b0;
                    state   <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
