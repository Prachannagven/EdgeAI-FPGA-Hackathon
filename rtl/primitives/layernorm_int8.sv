// ============================================================================
// layernorm_int8.sv — Fixed-point INT8 Layer Normalization
// ============================================================================
// Implements: y[i] = gamma[i] * (x[i] - mean) / sqrt(var + eps) + beta[i]
//
// For INT8 inference on FPGA:
//   1. Compute mean:   mu = sum(x[i]) / VEC_LEN        (arith shift for pow2)
//   2. Centre:         c[i]  = x[i] - mu
//   3. Compute var:    var = sum(c[i]^2) / VEC_LEN
//   4. Inv-sqrt:       isqrt = LUT[var]                 (7-bit addr → 8-bit Q0.7)
//   5. Normalise:      n[i]  = c[i] * isqrt             (shift back)
//   6. Scale+bias:     y[i]  = n[i] * gamma[i] + beta[i]
//
// gamma/beta are INT8 constants loaded at boot from weight memory.
// VEC_LEN must be power-of-2 (16, 32, 64, 128).
//
// Interface: streaming — load VEC_LEN elements via x_in + x_valid,
// then VEC_LEN results appear on y_out + y_valid.
//
// Latency: VEC_LEN+6 cycles (load + 6-stage pipeline)
//
// Parameters:
//   VEC_LEN : normalisation dimension (default 16)
// ============================================================================

module layernorm_int8 #(
    parameter int VEC_LEN = 16
)(
    input  logic                clk,
    input  logic                rst_n,

    // Input: stream VEC_LEN elements, one per cycle
    input  logic signed [7:0]   x_in,
    input  logic                x_valid,

    // Gamma/beta weights (preloaded, addressed by element index)
    input  logic signed [7:0]   gamma [VEC_LEN],
    input  logic signed [7:0]   beta  [VEC_LEN],

    // Output: stream VEC_LEN normalised elements
    output logic signed [7:0]   y_out,
    output logic                y_valid
);

    // ── Derived constants ────────────────────────────────────────────────
    function automatic int clog2_exact(input int val);
        int s;
        s = 0;
        while ((1 << s) < val) s++;
        return s;
    endfunction

    localparam int LOG2_VEC = clog2_exact(VEC_LEN);
    localparam int IDX_W    = $clog2(VEC_LEN);

    // ── Input buffer ─────────────────────────────────────────────────────
    logic signed [7:0] x_buf [VEC_LEN];
    logic [IDX_W-1:0] load_idx;
    logic load_done;

    // ── Mean accumulator ─────────────────────────────────────────────────
    // sum needs log2(VEC_LEN) + 8 bits: max = 128 * 127 = 16256 → 15 bits
    logic signed [15:0] sum_acc;
    logic signed [7:0] mean_val;

    // ── Centred values ───────────────────────────────────────────────────
    logic signed [8:0] c_buf [VEC_LEN];      // 9-bit to avoid overflow

    // ── Variance accumulator ─────────────────────────────────────────────
    // max = 128 * 255^2 ≈ 8M → need 24 bits
    logic signed [23:0] var_acc;
    logic [6:0] var_addr;
    logic signed [7:0] inv_sqrt;  // Q0.7

    // ── Pipeline FSM ─────────────────────────────────────────────────────
    typedef enum logic [2:0] {
        S_IDLE,
        S_CENTRE,    // compute c[i] = x[i] - mean, accumulate var
        S_VARIANCE,  // add last c^2
        S_ISQRT,     // compute var_addr from var_acc
        S_ISQRT2,    // read inv_sqrt from LUT (var_addr now settled)
        S_NORM,      // normalise and output
        S_DONE
    } state_t;

    state_t state;
    logic [IDX_W-1:0] proc_idx;

    // ── Combinational: compute normalised output for current element ─────
    logic signed [15:0] norm_product;
    logic signed [7:0]  norm_val;
    logic signed [15:0] scale_product;
    logic signed [7:0]  y_comb;

    always_comb begin
        norm_product  = 16'(c_buf[proc_idx]) * 16'(inv_sqrt);
        norm_val      = 8'(norm_product >>> 7);
        scale_product = 16'(norm_val) * 16'(gamma[proc_idx]);
        y_comb        = 8'(scale_product >>> 7) + beta[proc_idx];
    end

    // ── Inverse sqrt LUT (7-bit → 8-bit) ────────────────────────────────
    // isqrt[i] ≈ round(128 / sqrt(i+1))
    logic [7:0] isqrt_lut [128];

    initial begin
        isqrt_lut[0]   = 8'd127;  // 1/sqrt(1) = 1.0 → clamped 127
        isqrt_lut[1]   = 8'd90;   // 1/sqrt(2) ≈ 0.707
        isqrt_lut[2]   = 8'd73;   // 1/sqrt(3) ≈ 0.577
        isqrt_lut[3]   = 8'd64;   // 1/sqrt(4) = 0.5
        isqrt_lut[4]   = 8'd57;   // 1/sqrt(5) ≈ 0.447
        isqrt_lut[5]   = 8'd52;   // 1/sqrt(6) ≈ 0.408
        isqrt_lut[6]   = 8'd48;   // 1/sqrt(7) ≈ 0.378
        isqrt_lut[7]   = 8'd45;   // 1/sqrt(8) ≈ 0.354
        isqrt_lut[8]   = 8'd42;   // 1/sqrt(9) ≈ 0.333
        isqrt_lut[9]   = 8'd40;   // 1/sqrt(10)
        isqrt_lut[10]  = 8'd38;
        isqrt_lut[11]  = 8'd36;
        isqrt_lut[12]  = 8'd35;
        isqrt_lut[13]  = 8'd34;
        isqrt_lut[14]  = 8'd33;
        isqrt_lut[15]  = 8'd32;   // 1/sqrt(16)
        isqrt_lut[16]  = 8'd31;
        isqrt_lut[17]  = 8'd30;
        isqrt_lut[18]  = 8'd29;
        isqrt_lut[19]  = 8'd28;
        isqrt_lut[20]  = 8'd27;
        isqrt_lut[21]  = 8'd27;
        isqrt_lut[22]  = 8'd26;
        isqrt_lut[23]  = 8'd26;
        isqrt_lut[24]  = 8'd25;
        isqrt_lut[25]  = 8'd25;
        isqrt_lut[26]  = 8'd24;
        isqrt_lut[27]  = 8'd24;
        isqrt_lut[28]  = 8'd23;
        isqrt_lut[29]  = 8'd23;
        isqrt_lut[30]  = 8'd23;
        isqrt_lut[31]  = 8'd22;
        for (int i = 32; i < 128; i++) begin
            if      (i < 36)  isqrt_lut[i] = 8'd21;
            else if (i < 42)  isqrt_lut[i] = 8'd20;
            else if (i < 49)  isqrt_lut[i] = 8'd19;
            else if (i < 58)  isqrt_lut[i] = 8'd17;
            else if (i < 65)  isqrt_lut[i] = 8'd16;
            else if (i < 74)  isqrt_lut[i] = 8'd15;
            else if (i < 85)  isqrt_lut[i] = 8'd14;
            else if (i < 98)  isqrt_lut[i] = 8'd13;
            else if (i < 114) isqrt_lut[i] = 8'd12;
            else              isqrt_lut[i] = 8'd11;
        end
    end

    // ── Main FSM ─────────────────────────────────────────────────────────
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state     <= S_IDLE;
            proc_idx  <= '0;
            load_idx  <= '0;
            load_done <= 1'b0;
            sum_acc   <= '0;
            mean_val  <= '0;
            var_acc   <= '0;
            var_addr  <= '0;
            inv_sqrt  <= '0;
            y_valid   <= 1'b0;
            y_out     <= '0;
        end else begin
            y_valid <= 1'b0;  // default: no output

            case (state)
                // ── IDLE: Load input vector ──────────────────────────────
                S_IDLE: begin
                    if (x_valid && !load_done) begin
                        x_buf[load_idx] <= x_in;
                        sum_acc         <= sum_acc + 16'(x_in);
                        if (load_idx == IDX_W'(VEC_LEN - 1)) begin
                            load_done <= 1'b1;
                        end else begin
                            load_idx <= load_idx + 1;
                        end
                    end
                    if (load_done) begin
                        mean_val <= 8'(sum_acc >>> LOG2_VEC);
                        state    <= S_CENTRE;
                        proc_idx <= '0;
                        var_acc  <= '0;
                    end
                end

                // ── CENTRE: c[i] = x[i] - mean, accumulate c[i]^2 ──────
                S_CENTRE: begin
                    c_buf[proc_idx] <= 9'(x_buf[proc_idx]) - 9'(mean_val);

                    // Accumulate variance from previously computed c values
                    if (proc_idx > 0) begin
                        var_acc <= var_acc + 24'(c_buf[proc_idx - 1]) *
                                             24'(c_buf[proc_idx - 1]);
                    end

                    if (proc_idx == IDX_W'(VEC_LEN - 1)) begin
                        state <= S_VARIANCE;
                    end else begin
                        proc_idx <= proc_idx + 1;
                    end
                end

                // ── VARIANCE: add last c^2, compute var_addr ─────────────
                S_VARIANCE: begin
                    var_acc <= var_acc + 24'(c_buf[VEC_LEN - 1]) *
                                        24'(c_buf[VEC_LEN - 1]);
                    state <= S_ISQRT;
                end

                // ── ISQRT: compute LUT address from variance ─────────────
                S_ISQRT: begin
                    begin
                        logic signed [23:0] var_shifted;
                        var_shifted = var_acc >>> LOG2_VEC;
                        var_addr <= (var_shifted > 127) ? 7'd127 : 7'(var_shifted);
                    end
                    state <= S_ISQRT2;
                end

                // ── ISQRT2: read inv_sqrt from LUT (var_addr now settled) ─
                S_ISQRT2: begin
                    inv_sqrt <= 8'(isqrt_lut[var_addr]);
                    state    <= S_NORM;
                    proc_idx <= '0;
                end

                // ── NORM: output normalised elements ─────────────────────
                S_NORM: begin
                    y_out   <= y_comb;
                    y_valid <= 1'b1;

                    if (proc_idx == IDX_W'(VEC_LEN - 1)) begin
                        state <= S_DONE;
                    end else begin
                        proc_idx <= proc_idx + 1;
                    end
                end

                // ── DONE: reset for next vector ──────────────────────────
                S_DONE: begin
                    state     <= S_IDLE;
                    proc_idx  <= '0;
                    load_idx  <= '0;
                    load_done <= 1'b0;
                    sum_acc   <= '0;
                    var_acc   <= '0;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
