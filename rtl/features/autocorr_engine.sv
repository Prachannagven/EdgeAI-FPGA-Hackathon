// ============================================================================
// autocorr_engine.sv — Rolling Pearson Autocorrelation (INT16 Fixed-Point)
// ============================================================================
// Computes 4 autocorrelation features:
//   (lag, window) = [(5,30), (15,60), (30,60), (60,120)]
//
// Pearson correlation of x(t) vs x(t-lag) over a rolling window:
//   r = [n·Σxy - Σx·Σy] / sqrt([n·Σx² - (Σx)²] · [n·Σy² - (Σy)²])
//
// For FPGA, we maintain incremental sums (Σx, Σy, Σxy, Σx², Σy²) and
// update them with add-new / subtract-old on each timestep.
//
// The division and sqrt are approximated using shift/LUT.
// Output is INT16 Q8.7: correlation ∈ [-1, 1] → [-128, 128] in Q8.7.
//
// Uses circular buffer lag reads for both current and lagged values.
// ============================================================================

module autocorr_engine #(
    parameter int WIDTH     = 16,
    parameter int FRAC_BITS = 7,
    parameter int BUF_DEPTH = 1440
)(
    input  logic                        clk,
    input  logic                        rst_n,

    input  logic signed [WIDTH-1:0]     sample,
    input  logic                        sample_valid,

    // Circular buffer read interface
    output logic [$clog2(BUF_DEPTH)-1:0] cb_rd_lag,
    input  logic signed [WIDTH-1:0]      cb_rd_data,
    input  logic [$clog2(BUF_DEPTH):0]   cb_count,

    // 4 autocorrelation outputs
    output logic signed [WIDTH-1:0]     autocorrs [4],
    output logic                        out_valid
);

    localparam int ADDR_W = $clog2(BUF_DEPTH);
    localparam int N_CORR = 4;

    // (lag, window) pairs
    localparam int LAGS [N_CORR]    = '{5, 15, 30, 60};
    localparam int WINDOWS [N_CORR] = '{30, 60, 60, 120};

    // ── Incremental accumulators ─────────────────────────────────────────
    // For each channel: Σx, Σy, Σxy, Σx², Σy²
    logic signed [31:0] sum_x  [N_CORR];
    logic signed [31:0] sum_y  [N_CORR];
    logic signed [47:0] sum_xy [N_CORR];
    logic signed [47:0] sum_x2 [N_CORR];
    logic signed [47:0] sum_y2 [N_CORR];

    // ── FSM ──────────────────────────────────────────────────────────────
    // Need to read from circ_buffer:
    //   For each of 4 channels:
    //     x_new = sample at lag=0 (the new sample, already available)
    //     y_new = sample at lag=LAGS[i]  (lagged companion)
    //     x_old = sample at lag=WINDOWS[i] (evicted x)
    //     y_old = sample at lag=WINDOWS[i]+LAGS[i] (evicted y)
    // Total reads: 4 * 3 = 12 lag reads (x_new is the incoming sample)

    typedef enum logic [2:0] {
        S_IDLE,
        S_READ_Y_NEW,    // Read y_new for each channel (4 reads)
        S_READ_X_OLD,    // Read x_old for each channel (4 reads)
        S_READ_Y_OLD,    // Read y_old for each channel (4 reads)
        S_COMPUTE,
        S_OUTPUT
    } state_t;

    state_t state;
    logic [1:0] rd_ch;  // which channel (0..3)

    logic signed [WIDTH-1:0] new_sample_r;
    logic signed [WIDTH-1:0] y_new [N_CORR];
    logic signed [WIDTH-1:0] x_old [N_CORR];
    logic signed [WIDTH-1:0] y_old [N_CORR];

    // Combinational signals for Verilator compatibility
    logic full_flags [N_CORR];
    logic signed [WIDTH-1:0] corr_comb [N_CORR];

    /* verilator lint_off LATCH */
    always_comb begin
        for (int i = 0; i < N_CORR; i++) begin
            automatic int n;
            automatic logic signed [47:0] numer, denom_x, denom_y;
            automatic logic [47:0] denom_prod;
            automatic logic signed [31:0] corr;

            full_flags[i] = (cb_count >= (ADDR_W+1)'(WINDOWS[i] + LAGS[i]));

            n = (cb_count >= (ADDR_W+1)'(WINDOWS[i]))
              ? WINDOWS[i]
              : int'(cb_count);

            if (n < 2) begin
                corr_comb[i] = '0;
            end else begin
                numer   = 48'(n) * sum_xy[i] - 48'(sum_x[i]) * 48'(sum_y[i]);
                denom_x = 48'(n) * sum_x2[i] - 48'(sum_x[i]) * 48'(sum_x[i]);
                denom_y = 48'(n) * sum_y2[i] - 48'(sum_y[i]) * 48'(sum_y[i]);

                if (denom_x < 0) denom_x = '0;
                if (denom_y < 0) denom_y = '0;

                denom_prod = 48'(isqrt48(denom_x[47] ? '0 : denom_x))
                           * 48'(isqrt48(denom_y[47] ? '0 : denom_y));

                if (denom_prod == 0) begin
                    corr_comb[i] = '0;
                end else begin
                    corr = 32'((numer <<< FRAC_BITS) / 48'(signed'(denom_prod)));
                    if (corr > 32'(1 << FRAC_BITS))
                        corr_comb[i] = WIDTH'(1 << FRAC_BITS);
                    else if (corr < -32'(1 << FRAC_BITS))
                        corr_comb[i] = -WIDTH'(1 << FRAC_BITS);
                    else
                        corr_comb[i] = sat16(corr);
                end
            end
        end
    end
    /* verilator lint_on LATCH */

    // ── Integer square root ──────────────────────────────────────────────
    function automatic logic [23:0] isqrt48(input logic [47:0] val);
        logic [47:0] rem;
        logic [23:0] root, trial;
        rem  = val;
        root = 0;
        for (int i = 23; i >= 0; i--) begin
            trial = root | (24'(1) << i);
            if (48'(trial) * 48'(trial) <= rem)
                root = trial;
        end
        return root;
    endfunction

    // ── Saturation ───────────────────────────────────────────────────────
    function automatic logic signed [WIDTH-1:0] sat16(input logic signed [31:0] v);
        if (v > 32'sd32767)       return 16'sd32767;
        else if (v < -32'sd32768) return -16'sd32768;
        else                      return WIDTH'(v);
    endfunction

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state       <= S_IDLE;
            rd_ch       <= '0;
            out_valid   <= 1'b0;
            new_sample_r <= '0;
            for (int i = 0; i < N_CORR; i++) begin
                sum_x[i]    <= '0;
                sum_y[i]    <= '0;
                sum_xy[i]   <= '0;
                sum_x2[i]   <= '0;
                sum_y2[i]   <= '0;
                y_new[i]    <= '0;
                x_old[i]    <= '0;
                y_old[i]    <= '0;
                autocorrs[i] <= '0;
            end
        end else begin
            out_valid <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (sample_valid) begin
                        new_sample_r <= sample;
                        rd_ch <= '0;
                        state <= S_READ_Y_NEW;
                    end
                end

                S_READ_Y_NEW: begin
                    // Capture y_new[rd_ch] from current lag read
                    y_new[rd_ch] <= cb_rd_data;

                    if (rd_ch < 2'd3) begin
                        rd_ch <= rd_ch + 1;
                    end else begin
                        rd_ch <= '0;
                        state <= S_READ_X_OLD;
                    end
                end

                S_READ_X_OLD: begin
                    x_old[rd_ch] <= cb_rd_data;

                    if (rd_ch < 2'd3) begin
                        rd_ch <= rd_ch + 1;
                    end else begin
                        rd_ch <= '0;
                        state <= S_READ_Y_OLD;
                    end
                end

                S_READ_Y_OLD: begin
                    y_old[rd_ch] <= cb_rd_data;

                    if (rd_ch < 2'd3) begin
                        rd_ch <= rd_ch + 1;
                    end else begin
                        state <= S_COMPUTE;
                    end
                end

                S_COMPUTE: begin
                    for (int i = 0; i < N_CORR; i++) begin
                        if (full_flags[i]) begin
                            sum_x[i]  <= sum_x[i]  + 32'(new_sample_r) - 32'(x_old[i]);
                            sum_y[i]  <= sum_y[i]  + 32'(y_new[i]) - 32'(y_old[i]);
                            sum_xy[i] <= sum_xy[i] + 48'(32'(new_sample_r) * 32'(y_new[i])) - 48'(32'(x_old[i]) * 32'(y_old[i]));
                            sum_x2[i] <= sum_x2[i] + 48'(32'(new_sample_r) * 32'(new_sample_r)) - 48'(32'(x_old[i]) * 32'(x_old[i]));
                            sum_y2[i] <= sum_y2[i] + 48'(32'(y_new[i]) * 32'(y_new[i])) - 48'(32'(y_old[i]) * 32'(y_old[i]));
                        end else begin
                            sum_x[i]  <= sum_x[i]  + 32'(new_sample_r);
                            sum_y[i]  <= sum_y[i]  + 32'(y_new[i]);
                            sum_xy[i] <= sum_xy[i] + 48'(32'(new_sample_r) * 32'(y_new[i]));
                            sum_x2[i] <= sum_x2[i] + 48'(32'(new_sample_r) * 32'(new_sample_r));
                            sum_y2[i] <= sum_y2[i] + 48'(32'(y_new[i]) * 32'(y_new[i]));
                        end
                    end
                    state <= S_OUTPUT;
                end

                S_OUTPUT: begin
                    for (int i = 0; i < N_CORR; i++)
                        autocorrs[i] <= corr_comb[i];
                    out_valid <= 1'b1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

    // ── Lag address generation ───────────────────────────────────────────
    always_comb begin
        cb_rd_lag = '0;
        case (state)
            S_READ_Y_NEW: cb_rd_lag = ADDR_W'(LAGS[rd_ch]);
            S_READ_X_OLD: cb_rd_lag = ADDR_W'(WINDOWS[rd_ch]);
            S_READ_Y_OLD: cb_rd_lag = ADDR_W'(WINDOWS[rd_ch] + LAGS[rd_ch]);
            default:       cb_rd_lag = '0;
        endcase
    end

endmodule
