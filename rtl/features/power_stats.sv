// ============================================================================
// power_stats.sv — Long-Range Rolling Power Averages (INT16 Fixed-Point)
// ============================================================================
// Computes 4 causal rolling averages over the full history:
//   avg_past_hour  : window = 60 min
//   avg_past_day   : window = 1,440 min (24h)
//   avg_past_week  : window = 10,080 min (7d)
//   avg_past_month : window = 43,200 min (30d)
//
// Design:
//   For extremely long windows (week/month), we cannot store all samples
//   in BRAM. Instead, we use a hierarchical approach:
//     - hour & day windows: incremental sum with circ_buffer eviction
//     - week & month: EMA approximation with appropriate decay
//
//   For week: α_week ≈ 1/10080 → use EMA with α = 2/(N+1)
//   For month: α_month ≈ 1/43200 → use EMA with α = 2/(N+1)
//
// The hour and day averages reuse the rolling_stats mean output (windows 60
// and 1440 respectively). But to keep power_stats self-contained for the
// aggregator, we maintain our own accumulators.
//
// All values in INT16 Q8.7.
// Latency: 1 cycle (registered output).
// ============================================================================

module power_stats #(
    parameter int WIDTH     = 16,
    parameter int FRAC_BITS = 7,
    parameter int BUF_DEPTH = 1440
)(
    input  logic                        clk,
    input  logic                        rst_n,

    input  logic signed [WIDTH-1:0]     sample,
    input  logic                        sample_valid,

    // Circular buffer read interface (for hour/day eviction)
    output logic [$clog2(BUF_DEPTH)-1:0] cb_rd_lag,
    input  logic signed [WIDTH-1:0]      cb_rd_data,
    input  logic [$clog2(BUF_DEPTH):0]   cb_count,

    // 4 power stats outputs
    output logic signed [WIDTH-1:0]     stats [4],
    output logic                        out_valid
);

    localparam int ADDR_W = $clog2(BUF_DEPTH);
    localparam int ONE    = 1 << FRAC_BITS;

    // Exact windows (incremental sum via circ_buffer)
    localparam int WIN_HOUR = 60;
    localparam int WIN_DAY  = 1440;

    // EMA approximation for long windows
    // α ≈ 2/(N+1) in Q0.FRAC_BITS
    // Week:  2/10081 ≈ 0.000198 → alpha_fp ≈ 0 (too small for Q0.7)
    // We use a longer FRAC extension. For week/month, use Q0.16:
    //   Week:  2/10081 * 65536 ≈ 13
    //   Month: 2/43201 * 65536 ≈ 3
    localparam int LONG_FRAC = 16;
    localparam int LONG_ONE  = 1 << LONG_FRAC;
    localparam int ALPHA_WEEK  = 13;   // ≈ 2/10081 * 65536
    localparam int ALPHA_MONTH = 3;    // ≈ 2/43201 * 65536

    // ── Incremental sums for hour and day ────────────────────────────────
    logic signed [31:0] sum_hour;
    logic signed [31:0] sum_day;

    // ── EMA registers for week and month ─────────────────────────────────
    // Stored in Q8.7 but EMA arithmetic uses wider intermediate
    logic signed [WIDTH-1:0] ema_week;
    logic signed [WIDTH-1:0] ema_month;
    logic first_sample;

    // ── FSM for reading evicted samples ──────────────────────────────────
    typedef enum logic [1:0] {
        S_IDLE,
        S_READ_HOUR,
        S_READ_DAY,
        S_OUTPUT
    } state_t;

    state_t state;
    logic signed [WIDTH-1:0] evicted_hour;
    logic signed [WIDTH-1:0] evicted_day;
    logic signed [WIDTH-1:0] new_sample_r;

    // Combinational EMA for week/month
    logic signed [31:0] ema_week_comb;
    logic signed [31:0] ema_month_comb;

    /* verilator lint_off LATCH */
    always_comb begin
        automatic logic signed [31:0] w_new, w_old;
        automatic logic signed [31:0] m_new, m_old;
        w_new = 32'(ALPHA_WEEK) * 32'(new_sample_r);
        w_old = 32'(LONG_ONE - ALPHA_WEEK) * 32'(ema_week);
        ema_week_comb = (w_new + w_old) >>> LONG_FRAC;

        m_new = 32'(ALPHA_MONTH) * 32'(new_sample_r);
        m_old = 32'(LONG_ONE - ALPHA_MONTH) * 32'(ema_month);
        ema_month_comb = (m_new + m_old) >>> LONG_FRAC;
    end
    /* verilator lint_on LATCH */

    // Saturation
    function automatic logic signed [WIDTH-1:0] sat16(input logic signed [31:0] v);
        if (v > 32'sd32767)       return 16'sd32767;
        else if (v < -32'sd32768) return -16'sd32768;
        else                      return WIDTH'(v);
    endfunction

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= S_IDLE;
            out_valid    <= 1'b0;
            first_sample <= 1'b1;
            sum_hour     <= '0;
            sum_day      <= '0;
            ema_week     <= '0;
            ema_month    <= '0;
            new_sample_r <= '0;
            evicted_hour <= '0;
            evicted_day  <= '0;
            for (int i = 0; i < 4; i++)
                stats[i] <= '0;
        end else begin
            out_valid <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (sample_valid) begin
                        new_sample_r <= sample;
                        state <= S_READ_HOUR;
                    end
                end

                S_READ_HOUR: begin
                    // Will request lag=60 this cycle, capture next cycle
                    state <= S_READ_DAY;
                end

                S_READ_DAY: begin
                    evicted_hour <= cb_rd_data;
                    // Will request lag=1440 this cycle, capture next cycle
                    state <= S_OUTPUT;
                end

                S_OUTPUT: begin
                    evicted_day <= cb_rd_data;

                    // ── Hour average (incremental) ───────────────────────
                    if (cb_count >= (ADDR_W+1)'(WIN_HOUR)) begin
                        sum_hour <= sum_hour + 32'(new_sample_r) - 32'(evicted_hour);
                        stats[0] <= sat16(
                            (sum_hour + 32'(new_sample_r) - 32'(evicted_hour))
                            / 32'sd60
                        );
                    end else begin
                        sum_hour <= sum_hour + 32'(new_sample_r);
                        if (cb_count > 0)
                            stats[0] <= sat16(
                                (sum_hour + 32'(new_sample_r))
                                / 32'(signed'({1'b0, cb_count}))
                            );
                        else
                            stats[0] <= new_sample_r;
                    end

                    // ── Day average (incremental) ────────────────────────
                    if (cb_count >= (ADDR_W+1)'(WIN_DAY)) begin
                        sum_day <= sum_day + 32'(new_sample_r) - 32'(cb_rd_data);
                        stats[1] <= sat16(
                            (sum_day + 32'(new_sample_r) - 32'(cb_rd_data))
                            / 32'sd1440
                        );
                    end else begin
                        sum_day <= sum_day + 32'(new_sample_r);
                        if (cb_count > 0)
                            stats[1] <= sat16(
                                (sum_day + 32'(new_sample_r))
                                / 32'(signed'({1'b0, cb_count}))
                            );
                        else
                            stats[1] <= new_sample_r;
                    end

                    // ── Week average (EMA approximation) ─────────────────
                    if (first_sample) begin
                        ema_week  <= new_sample_r;
                        ema_month <= new_sample_r;
                    end else begin
                        ema_week  <= sat16(ema_week_comb);
                        ema_month <= sat16(ema_month_comb);
                    end
                    stats[2] <= first_sample ? new_sample_r : ema_week;
                    stats[3] <= first_sample ? new_sample_r : ema_month;

                    first_sample <= 1'b0;
                    out_valid    <= 1'b1;
                    state        <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

    // ── Lag address generation ───────────────────────────────────────────
    always_comb begin
        cb_rd_lag = '0;
        case (state)
            S_READ_HOUR: cb_rd_lag = ADDR_W'(WIN_HOUR);
            S_READ_DAY:  cb_rd_lag = ADDR_W'(WIN_DAY);
            default:      cb_rd_lag = '0;
        endcase
    end

endmodule
