// ============================================================================
// aug_feature_top.sv — 42-Feature Aggregator (Phase 3 Top-Level)
// ============================================================================
// Instantiates all feature extraction engines and aggregates 42 INT16
// features into a flat vector for the neural trunk and tree ensemble.
//
// Feature ordering (matches Python AugFeatureBuilder.build()):
//   [0:4]   last_vals     — 5× raw recent values (oldest→newest)
//   [5:8]   lag_deltas    — 4× [Δ1, Δ5, Δ15, Δ30]
//   [9:17]  rolling_means — 9× windows [5,10,15,30,60,180,360,720,1440]
//   [18:21] rolling_stds  — 4× windows [15,60,360,1440]
//   [22:25] power_stats   — 4× [avg_hr, avg_day, avg_week, avg_month]
//   [26:31] cyclic_time   — 6× [sin_h, cos_h, sin_dow, cos_dow, sin_m, cos_m]
//   [32:35] autocorr      — 4× [(5,30), (15,60), (30,60), (60,120)]
//   [36:38] ranges        — 3× max-min over [30, 360, 1440]
//   [39:41] emas          — 3× α=[0.1, 0.3, 0.7]
//
// Interface:
//   Input:  new power sample (INT16 Q8.7) + timestamp fields + valid
//   Output: 42-element INT16 vector + done
//
// The circular buffer is internal. Multiple sub-engines share it via
// a time-multiplexed lag-read arbiter.
// ============================================================================

module aug_feature_top #(
    parameter int WIDTH     = 16,
    parameter int FRAC_BITS = 7,
    parameter int BUF_DEPTH = 1440,
    parameter int N_FEATS   = 42
)(
    input  logic                        clk,
    input  logic                        rst_n,

    // New power sample
    input  logic signed [WIDTH-1:0]     sample,
    input  logic                        sample_valid,

    // Timestamp fields (for cyclic time)
    input  logic [4:0]                  hour,
    input  logic [5:0]                  minute,
    input  logic [2:0]                  day_of_week,
    input  logic [3:0]                  month,

    // 42-feature output vector
    output logic signed [WIDTH-1:0]     features [N_FEATS],
    output logic                        feat_valid
);

    localparam int ADDR_W = $clog2(BUF_DEPTH);

    // ══════════════════════════════════════════════════════════════════════
    // Circular Buffer (shared storage)
    // ══════════════════════════════════════════════════════════════════════
    logic [$clog2(BUF_DEPTH)-1:0]    cb_rd_lag;
    logic signed [WIDTH-1:0]          cb_rd_data;
    logic [$clog2(BUF_DEPTH):0]       cb_count;

    circ_buffer #(
        .DEPTH(BUF_DEPTH),
        .WIDTH(WIDTH)
    ) u_circ_buf (
        .clk(clk),
        .rst_n(rst_n),
        .wr_data(sample),
        .wr_en(sample_valid),
        .rd_lag(cb_rd_lag),
        .rd_data(cb_rd_data),
        .count(cb_count)
    );

    // ══════════════════════════════════════════════════════════════════════
    // Lag-Read Arbiter
    // ══════════════════════════════════════════════════════════════════════
    // Multiple engines need lag reads. We round-robin between them.
    // Each engine has its own lag request; the arbiter selects one per cycle.

    // Engine lag request/grant signals
    logic [ADDR_W-1:0] lag_req_lvd, lag_req_stats, lag_req_range;
    logic [ADDR_W-1:0] lag_req_autocorr, lag_req_pstats;

    // ── Phase sequencing ─────────────────────────────────────────────────
    // Since engines run as FSMs triggered by sample_valid, and they all
    // need the shared circ_buffer read port, we sequence them:
    //
    // Phase 0: Write sample to circ_buffer (automatic via wr_en)
    // Phase 1: last_vals_and_deltas (needs ~10 cycles)
    // Phase 2: rolling_stats (needs ~12 cycles)
    // Phase 3: rolling_range (needs variable cycles, up to DEPTH for rescan)
    // Phase 4: autocorr_engine (needs ~16 cycles)
    // Phase 5: power_stats (needs ~4 cycles)
    // Parallel: ema_engine (no lag reads needed)
    // Parallel: cyclic_time (no lag reads needed)
    //
    // Simple approach: stagger sample_valid pulses using a sequencer FSM.

    typedef enum logic [3:0] {
        SEQ_IDLE,
        SEQ_WRITE,         // 1 cycle: sample written to circ_buf
        SEQ_LAST_VALS,     // start last_vals_and_deltas
        SEQ_WAIT_LVD,
        SEQ_ROLLING_STATS,
        SEQ_WAIT_RSTATS,
        SEQ_ROLLING_RANGE,
        SEQ_WAIT_RRANGE,
        SEQ_AUTOCORR,
        SEQ_WAIT_ACORR,
        SEQ_POWER_STATS,
        SEQ_WAIT_PSTATS,
        SEQ_COLLECT
    } seq_t;

    seq_t seq_state;

    // Trigger pulses for each engine
    logic trig_lvd, trig_rstats, trig_rrange, trig_autocorr, trig_pstats;

    // Done signals from engines
    logic done_lvd, done_rstats, done_rrange, done_autocorr, done_pstats;
    logic done_ema, done_cyclic;

    // Registered sample for delayed feeding
    logic signed [WIDTH-1:0] sample_r;
    logic [4:0]  hour_r;
    logic [5:0]  minute_r;
    logic [2:0]  dow_r;
    logic [3:0]  month_r;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            seq_state  <= SEQ_IDLE;
            feat_valid <= 1'b0;
            trig_lvd     <= 1'b0;
            trig_rstats  <= 1'b0;
            trig_rrange  <= 1'b0;
            trig_autocorr <= 1'b0;
            trig_pstats  <= 1'b0;
            sample_r   <= '0;
            hour_r     <= '0;
            minute_r   <= '0;
            dow_r      <= '0;
            month_r    <= '0;
        end else begin
            feat_valid    <= 1'b0;
            trig_lvd      <= 1'b0;
            trig_rstats   <= 1'b0;
            trig_rrange   <= 1'b0;
            trig_autocorr <= 1'b0;
            trig_pstats   <= 1'b0;

            case (seq_state)
                SEQ_IDLE: begin
                    if (sample_valid) begin
                        sample_r <= sample;
                        hour_r   <= hour;
                        minute_r <= minute;
                        dow_r    <= day_of_week;
                        month_r  <= month;
                        seq_state <= SEQ_WRITE;
                    end
                end

                SEQ_WRITE: begin
                    // circ_buffer write happened on sample_valid, wait 1 cycle
                    seq_state <= SEQ_LAST_VALS;
                end

                SEQ_LAST_VALS: begin
                    trig_lvd  <= 1'b1;
                    seq_state <= SEQ_WAIT_LVD;
                end

                SEQ_WAIT_LVD: begin
                    if (done_lvd)
                        seq_state <= SEQ_ROLLING_STATS;
                end

                SEQ_ROLLING_STATS: begin
                    trig_rstats <= 1'b1;
                    seq_state   <= SEQ_WAIT_RSTATS;
                end

                SEQ_WAIT_RSTATS: begin
                    if (done_rstats)
                        seq_state <= SEQ_ROLLING_RANGE;
                end

                SEQ_ROLLING_RANGE: begin
                    trig_rrange <= 1'b1;
                    seq_state   <= SEQ_WAIT_RRANGE;
                end

                SEQ_WAIT_RRANGE: begin
                    if (done_rrange)
                        seq_state <= SEQ_AUTOCORR;
                end

                SEQ_AUTOCORR: begin
                    trig_autocorr <= 1'b1;
                    seq_state     <= SEQ_WAIT_ACORR;
                end

                SEQ_WAIT_ACORR: begin
                    if (done_autocorr)
                        seq_state <= SEQ_POWER_STATS;
                end

                SEQ_POWER_STATS: begin
                    trig_pstats <= 1'b1;
                    seq_state   <= SEQ_WAIT_PSTATS;
                end

                SEQ_WAIT_PSTATS: begin
                    if (done_pstats)
                        seq_state <= SEQ_COLLECT;
                end

                SEQ_COLLECT: begin
                    feat_valid <= 1'b1;
                    seq_state  <= SEQ_IDLE;
                end

                default: seq_state <= SEQ_IDLE;
            endcase
        end
    end

    // ══════════════════════════════════════════════════════════════════════
    // Lag-Read Mux
    // ══════════════════════════════════════════════════════════════════════
    // Route the active engine's lag request to the circ_buffer
    always_comb begin
        case (seq_state)
            SEQ_LAST_VALS, SEQ_WAIT_LVD:
                cb_rd_lag = lag_req_lvd;
            SEQ_ROLLING_STATS, SEQ_WAIT_RSTATS:
                cb_rd_lag = lag_req_stats;
            SEQ_ROLLING_RANGE, SEQ_WAIT_RRANGE:
                cb_rd_lag = lag_req_range;
            SEQ_AUTOCORR, SEQ_WAIT_ACORR:
                cb_rd_lag = lag_req_autocorr;
            SEQ_POWER_STATS, SEQ_WAIT_PSTATS:
                cb_rd_lag = lag_req_pstats;
            default:
                cb_rd_lag = '0;
        endcase
    end

    // ══════════════════════════════════════════════════════════════════════
    // Sub-Engine Instantiation
    // ══════════════════════════════════════════════════════════════════════

    // ── Last Values and Deltas (5 + 4 = 9 features) ─────────────────────
    logic signed [WIDTH-1:0] lvd_last_vals [5];
    logic signed [WIDTH-1:0] lvd_lag_deltas [4];

    last_vals_and_deltas #(
        .WIDTH(WIDTH),
        .BUF_DEPTH(BUF_DEPTH)
    ) u_lvd (
        .clk(clk),
        .rst_n(rst_n),
        .sample(sample_r),
        .sample_valid(trig_lvd),
        .cb_rd_lag(lag_req_lvd),
        .cb_rd_data(cb_rd_data),
        .cb_count(cb_count),
        .last_vals(lvd_last_vals),
        .lag_deltas(lvd_lag_deltas),
        .out_valid(done_lvd)
    );

    // ── Rolling Stats (9 means + 4 stds = 13 features) ──────────────────
    logic signed [WIDTH-1:0] rs_means [9];
    logic signed [WIDTH-1:0] rs_stds [4];

    rolling_stats #(
        .WIDTH(WIDTH),
        .FRAC_BITS(FRAC_BITS),
        .BUF_DEPTH(BUF_DEPTH)
    ) u_rstats (
        .clk(clk),
        .rst_n(rst_n),
        .sample(sample_r),
        .sample_valid(trig_rstats),
        .cb_rd_lag(lag_req_stats),
        .cb_rd_data(cb_rd_data),
        .cb_count(cb_count),
        .means(rs_means),
        .stds(rs_stds),
        .out_valid(done_rstats)
    );

    // ── Rolling Range (3 features) ───────────────────────────────────────
    logic signed [WIDTH-1:0] rr_ranges [3];

    rolling_range #(
        .WIDTH(WIDTH),
        .BUF_DEPTH(BUF_DEPTH)
    ) u_rrange (
        .clk(clk),
        .rst_n(rst_n),
        .sample(sample_r),
        .sample_valid(trig_rrange),
        .cb_rd_lag(lag_req_range),
        .cb_rd_data(cb_rd_data),
        .cb_count(cb_count),
        .ranges(rr_ranges),
        .out_valid(done_rrange)
    );

    // ── Autocorrelation (4 features) ─────────────────────────────────────
    logic signed [WIDTH-1:0] ac_autocorrs [4];

    autocorr_engine #(
        .WIDTH(WIDTH),
        .FRAC_BITS(FRAC_BITS),
        .BUF_DEPTH(BUF_DEPTH)
    ) u_autocorr (
        .clk(clk),
        .rst_n(rst_n),
        .sample(sample_r),
        .sample_valid(trig_autocorr),
        .cb_rd_lag(lag_req_autocorr),
        .cb_rd_data(cb_rd_data),
        .cb_count(cb_count),
        .autocorrs(ac_autocorrs),
        .out_valid(done_autocorr)
    );

    // ── Power Stats (4 features) ─────────────────────────────────────────
    logic signed [WIDTH-1:0] ps_stats [4];

    power_stats #(
        .WIDTH(WIDTH),
        .FRAC_BITS(FRAC_BITS),
        .BUF_DEPTH(BUF_DEPTH)
    ) u_pstats (
        .clk(clk),
        .rst_n(rst_n),
        .sample(sample_r),
        .sample_valid(trig_pstats),
        .cb_rd_lag(lag_req_pstats),
        .cb_rd_data(cb_rd_data),
        .cb_count(cb_count),
        .stats(ps_stats),
        .out_valid(done_pstats)
    );

    // ── EMA Engine (3 features) — no lag reads, runs in parallel ─────────
    logic signed [WIDTH-1:0] ema_outs [3];

    ema_engine #(
        .WIDTH(WIDTH),
        .FRAC_BITS(FRAC_BITS)
    ) u_ema (
        .clk(clk),
        .rst_n(rst_n),
        .sample(sample),
        .sample_valid(sample_valid),  // fires immediately, no sequencing needed
        .ema_out(ema_outs),
        .out_valid(done_ema)
    );

    // ── Cyclic Time (6 features) — no lag reads, runs in parallel ────────
    logic signed [WIDTH-1:0] ct_feats [6];

    cyclic_time #(
        .WIDTH(WIDTH),
        .FRAC_BITS(FRAC_BITS)
    ) u_cyclic (
        .clk(clk),
        .rst_n(rst_n),
        .hour(hour),
        .minute(minute),
        .day_of_week(day_of_week),
        .month(month),
        .time_valid(sample_valid),  // fires immediately
        .time_feats(ct_feats),
        .out_valid(done_cyclic)
    );

    // ══════════════════════════════════════════════════════════════════════
    // Feature Vector Assembly
    // ══════════════════════════════════════════════════════════════════════
    // Latch outputs from each engine into the flat feature vector.
    // Updated whenever SEQ_COLLECT fires.

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < N_FEATS; i++)
                features[i] <= '0;
        end else if (seq_state == SEQ_COLLECT) begin
            // [0:4] last_vals
            for (int i = 0; i < 5; i++)
                features[i] <= lvd_last_vals[i];

            // [5:8] lag_deltas
            for (int i = 0; i < 4; i++)
                features[5 + i] <= lvd_lag_deltas[i];

            // [9:17] rolling_means
            for (int i = 0; i < 9; i++)
                features[9 + i] <= rs_means[i];

            // [18:21] rolling_stds
            for (int i = 0; i < 4; i++)
                features[18 + i] <= rs_stds[i];

            // [22:25] power_stats
            for (int i = 0; i < 4; i++)
                features[22 + i] <= ps_stats[i];

            // [26:31] cyclic_time
            for (int i = 0; i < 6; i++)
                features[26 + i] <= ct_feats[i];

            // [32:35] autocorrelations
            for (int i = 0; i < 4; i++)
                features[32 + i] <= ac_autocorrs[i];

            // [36:38] rolling ranges
            for (int i = 0; i < 3; i++)
                features[36 + i] <= rr_ranges[i];

            // [39:41] EMAs
            for (int i = 0; i < 3; i++)
                features[39 + i] <= ema_outs[i];
        end
    end

endmodule
