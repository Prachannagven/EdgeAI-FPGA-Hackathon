// ============================================================================
// aug_feature_compute.sv — On-chip augmented feature computation
// ============================================================================
// Replaces PS feature pre-computation.  PS sends normalised INT16 samples
// one at a time.  This module:
//
//   1. Accumulates up to T_LEN=64 samples in a circular buffer.
//   2. On trigger:
//      a) Sets calendar/delta features instantly              (0 cyc)
//      b) Captures/latches lag features                       (1 cyc)
//      c) Scans the buffer → sum, sum_sq, min, max          (128 cyc)
//      d) Computes mean, var → features 16-20                 (4 cyc)
//      e) Computes std = isqrt(var) → feature 18              (16 cyc)
//      f) Streams 64 buffer samples to TCN  (oldest→newest)   (64 cyc)
//   3. Features stable well before pool_valid (~258 K cycles later).
//
// Replaces input_shift_reg — handles both the sliding window buffer
// AND the stream output for the TCN backbone.
//
// Total latency ≈ 213 cycles.
// ============================================================================

module aug_feature_compute #(
    parameter int T_LEN    = 64,
    parameter int AUG_DIM  = 24,
    parameter int IN_FRAC  = 12,   // sample Q-format
    parameter int AUG_FRAC = 11    // output feature Q-format
)(
    input  logic clk,
    input  logic rst_n,

    // ── Push interface (normalised INT16 from PS via AXI) ────────────
    input  logic                    push_valid,
    input  logic signed [15:0]      push_data,

    // ── Timestamp fields from AXI registers ──────────────────────────
    input  logic [7:0]              ts_month,    // 1-12
    input  logic [7:0]              ts_day,      // 1-31
    input  logic [7:0]              ts_hour,     // 0-23
    input  logic [7:0]              ts_minute,   // 0-59
    input  logic [7:0]              ts_dow,      // 0-6 (Mon=0)
    input  logic [7:0]              ts_week,     // 1-52

    // ── Trigger / status ─────────────────────────────────────────────
    input  logic                    trigger,
    input  logic                    clear_buffer,
    output logic                    busy,
    output logic                    done,        // 1-cycle pulse

    // ── Computed augmented features (Q11, 24 entries) ────────────────
    output logic signed [15:0]      aug_data [AUG_DIM],

    // ── TCN stream  (64 pulses, oldest→newest) ──────────────────────
    output logic                    x_valid,
    output logic signed [15:0]      x_data,

    // ── Buffer fill status ───────────────────────────────────────────
    output logic [6:0]              fill_count
);

    // ═══════════════════════════════════════════════════════════════════
    // Sin / Cos LUTs  (all Q11 = round(float * 2048))
    // ═══════════════════════════════════════════════════════════════════
    localparam int signed LUT_MONTH_SIN [12] = '{
         1024,  1774,  2048,  1774,  1024,     0,
        -1024, -1774, -2048, -1774, -1024,     0};
    localparam int signed LUT_MONTH_COS [12] = '{
         1774,  1024,     0, -1024, -1774, -2048,
        -1774, -1024,     0,  1024,  1774,  2048};

    localparam int signed LUT_WEEK_SIN [52] = '{
         247,  490,  726,  952, 1163, 1358, 1533, 1685,
        1813, 1915, 1988, 2033, 2048, 2033, 1988, 1915,
        1813, 1685, 1533, 1358, 1163,  952,  726,  490,
         247,    0, -247, -490, -726, -952,-1163,-1358,
       -1533,-1685,-1813,-1915,-1988,-2033,-2048,-2033,
       -1988,-1915,-1813,-1685,-1533,-1358,-1163, -952,
        -726, -490, -247,    0};
    localparam int signed LUT_WEEK_COS [52] = '{
        2033, 1988, 1915, 1813, 1685, 1533, 1358, 1163,
         952,  726,  490,  247,    0, -247, -490, -726,
        -952,-1163,-1358,-1533,-1685,-1813,-1915,-1988,
       -2033,-2048,-2033,-1988,-1915,-1813,-1685,-1533,
       -1358,-1163, -952, -726, -490, -247,    0,  247,
         490,  726,  952, 1163, 1358, 1533, 1685, 1813,
        1915, 1988, 2033, 2048};

    localparam int signed LUT_DOW_SIN [7] = '{
            0,  1601,  1997,   889, -889, -1997, -1601};
    localparam int signed LUT_DOW_COS [7] = '{
         2048,  1277,  -456, -1845,-1845,  -456,  1277};

    localparam int signed LUT_HOUR_SIN [24] = '{
            0,   530,  1024,  1448,  1774,  1978,
         2048,  1978,  1774,  1448,  1024,   530,
            0,  -530, -1024, -1448, -1774, -1978,
        -2048, -1978, -1774, -1448, -1024,  -530};
    localparam int signed LUT_HOUR_COS [24] = '{
         2048,  1978,  1774,  1448,  1024,   530,
            0,  -530, -1024, -1448, -1774, -1978,
        -2048, -1978, -1774, -1448, -1024,  -530,
            0,   530,  1024,  1448,  1774,  1978};

    localparam int signed LUT_MIN_SIN [60] = '{
            0,   214,   426,   633,   833,  1024,  1204,  1370,
         1522,  1657,  1774,  1871,  1948,  2003,  2037,  2048,
         2037,  2003,  1948,  1871,  1774,  1657,  1522,  1370,
         1204,  1024,   833,   633,   426,   214,     0,  -214,
         -426,  -633,  -833, -1024, -1204, -1370, -1522, -1657,
        -1774, -1871, -1948, -2003, -2037, -2048, -2037, -2003,
        -1948, -1871, -1774, -1657, -1522, -1370, -1204, -1024,
         -833,  -633,  -426,  -214};
    localparam int signed LUT_MIN_COS [60] = '{
         2048,  2037,  2003,  1948,  1871,  1774,  1657,  1522,
         1370,  1204,  1024,   833,   633,   426,   214,     0,
         -214,  -426,  -633,  -833, -1024, -1204, -1370, -1522,
        -1657, -1774, -1871, -1948, -2003, -2037, -2048, -2037,
        -2003, -1948, -1871, -1774, -1657, -1522, -1370, -1204,
        -1024,  -833,  -633,  -426,  -214,     0,   214,   426,
          633,   833,  1024,  1204,  1370,  1522,  1657,  1774,
         1871,  1948,  2003,  2037};

    localparam int signed LUT_DAY_SIN [31] = '{
          412,   808,  1170,  1484,  1738,  1921,  2024,  2045,
         1983,  1839,  1620,  1334,   994,   613,   207,  -207,
         -613,  -994, -1334, -1620, -1839, -1983, -2045, -2024,
        -1921, -1738, -1484, -1170,  -808,  -412,     0};
    localparam int signed LUT_DAY_COS [31] = '{
         2006,  1882,  1681,  1411,  1083,   711,   310,  -104,
         -513,  -902, -1254, -1554, -1791, -1954, -2037, -2037,
        -1954, -1791, -1554, -1254,  -902,  -513,  -104,   310,
          711,  1083,  1411,  1681,  1882,  2006,  2048};

    // ═══════════════════════════════════════════════════════════════════
    // Constants
    // ═══════════════════════════════════════════════════════════════════
    localparam int T_W     = $clog2(T_LEN);          // 6
    localparam int Q_SHIFT = IN_FRAC - AUG_FRAC;     // 1

    // ═══════════════════════════════════════════════════════════════════
    // Internal circular buffer  (distributed RAM — combinational reads)
    // ═══════════════════════════════════════════════════════════════════
    (* ram_style = "distributed" *)
    logic signed [15:0] win_buf [T_LEN];
    logic [T_W-1:0]     head;          // next write position
    logic [6:0]         cnt;           // valid sample count

    // ═══════════════════════════════════════════════════════════════════
    // Delta tracking  (updated on each push)
    // ═══════════════════════════════════════════════════════════════════
    logic signed [15:0] p_last;        // sample[t]
    logic signed [31:0] delta_last;    // delta[t]   = s[t] - s[t-1]
    logic signed [31:0] delta_prev;    // delta[t-1]
    logic signed [31:0] delta_pp;      // delta[t-2]

    // ═══════════════════════════════════════════════════════════════════
    // Scan accumulators
    // ═══════════════════════════════════════════════════════════════════
    logic signed [31:0] acc_sum;
    logic signed [63:0] acc_sum_sq;
    logic signed [15:0] cur_min, cur_max;

    // ═══════════════════════════════════════════════════════════════════
    // Computed intermediates
    // ═══════════════════════════════════════════════════════════════════
    logic signed [31:0] mean_q;
    logic signed [63:0] ex2_q;
    logic signed [63:0] mean_sq_q;
    logic signed [63:0] var_q;
    logic [31:0] var_u32;       // var_q24 clamped unsigned
    logic signed [15:0] scan_sample_q;
    logic signed [15:0] lag2_q, lag6_q, lag11_q;
    logic signed [15:0] lag_sign_q;

    // ═══════════════════════════════════════════════════════════════════
    // FSM
    // ═══════════════════════════════════════════════════════════════════
    typedef enum logic [3:0] {
        S_IDLE,
        S_LAG_LATCH,
        S_SCAN_READ,
        S_SCAN_ACCUM,
        S_CALC_PREP,
        S_CALC_SQUARE,
        S_CALC_VAR,
        S_CALC_LATCH,
        S_SQRT,
        S_SQRT_DONE,
        S_STREAM,
        S_DONE
    } state_t;
    state_t state;

    logic [6:0]         counter;       // shared count for scan / stream
    logic [T_W-1:0]     ptr;           // shared buffer pointer
    logic [4:0]         iter;          // sqrt iteration 15→0

    // Sqrt registers
    logic [31:0] sqrt_rem;
    logic [15:0] sqrt_root;

    assign busy       = (state != S_IDLE);
    assign fill_count = cnt;

    // ─── Clamp to INT16 ──────────────────────────────────────────────
    function automatic logic signed [15:0] clamp16(input logic signed [31:0] v);
        if (v > 32767)  return 16'sh7FFF;
        if (v < -32768) return -16'sh8000;
        return v[15:0];
    endfunction

    // ═══════════════════════════════════════════════════════════════════
    // Push logic — store sample, advance head, update deltas
    // ═══════════════════════════════════════════════════════════════════
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            head       <= '0;
            cnt        <= '0;
            p_last     <= '0;
            delta_last <= '0;
            delta_prev <= '0;
            delta_pp   <= '0;
        end else if (clear_buffer && state == S_IDLE) begin
            head       <= '0;
            cnt        <= '0;
            p_last     <= '0;
            delta_last <= '0;
            delta_prev <= '0;
            delta_pp   <= '0;
        end else if (push_valid && state == S_IDLE) begin
            win_buf[head] <= push_data;
            head <= (head == T_W'(T_LEN - 1)) ? T_W'(0) : head + T_W'(1);
            if (cnt < 7'(T_LEN)) cnt <= cnt + 7'd1;

            // Delta tracking
            p_last     <= push_data;
            delta_pp   <= delta_prev;
            delta_prev <= delta_last;
            delta_last <= 32'(signed'(push_data)) - 32'(signed'(p_last));
        end
    end

    // ═══════════════════════════════════════════════════════════════════
    // Main FSM
    // ═══════════════════════════════════════════════════════════════════
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state      <= S_IDLE;
            done       <= 1'b0;
            x_valid    <= 1'b0;
            x_data     <= '0;
            acc_sum    <= '0;
            acc_sum_sq <= '0;
            cur_min    <= '0;
            cur_max    <= '0;
            mean_q     <= '0;
            ex2_q      <= '0;
            mean_sq_q  <= '0;
            var_q      <= '0;
            var_u32    <= '0;
            scan_sample_q <= '0;
            lag2_q     <= '0;
            lag6_q     <= '0;
            lag11_q    <= '0;
            lag_sign_q <= '0;
            counter    <= '0;
            ptr        <= '0;
            iter       <= '0;
            sqrt_rem   <= '0;
            sqrt_root  <= '0;
            for (int i = 0; i < AUG_DIM; i++) aug_data[i] <= '0;
        end else begin
            done    <= 1'b0;
            x_valid <= 1'b0;

            case (state)

            // ─────────────────────────────────────────────────────────
            // IDLE — set instant features on trigger, start scan
            // ─────────────────────────────────────────────────────────
            S_IDLE: begin
                if (trigger && cnt == 7'(T_LEN)) begin
                    // ── Calendar features (LUT lookup) ───────────────
                    aug_data[0]  <= 16'(signed'(LUT_MONTH_SIN[ts_month - 1]));
                    aug_data[1]  <= 16'(signed'(LUT_MONTH_COS[ts_month - 1]));
                    aug_data[2]  <= 16'(signed'(LUT_WEEK_SIN[ts_week  - 1]));
                    aug_data[3]  <= 16'(signed'(LUT_WEEK_COS[ts_week  - 1]));
                    aug_data[4]  <= 16'(signed'(LUT_DOW_SIN[ts_dow]));
                    aug_data[5]  <= 16'(signed'(LUT_DOW_COS[ts_dow]));
                    aug_data[6]  <= 16'(signed'(LUT_HOUR_SIN[ts_hour]));
                    aug_data[7]  <= 16'(signed'(LUT_HOUR_COS[ts_hour]));
                    aug_data[8]  <= 16'(signed'(LUT_MIN_SIN[ts_minute]));
                    aug_data[9]  <= 16'(signed'(LUT_MIN_COS[ts_minute]));
                    aug_data[10] <= 16'(signed'(LUT_DAY_SIN[ts_day   - 1]));
                    aug_data[11] <= 16'(signed'(LUT_DAY_COS[ts_day   - 1]));

                    // ── Binary features ──────────────────────────────
                    aug_data[12] <= (ts_dow >= 8'd5) ? 16'(1 <<< AUG_FRAC) : 16'd0;
                    aug_data[13] <= (ts_hour >= 8'd22 || ts_hour < 8'd6)
                                    ? 16'(1 <<< AUG_FRAC) : 16'd0;

                    // ── Delta features (Q12 → Q11) ───────────────────
                    aug_data[14] <= clamp16((delta_last + 32'sd1) >>> Q_SHIFT);
                    aug_data[15] <= clamp16(((delta_last - delta_pp) + 32'sd1) >>> Q_SHIFT);

                    // ── Capture lag samples onto a dedicated stage ──
                    lag2_q  <= win_buf[head - T_W'(2)];
                    lag6_q  <= win_buf[head - T_W'(6)];
                    lag11_q <= win_buf[head - T_W'(11)];
                    lag_sign_q <= (p_last > 0) ? 16'sd1 : (p_last < 0) ? -16'sd1 : 16'sd0;

                    // ── Init scan ────────────────────────────────────
                    acc_sum    <= '0;
                    acc_sum_sq <= '0;
                    cur_min    <= 16'sh7FFF;
                    cur_max    <= 16'sh8000;
                    scan_sample_q <= '0;
                    counter    <= '0;
                    ptr        <= head;   // oldest sample
                    state      <= S_LAG_LATCH;
                end
            end

            // ─────────────────────────────────────────────────────────
            // LAG_LATCH — write lag features from registered lag samples
            // ─────────────────────────────────────────────────────────
            S_LAG_LATCH: begin
                if (lag_sign_q > 0) begin
                    aug_data[21] <= clamp16((32'(signed'(lag2_q))  + 1) >>> Q_SHIFT);
                    aug_data[22] <= clamp16((32'(signed'(lag6_q))  + 1) >>> Q_SHIFT);
                    aug_data[23] <= clamp16((32'(signed'(lag11_q)) + 1) >>> Q_SHIFT);
                end else if (lag_sign_q < 0) begin
                    aug_data[21] <= clamp16((32'(signed'(-lag2_q))  + 1) >>> Q_SHIFT);
                    aug_data[22] <= clamp16((32'(signed'(-lag6_q))  + 1) >>> Q_SHIFT);
                    aug_data[23] <= clamp16((32'(signed'(-lag11_q)) + 1) >>> Q_SHIFT);
                end else begin
                    aug_data[21] <= 16'd0;
                    aug_data[22] <= 16'd0;
                    aug_data[23] <= 16'd0;
                end
                state <= S_SCAN_READ;
            end

            // ─────────────────────────────────────────────────────────
            // SCAN_READ — register the next sample from the circular buffer
            // ─────────────────────────────────────────────────────────
            S_SCAN_READ: begin
                scan_sample_q <= win_buf[ptr];
                ptr <= (ptr == T_W'(T_LEN - 1)) ? T_W'(0) : ptr + T_W'(1);
                state <= S_SCAN_ACCUM;
            end

            // ─────────────────────────────────────────────────────────
            // SCAN_ACCUM — accumulate the registered sample statistics
            // ─────────────────────────────────────────────────────────
            S_SCAN_ACCUM: begin
                begin
                    automatic logic signed [31:0] s32;
                    s32 = 32'(signed'(scan_sample_q));
                    acc_sum    <= acc_sum    + s32;
                    acc_sum_sq <= acc_sum_sq + (64'(signed'(s32)) * 64'(signed'(s32)));
                    if (scan_sample_q < cur_min) cur_min <= scan_sample_q;
                    if (scan_sample_q > cur_max) cur_max <= scan_sample_q;
                end
                if (counter == 7'(T_LEN - 1))
                    state <= S_CALC_PREP;
                else begin
                    counter <= counter + 7'd1;
                    state   <= S_SCAN_READ;
                end
            end

            // ─────────────────────────────────────────────────────────
            // CALC_PREP — register mean/ex2 and cheap feature outputs
            // ─────────────────────────────────────────────────────────
            S_CALC_PREP: begin
                mean_q <= (acc_sum + 32) >>> 6;              // mean in Q(IN_FRAC)
                ex2_q  <= acc_sum_sq >>> 6;                  // E[X²] in Q(2*IN_FRAC)

                // Cheap scalar outputs can be produced here.
                aug_data[19] <= clamp16((32'(signed'(cur_min)) + 1) >>> Q_SHIFT);
                aug_data[20] <= clamp16((32'(signed'(cur_max)) + 1) >>> Q_SHIFT);
                state        <= S_CALC_SQUARE;
            end

            // ─────────────────────────────────────────────────────────
            // CALC_SQUARE — isolate the mean square onto its own stage
            // ─────────────────────────────────────────────────────────
            S_CALC_SQUARE: begin
                mean_sq_q    <= 64'(signed'(mean_q)) * 64'(signed'(mean_q));
                aug_data[16] <= clamp16((mean_q + 1) >>> Q_SHIFT);
                state        <= S_CALC_VAR;
            end

            // ─────────────────────────────────────────────────────────
            // CALC_VAR — form/clamp variance on a dedicated stage
            // ─────────────────────────────────────────────────────────
            S_CALC_VAR: begin
                begin
                    automatic logic signed [63:0] v;
                    automatic logic [31:0]        vu;

                    v  = ex2_q - mean_sq_q;
                    vu = (v <= 0) ? 32'd0 :
                         (v > 64'hFFFF_FFFF) ? 32'hFFFF_FFFF : v[31:0];

                    var_q   <= v;
                    var_u32 <= vu;
                end
                state <= S_CALC_LATCH;
            end

            // ─────────────────────────────────────────────────────────
            // CALC_LATCH — commit feature output and start sqrt
            // ─────────────────────────────────────────────────────────
            S_CALC_LATCH: begin
                aug_data[17] <= clamp16(32'(signed'(var_u32)) >>> 13);

                // Init sqrt (16 iterations: bit 15 down to 0)
                sqrt_rem  <= '0;
                sqrt_root <= '0;
                iter      <= 5'd15;
                state     <= S_SQRT;
            end

            // ─────────────────────────────────────────────────────────
            // SQRT — bit-by-bit integer square root of var_u32
            //        Result in sqrt_root (units: Q12, since sqrt(Q24)=Q12)
            // ─────────────────────────────────────────────────────────
            S_SQRT: begin
                begin
                    automatic logic [31:0] new_rem;
                    automatic logic [31:0] cand;
                    new_rem = (sqrt_rem << 2)
                            | ((var_u32 >> {iter, 1'b0}) & 32'd3);
                    cand    = {14'd0, sqrt_root, 2'b01};
                    if (new_rem >= cand) begin
                        sqrt_rem  <= new_rem - cand;
                        sqrt_root <= {sqrt_root[14:0], 1'b1};
                    end else begin
                        sqrt_rem  <= new_rem;
                        sqrt_root <= {sqrt_root[14:0], 1'b0};
                    end
                end

                if (iter == 5'd0)
                    state <= S_SQRT_DONE;
                else
                    iter <= iter - 5'd1;
            end

            // ─────────────────────────────────────────────────────────
            // SQRT_DONE — capture updated sqrt_root after final NBA
            // ─────────────────────────────────────────────────────────
            S_SQRT_DONE: begin
                aug_data[18] <= clamp16(32'({1'b0, sqrt_root}) >>> Q_SHIFT);
                ptr     <= head;
                counter <= '0;
                state   <= S_STREAM;
            end

            // ─────────────────────────────────────────────────────────
            // STREAM — replay buffer samples (already normalised)
            // ─────────────────────────────────────────────────────────
            S_STREAM: begin
                x_valid <= 1'b1;
                x_data  <= win_buf[ptr];

                ptr <= (ptr == T_W'(T_LEN - 1)) ? T_W'(0) : ptr + T_W'(1);
                if (counter == 7'(T_LEN - 1))
                    state <= S_DONE;
                else
                    counter <= counter + 7'd1;
            end

            // ─────────────────────────────────────────────────────────
            // DONE — pulse done, return to idle
            // ─────────────────────────────────────────────────────────
            S_DONE: begin
                done  <= 1'b1;
                state <= S_IDLE;
            end

            default: state <= S_IDLE;

            endcase
        end
    end

endmodule
