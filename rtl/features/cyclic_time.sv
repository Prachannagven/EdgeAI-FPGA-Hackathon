// ============================================================================
// cyclic_time.sv — Cyclic Time Encoding (INT16 Fixed-Point)
// ============================================================================
// Produces 6 features: sin/cos of hour, day-of-week, and month.
//
//   sin_hour, cos_hour       : sin/cos(2π·h/24)    h ∈ [0, 23]
//   sin_dow,  cos_dow        : sin/cos(2π·d/7)     d ∈ [0, 6]
//   sin_month, cos_month     : sin/cos(2π·m/12)    m ∈ [0, 11]
//
// Implementation: LUT-based. Pre-computed sin/cos tables stored in ROM.
//   - Hour LUT: 24 entries × 2 (sin, cos)
//   - DOW  LUT: 7 entries × 2
//   - Month LUT: 12 entries × 2
//
// Values in Q8.7 format: sin/cos ∈ [-1, 1] → [-128, 127].
// Minute-of-hour fractional interpolation supported for sub-hour resolution.
//
// Interface: feed hour (0-23), minute (0-59), dow (0-6), month (0-11)
//            get 6 INT16 outputs in 1 cycle.
// ============================================================================

module cyclic_time #(
    parameter int WIDTH     = 16,
    parameter int FRAC_BITS = 7
)(
    input  logic                        clk,
    input  logic                        rst_n,

    // Time inputs
    input  logic [4:0]                  hour,       // 0-23
    input  logic [5:0]                  minute,     // 0-59
    input  logic [2:0]                  day_of_week,// 0-6
    input  logic [3:0]                  month,      // 0-11
    input  logic                        time_valid,

    // 6 cyclic features
    output logic signed [WIDTH-1:0]     time_feats [6],
    output logic                        out_valid
);

    localparam int ONE = 1 << FRAC_BITS;  // 128

    // ── Sin/Cos LUT for hours (24 entries, Q8.7) ─────────────────────────
    // sin(2π·h/24) and cos(2π·h/24) for h=0..23
    // Values: round(sin(2π·h/24) * 128)
    logic signed [WIDTH-1:0] sin_hour_lut [24];
    logic signed [WIDTH-1:0] cos_hour_lut [24];

    initial begin
        // sin(2π·h/24) * 128
        sin_hour_lut[ 0] = 16'sd0;     cos_hour_lut[ 0] = 16'sd128;
        sin_hour_lut[ 1] = 16'sd33;    cos_hour_lut[ 1] = 16'sd124;
        sin_hour_lut[ 2] = 16'sd64;    cos_hour_lut[ 2] = 16'sd111;
        sin_hour_lut[ 3] = 16'sd91;    cos_hour_lut[ 3] = 16'sd91;
        sin_hour_lut[ 4] = 16'sd111;   cos_hour_lut[ 4] = 16'sd64;
        sin_hour_lut[ 5] = 16'sd124;   cos_hour_lut[ 5] = 16'sd33;
        sin_hour_lut[ 6] = 16'sd128;   cos_hour_lut[ 6] = 16'sd0;
        sin_hour_lut[ 7] = 16'sd124;   cos_hour_lut[ 7] = -16'sd33;
        sin_hour_lut[ 8] = 16'sd111;   cos_hour_lut[ 8] = -16'sd64;
        sin_hour_lut[ 9] = 16'sd91;    cos_hour_lut[ 9] = -16'sd91;
        sin_hour_lut[10] = 16'sd64;    cos_hour_lut[10] = -16'sd111;
        sin_hour_lut[11] = 16'sd33;    cos_hour_lut[11] = -16'sd124;
        sin_hour_lut[12] = 16'sd0;     cos_hour_lut[12] = -16'sd128;
        sin_hour_lut[13] = -16'sd33;   cos_hour_lut[13] = -16'sd124;
        sin_hour_lut[14] = -16'sd64;   cos_hour_lut[14] = -16'sd111;
        sin_hour_lut[15] = -16'sd91;   cos_hour_lut[15] = -16'sd91;
        sin_hour_lut[16] = -16'sd111;  cos_hour_lut[16] = -16'sd64;
        sin_hour_lut[17] = -16'sd124;  cos_hour_lut[17] = -16'sd33;
        sin_hour_lut[18] = -16'sd128;  cos_hour_lut[18] = 16'sd0;
        sin_hour_lut[19] = -16'sd124;  cos_hour_lut[19] = 16'sd33;
        sin_hour_lut[20] = -16'sd111;  cos_hour_lut[20] = 16'sd64;
        sin_hour_lut[21] = -16'sd91;   cos_hour_lut[21] = 16'sd91;
        sin_hour_lut[22] = -16'sd64;   cos_hour_lut[22] = 16'sd111;
        sin_hour_lut[23] = -16'sd33;   cos_hour_lut[23] = 16'sd124;
    end

    // ── Sin/Cos LUT for day-of-week (7 entries, Q8.7) ───────────────────
    logic signed [WIDTH-1:0] sin_dow_lut [7];
    logic signed [WIDTH-1:0] cos_dow_lut [7];

    initial begin
        // sin(2π·d/7) * 128
        sin_dow_lut[0] = 16'sd0;     cos_dow_lut[0] = 16'sd128;
        sin_dow_lut[1] = 16'sd110;   cos_dow_lut[1] = 16'sd56;
        sin_dow_lut[2] = 16'sd122;   cos_dow_lut[2] = -16'sd41;    // sin(2π·2/7)≈0.9511→122
        sin_dow_lut[3] = 16'sd55;    cos_dow_lut[3] = -16'sd118;   // sin(2π·3/7)≈0.4339→56
        sin_dow_lut[4] = -16'sd55;   cos_dow_lut[4] = -16'sd118;
        sin_dow_lut[5] = -16'sd122;  cos_dow_lut[5] = -16'sd41;
        sin_dow_lut[6] = -16'sd110;  cos_dow_lut[6] = 16'sd56;
    end

    // ── Sin/Cos LUT for month (12 entries, Q8.7) ─────────────────────────
    logic signed [WIDTH-1:0] sin_month_lut [12];
    logic signed [WIDTH-1:0] cos_month_lut [12];

    initial begin
        // sin(2π·m/12) * 128
        sin_month_lut[ 0] = 16'sd0;     cos_month_lut[ 0] = 16'sd128;
        sin_month_lut[ 1] = 16'sd64;    cos_month_lut[ 1] = 16'sd111;
        sin_month_lut[ 2] = 16'sd111;   cos_month_lut[ 2] = 16'sd64;
        sin_month_lut[ 3] = 16'sd128;   cos_month_lut[ 3] = 16'sd0;
        sin_month_lut[ 4] = 16'sd111;   cos_month_lut[ 4] = -16'sd64;
        sin_month_lut[ 5] = 16'sd64;    cos_month_lut[ 5] = -16'sd111;
        sin_month_lut[ 6] = 16'sd0;     cos_month_lut[ 6] = -16'sd128;
        sin_month_lut[ 7] = -16'sd64;   cos_month_lut[ 7] = -16'sd111;
        sin_month_lut[ 8] = -16'sd111;  cos_month_lut[ 8] = -16'sd64;
        sin_month_lut[ 9] = -16'sd128;  cos_month_lut[ 9] = 16'sd0;
        sin_month_lut[10] = -16'sd111;  cos_month_lut[10] = 16'sd64;
        sin_month_lut[11] = -16'sd64;   cos_month_lut[11] = 16'sd111;
    end

    // ── Combinational hour interpolation ──────────────────────────────────
    logic signed [31:0] sin_hour_interp;
    logic signed [31:0] cos_hour_interp;

    /* verilator lint_off LATCH */
    always_comb begin
        automatic logic [4:0] h_next;
        automatic logic signed [31:0] s0, s1, c0, c1;
        automatic logic signed [31:0] frac;
        h_next = (hour == 5'd23) ? 5'd0 : hour + 1;
        s0 = 32'(sin_hour_lut[hour]);
        s1 = 32'(sin_hour_lut[h_next]);
        c0 = 32'(cos_hour_lut[hour]);
        c1 = 32'(cos_hour_lut[h_next]);
        frac = 32'(minute) * 2 + 32'(minute) / 8;
        sin_hour_interp = s0 + ((s1 - s0) * frac) / 32'(ONE);
        cos_hour_interp = c0 + ((c1 - c0) * frac) / 32'(ONE);
    end
    /* verilator lint_on LATCH */

    // ── Registered output ────────────────────────────────────────────────

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            for (int i = 0; i < 6; i++)
                time_feats[i] <= '0;
        end else begin
            out_valid <= 1'b0;
            if (time_valid) begin
                // Hour: linear interpolation — computed combinationally
                time_feats[0] <= WIDTH'(sin_hour_interp);
                time_feats[1] <= WIDTH'(cos_hour_interp);

                // Day of week: direct LUT (no sub-day interpolation)
                time_feats[2] <= sin_dow_lut[day_of_week];
                time_feats[3] <= cos_dow_lut[day_of_week];

                // Month: direct LUT
                time_feats[4] <= sin_month_lut[month];
                time_feats[5] <= cos_month_lut[month];

                out_valid <= 1'b1;
            end
        end
    end

endmodule
