// ============================================================================
// gelu_pwl.sv — Piecewise-linear GELU approximation for INT8
// ============================================================================
// GELU(x) ≈ x * Φ(x) where Φ is the Gaussian CDF.
//
// For INT8 inputs in Q3.4 fixed-point (range approx −8.0 to +7.9375):
//   We approximate GELU with 5 linear segments:
//
//   Segment     x range (float)    Approx GELU behaviour
//   ────────    ───────────────    ─────────────────────
//   0           x ≤ −3.0          y = 0           (saturated negative)
//   1           −3.0 < x ≤ −1.0   y ≈ 0.08·x + 0.06  (gradual rise from 0)
//   2           −1.0 < x ≤ 1.0    y ≈ 0.5·x − 0.08   (near-linear through origin)
//   3            1.0 < x ≤ 3.0    y ≈ 0.92·x − 0.06   (approaching identity)
//   4            x > 3.0          y = x           (identity for large positive)
//
// Fixed-point implementation (Q3.4 → Q3.4):
//   All slopes and offsets are encoded as fixed-point constants.
//   Multiply uses a small shift-add, no DSP needed.
//
// INT8 representation: Q3.4 means the 8-bit signed value represents
//   real_value = int_value / 16.0
//   range: −128/16 = −8.0  to  127/16 = 7.9375
//   But our actual activation range post-LayerNorm is typically [−4, 4].
//
// This module treats the input as a generic signed INT8 value and applies
// piecewise linear GELU. The fractional interpretation depends on the
// layer's scale factor — this module just does integer arithmetic that
// corresponds to the PWL approximation.
//
// Latency: 1 cycle (combinational + output register)
// ============================================================================

module gelu_pwl (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                en,
    input  logic signed [7:0]   x_in,
    output logic signed [7:0]   y_out,
    output logic                valid_out
);

    // ── Breakpoints in INT8 (Q3.4: multiply real value by 16) ────────────
    // −3.0 → −48,  −1.0 → −16,  +1.0 → +16,  +3.0 → +48
    localparam logic signed [7:0] BP0 = -8'sd48;  // x ≤ −3.0
    localparam logic signed [7:0] BP1 = -8'sd16;  // x ≤ −1.0
    localparam logic signed [7:0] BP2 =  8'sd16;  // x ≤ +1.0
    localparam logic signed [7:0] BP3 =  8'sd48;  // x ≤ +3.0

    // ── Slopes and offsets in Q0.7 / Q3.4 representation ─────────────────
    // Slope is in Q0.7 (0..127 maps to 0.0..~1.0):
    //   0.08 ≈ 10/128,  0.50 = 64/128,  0.92 ≈ 118/128,  1.0 = 128/128
    // Offset is in Q3.4 (same as x):
    //   0.06 ≈ 1,  −0.08 ≈ −1,  −0.06 ≈ −1

    logic signed [15:0] product;
    logic signed [7:0]  y_comb;

    always_comb begin
        product = '0;  // default to avoid latch
        if (x_in <= BP0) begin
            // Segment 0: y = 0
            y_comb = 8'sd0;
        end else if (x_in <= BP1) begin
            // Segment 1: y ≈ 0.08·x + 0.06
            // slope=10 in Q0.7, offset=1 in Q3.4
            product = x_in * 8'sd10;                    // Q3.4 × Q0.7 = Q3.11
            y_comb = 8'(product >>> 7) + 8'sd1;         // Q3.11 >> 7 = Q3.4
        end else if (x_in <= BP2) begin
            // Segment 2: y ≈ 0.5·x − 0.08
            // slope=64 in Q0.7, offset=−1 in Q3.4
            product = x_in * 8'sd64;
            y_comb = 8'(product >>> 7) - 8'sd1;
        end else if (x_in <= BP3) begin
            // Segment 3: y ≈ 0.92·x − 0.06
            // slope=118 in Q0.7, offset=−1 in Q3.4
            product = x_in * 8'sd118;
            y_comb = 8'(product >>> 7) - 8'sd1;
        end else begin
            // Segment 4: y = x (identity for large positive)
            y_comb = x_in;
        end
    end

    // Registered output
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            y_out     <= '0;
            valid_out <= 1'b0;
        end else begin
            valid_out <= en;
            if (en) begin
                y_out <= y_comb;
            end
        end
    end

endmodule
