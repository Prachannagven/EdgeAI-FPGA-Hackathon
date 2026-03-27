// ============================================================================
// avg_pool.sv — Integer adaptive average pool (AdaptiveAvgPool1d → scalar)
// ============================================================================
// Computes: out[c] = sum_{t=0..T-1}(x[c][t]) * RECIP >> RECIP_SHIFT
// where RECIP = ceil(2^RECIP_SHIFT / T) — integer reciprocal multiply.
//
// This matches the integer_avg_pool implementation in quantize_tcnlite.py:
//   recip = ceil(2^S / length)   with S=RECIP_SHIFT=16
//   result = (sum * recip) >> S  then requantize with rounding
//
// Input:  streaming x_valid + x_data[C] for T consecutive cycles
// Output: y_valid + y_data[C] — one cycle after T-th input
//
// Parameters:
//   C          : number of channels
//   T          : sequence length (64 for TCNN_lite)
//   IN_FRAC    : input  Q-format frac bits
//   OUT_FRAC   : output Q-format frac bits
// ============================================================================

module avg_pool
    import nn_pkg::*;
#(
    parameter int C        = 64,
    parameter int T        = 64,
    parameter int IN_FRAC  = 8,
    parameter int OUT_FRAC = 8
)(
    input  logic clk,
    input  logic rst_n,

    // Streaming input: T consecutive valid samples, each C-wide
    input  logic                    x_valid,
    input  logic signed [15:0]      x_data [C],

    // Output: one sample after T inputs
    output logic                    y_valid,
    output logic signed [15:0]      y_data [C]
);

    // ── Integer reciprocal ─────────────────────────────────────────────
    localparam int RECIP_SHIFT = 16;
    // RECIP = ceil(2^RECIP_SHIFT / T)
    localparam int RECIP = (1 << RECIP_SHIFT) / T +
                           (((1 << RECIP_SHIFT) % T) != 0 ? 1 : 0);
    localparam int SHIFT = IN_FRAC - OUT_FRAC; // requant shift after pool

    // sum needs enough width: max_val = 32767, T=64 → max_sum = 2097088 < 2^21
    // Use 32-bit signed accumulator per channel
    localparam int T_W = $clog2(T + 1) + 1;

    // ── Accumulators (INT32 per channel) ─────────────────────────────
    logic signed [31:0] acc [C];
    logic [T_W-1:0]     cnt;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            y_valid <= 1'b0;
            cnt     <= '0;
            for (int c = 0; c < C; c++) begin
                acc[c]    <= '0;
                y_data[c] <= '0;
            end
        end else begin
            y_valid <= 1'b0;

            if (x_valid) begin
                if (cnt == '0) begin
                    // First sample of new sequence: reset accumulators
                    for (int c = 0; c < C; c++)
                        acc[c] <= 32'(signed'(x_data[c]));
                end else begin
                    for (int c = 0; c < C; c++)
                        acc[c] <= acc[c] + 32'(signed'(x_data[c]));
                end

                if (cnt == T_W'(T - 1)) begin
                    // All T samples accumulated — compute average.
                    // Use acc[c]+x_data[c] to include current sample
                    // (non-blocking: acc[c] still holds pre-edge sum)
                    for (int c = 0; c < C; c++) begin
                        automatic logic signed [31:0] final_sum;
                        automatic logic signed [47:0] product;
                        automatic logic signed [47:0] avg;
                        final_sum = (cnt == '0) ? 32'(signed'(x_data[c]))
                                                : acc[c] + 32'(signed'(x_data[c]));
                        product = 48'(signed'(final_sum)) *
                                  48'(signed'(32'(RECIP)));
                        avg     = product >>> RECIP_SHIFT;
                        // Requantize from IN_FRAC to OUT_FRAC
                        if (SHIFT >= 0)
                            y_data[c] <= q_round_shift_sat16(48'(avg), SHIFT);
                        else
                            y_data[c] <= sat16(avg <<< (-SHIFT));
                    end
                    y_valid <= 1'b1;
                    cnt     <= '0;
                end else begin
                    cnt <= cnt + 1'b1;
                end
            end
        end
    end

endmodule
