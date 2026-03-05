// ============================================================================
// ema_engine.sv — Exponential Moving Average Engine (INT16 Fixed-Point)
// ============================================================================
// Computes 3 EMA filters with α = [0.1, 0.3, 0.7]
//
// EMA update:  ema[i] = α * sample + (1 - α) * ema[i]
//
// Fixed-point implementation (FRAC_BITS=7, so 1.0 = 128):
//   α=0.1 → alpha_fp ≈ 13   (0.1 * 128 = 12.8)
//   α=0.3 → alpha_fp ≈ 38   (0.3 * 128 = 38.4)
//   α=0.7 → alpha_fp ≈ 90   (0.7 * 128 = 89.6)
//
//   ema = (alpha * sample + (128 - alpha) * ema_prev) >> 7
//
// Produces 3 INT16 features per timestep.
// Latency: 1 cycle.
// ============================================================================

module ema_engine #(
    parameter int WIDTH     = 16,
    parameter int FRAC_BITS = 7
)(
    input  logic                        clk,
    input  logic                        rst_n,

    input  logic signed [WIDTH-1:0]     sample,
    input  logic                        sample_valid,

    // 3 EMA outputs: alpha = [0.1, 0.3, 0.7]
    output logic signed [WIDTH-1:0]     ema_out [3],
    output logic                        out_valid
);

    // Fixed-point alpha values (Q0.FRAC_BITS)
    localparam int ONE = 1 << FRAC_BITS;  // 128
    localparam logic signed [WIDTH-1:0] ALPHAS [3] = '{
        WIDTH'(13),     // α=0.1 → 0.1015625
        WIDTH'(38),     // α=0.3 → 0.296875
        WIDTH'(90)      // α=0.7 → 0.703125
    };

    logic signed [WIDTH-1:0] ema_reg [3];
    logic first_sample;

    // Combinational EMA computation
    logic signed [31:0] ema_comb [3];
    /* verilator lint_off LATCH */
    always_comb begin
        for (int i = 0; i < 3; i++) begin
            automatic logic signed [31:0] term_new;
            automatic logic signed [31:0] term_old;
            term_new = 32'(ALPHAS[i]) * 32'(sample);
            term_old = 32'(ONE - ALPHAS[i]) * 32'(ema_reg[i]);
            ema_comb[i] = (term_new + term_old) >>> FRAC_BITS;
        end
    end
    /* verilator lint_on LATCH */

    // Saturation to INT16
    function automatic logic signed [WIDTH-1:0] sat16(input logic signed [31:0] v);
        if (v > 32'sd32767)       return 16'sd32767;
        else if (v < -32'sd32768) return -16'sd32768;
        else                      return WIDTH'(v);
    endfunction

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            first_sample <= 1'b1;
            out_valid    <= 1'b0;
            for (int i = 0; i < 3; i++) begin
                ema_reg[i] <= '0;
                ema_out[i] <= '0;
            end
        end else begin
            out_valid <= 1'b0;
            if (sample_valid) begin
                if (first_sample) begin
                    // Initialise EMA to first sample
                    for (int i = 0; i < 3; i++) begin
                        ema_reg[i] <= sample;
                        ema_out[i] <= sample;
                    end
                    first_sample <= 1'b0;
                end else begin
                    for (int i = 0; i < 3; i++) begin
                        ema_reg[i] <= sat16(ema_comb[i]);
                        ema_out[i] <= sat16(ema_comb[i]);
                    end
                end
                out_valid <= 1'b1;
            end
        end
    end

endmodule
