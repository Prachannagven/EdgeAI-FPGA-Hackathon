// ============================================================================
// div_by_const.sv — Fixed-point division by compile-time constant
// ============================================================================
// Power-of-2 divisors: pure arithmetic right-shift (zero logic cost).
// Other divisors: reciprocal multiply x * ceil(2^S / D) >> S.
//
// Parameters:
//   DIVISOR   : constant to divide by (must be > 0)
//   IN_WIDTH  : input bit-width (signed)
//   OUT_WIDTH : output bit-width (signed)
//
// Latency: 1 cycle (registered output).
// ============================================================================

module div_by_const
    import nn_pkg::*;
#(
    parameter int DIVISOR   = 16,
    parameter int IN_WIDTH  = 20,
    parameter int OUT_WIDTH = 20
)(
    input  logic                        clk,
    input  logic                        rst_n,
    input  logic                        en,
    input  logic signed [IN_WIDTH-1:0]  x_in,
    output logic signed [OUT_WIDTH-1:0] y_out,
    output logic                        valid_out
);

    // Is DIVISOR a power of 2?
    localparam bit IS_POW2 = (DIVISOR & (DIVISOR - 1)) == 0 && DIVISOR > 0;

    function automatic int clog2_exact(input int val);
        int s = 0;
        while ((1 << s) < val) s++;
        return s;
    endfunction

    localparam int SHIFT_AMT = clog2_exact(DIVISOR);

    // Reciprocal for non-power-of-2
    localparam int RECIP_SHIFT = IN_WIDTH + 8;
    localparam int RECIP       = (1 << RECIP_SHIFT) / DIVISOR +
                                 (((1 << RECIP_SHIFT) % DIVISOR) * 2 >= DIVISOR ? 1 : 0);

    logic signed [OUT_WIDTH-1:0] result_comb;

    generate
        if (IS_POW2) begin : gen_pow2
            always_comb begin
                result_comb = OUT_WIDTH'(x_in >>> SHIFT_AMT);
            end
        end else begin : gen_recip
            localparam int PROD_WIDTH = IN_WIDTH + RECIP_SHIFT;
            logic signed [PROD_WIDTH-1:0] product;
            always_comb begin
                product     = x_in * RECIP;
                result_comb = OUT_WIDTH'(product >>> RECIP_SHIFT);
            end
        end
    endgenerate

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            y_out     <= '0;
            valid_out <= 1'b0;
        end else begin
            valid_out <= en;
            if (en)
                y_out <= result_comb;
        end
    end

endmodule
