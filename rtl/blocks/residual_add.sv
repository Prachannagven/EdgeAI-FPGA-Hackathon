// ============================================================================
// residual_add.sv — INT16 residual addition with requantisation
// ============================================================================
// Computes: out = relu_if_EN( q_round_shift_sat16(a >> a_shift + b >> b_shift) )
//
// When both branches have the same frac_bits (common case in TCNN_lite blocks
// 1 and 2), a_shift = b_shift = 0 and the adder is a simple integer add.
// Block 0 has a skip projection so the skip output is already at out_frac.
//
// Matches quantize_tcnlite.py _int_residual_add_traced:
//   a64 = a >> (a_frac - out_frac)   if a_frac > out_frac
//   b64 = b >> (b_frac - out_frac)   if b_frac > out_frac
//   out = sat16( a64 + b64 )
//
// Parameters:
//   C        : number of channels
//   A_SHIFT  : right-shift applied to input a (a_frac - out_frac, ≥ 0)
//   B_SHIFT  : right-shift applied to input b (b_frac - out_frac, ≥ 0)
//   EN_RELU  : 1=apply ReLU on result, 0=pass through (TCNN_lite always 1)
// ============================================================================

module residual_add
    import nn_pkg::*;
#(
    parameter int C       = 64,
    parameter int A_SHIFT = 0,
    parameter int B_SHIFT = 0,
    parameter int EN_RELU = 1
)(
    input  logic clk,
    input  logic rst_n,

    input  logic                    ab_valid,
    input  logic signed [15:0]      a_data [C],
    input  logic signed [15:0]      b_data [C],

    output logic                    y_valid,
    output logic signed [15:0]      y_data [C]
);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            y_valid <= 1'b0;
            for (int c = 0; c < C; c++) y_data[c] <= '0;
        end else begin
            y_valid <= ab_valid;
            if (ab_valid) begin
                for (int c = 0; c < C; c++) begin
                    automatic logic signed [47:0] a64, b64, sum;
                    a64 = 48'(signed'(a_data[c]));
                    b64 = 48'(signed'(b_data[c]));
                    if (A_SHIFT > 0) a64 = a64 >>> A_SHIFT;
                    else if (A_SHIFT < 0) a64 = a64 <<< (-A_SHIFT);
                    if (B_SHIFT > 0) b64 = b64 >>> B_SHIFT;
                    else if (B_SHIFT < 0) b64 = b64 <<< (-B_SHIFT);
                    sum = a64 + b64;
                    if (EN_RELU)
                        y_data[c] <= (sum >= 0) ? sat16(sum) : '0;
                    else
                        y_data[c] <= sat16(sum);
                end
            end
        end
    end

endmodule
