// ============================================================================
// linear_layer.sv — Parameterised Fully-Connected Layer (INT8)
// ============================================================================
// y[oc] = sat8( (Σ_ic weight[oc][ic]*x[ic] + bias[oc]) >>> FRAC_BITS )
//
// Combinational MAC with INT32 accumulator, registered output.
// One-cycle latency: present x_in + x_valid, get y_out + y_valid next clk.
//
// Used for trunk layers and head layers in LightTCN.
// ============================================================================

module linear_layer #(
    parameter int IN_DIM   = 172,
    parameter int OUT_DIM  = 128,
    parameter int FRAC_BITS = 7
)(
    input  logic                        clk,
    input  logic                        rst_n,

    input  logic signed [7:0]           x_in    [IN_DIM],
    input  logic                        x_valid,

    input  logic signed [7:0]           weight  [OUT_DIM][IN_DIM],
    input  logic signed [7:0]           bias    [OUT_DIM],

    output logic signed [7:0]           y_out   [OUT_DIM],
    output logic                        y_valid
);

    // ── Saturation helper ────────────────────────────────────────────────
    function automatic logic signed [7:0] sat8(input int v);
        if (v > 127)       return 8'sd127;
        else if (v < -128) return -8'sd128;
        else               return 8'(v);
    endfunction

    // ── Combinational MAC ────────────────────────────────────────────────
    logic signed [7:0] y_comb [OUT_DIM];

    /* verilator lint_off LATCH */
    always_comb begin
        for (int oc = 0; oc < OUT_DIM; oc++) begin
            automatic int acc = 0;
            for (int ic = 0; ic < IN_DIM; ic++)
                acc = acc + int'(weight[oc][ic]) * int'(x_in[ic]);
            acc = acc + int'(bias[oc]);
            y_comb[oc] = sat8(acc >>> FRAC_BITS);
        end
    end
    /* verilator lint_on LATCH */

    // ── Registered output ────────────────────────────────────────────────
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            y_valid <= 1'b0;
            for (int i = 0; i < OUT_DIM; i++)
                y_out[i] <= 8'sd0;
        end else begin
            y_valid <= x_valid;
            if (x_valid)
                for (int i = 0; i < OUT_DIM; i++)
                    y_out[i] <= y_comb[i];
        end
    end

endmodule
