// ============================================================================
// trunk.sv — Shared Trunk: fused_in → repr (INT8)
// ============================================================================
// Matches PyTorch:
//   Linear(FNN_IN, FNN_HIDDEN) → LN(FNN_HIDDEN) → GELU →
//   Linear(FNN_HIDDEN, REPR_DIM) → LN(REPR_DIM) → GELU → repr
//
// Pipeline: 2 cycles (one per linear_layer), LN+GELU are combinational
// between the registered linear outputs.
//
// Parameters:
//   FNN_IN     : fusion input width (172 = pool 128 + shortcut 2 + aug 42)
//   FNN_HIDDEN : intermediate width (128)
//   REPR_DIM   : output width (64)
//   FRAC1/FRAC2: fractional bits for each linear layer
// ============================================================================

module trunk #(
    parameter int FNN_IN     = 172,
    parameter int FNN_HIDDEN = 128,
    parameter int REPR_DIM   = 64,
    parameter int FRAC1      = 7,
    parameter int FRAC2      = 7
)(
    input  logic                        clk,
    input  logic                        rst_n,

    input  logic signed [7:0]           x_in    [FNN_IN],
    input  logic                        x_valid,

    // Layer 1 weights: Linear(FNN_IN → FNN_HIDDEN)
    input  logic signed [7:0]           l1_weight [FNN_HIDDEN][FNN_IN],
    input  logic signed [7:0]           l1_bias   [FNN_HIDDEN],
    input  logic signed [7:0]           ln1_gamma [FNN_HIDDEN],
    input  logic signed [7:0]           ln1_beta  [FNN_HIDDEN],

    // Layer 2 weights: Linear(FNN_HIDDEN → REPR_DIM)
    input  logic signed [7:0]           l2_weight [REPR_DIM][FNN_HIDDEN],
    input  logic signed [7:0]           l2_bias   [REPR_DIM],
    input  logic signed [7:0]           ln2_gamma [REPR_DIM],
    input  logic signed [7:0]           ln2_beta  [REPR_DIM],

    output logic signed [7:0]           repr_out [REPR_DIM],
    output logic                        repr_valid
);

    // ── GELU LUT ─────────────────────────────────────────────────────────
    logic signed [7:0] gelu_lut [256];
    initial begin
        for (int i = 0; i < 256; i++) begin
            int sv;
            sv = i - 128;
            if (sv <= -96)
                gelu_lut[i] = 8'sd0;
            else if (sv <= -32)
                gelu_lut[i] = 8'(((sv + 96) * 3) >>> 4);
            else if (sv <= 0)
                gelu_lut[i] = 8'(sv >>> 1);
            else
                gelu_lut[i] = 8'(sv);
        end
    end

    function automatic logic signed [7:0] gelu_fn(input logic signed [7:0] x);
        return gelu_lut[x + 128];
    endfunction

    // ── Saturation ───────────────────────────────────────────────────────
    function automatic logic signed [7:0] sat8(input int v);
        if (v > 127)       return 8'sd127;
        else if (v < -128) return -8'sd128;
        else               return 8'(v);
    endfunction

    // ── Inverse sqrt LUT ─────────────────────────────────────────────────
    function automatic int isqrt_approx(input int var_val);
        if (var_val <= 0)        return 127;
        else if (var_val <= 1)   return 127;
        else if (var_val <= 4)   return 64;
        else if (var_val <= 9)   return 42;
        else if (var_val <= 16)  return 32;
        else if (var_val <= 25)  return 25;
        else if (var_val <= 36)  return 21;
        else if (var_val <= 49)  return 18;
        else if (var_val <= 64)  return 16;
        else if (var_val <= 100) return 12;
        else if (var_val <= 256) return 8;
        else if (var_val <= 1024) return 4;
        else                     return 2;
    endfunction

    // ── Stage 1: Linear(FNN_IN → FNN_HIDDEN) ────────────────────────────
    logic signed [7:0] lin1_out [FNN_HIDDEN];
    logic               lin1_valid;

    linear_layer #(.IN_DIM(FNN_IN), .OUT_DIM(FNN_HIDDEN), .FRAC_BITS(FRAC1)) u_lin1 (
        .clk(clk), .rst_n(rst_n),
        .x_in(x_in), .x_valid(x_valid),
        .weight(l1_weight), .bias(l1_bias),
        .y_out(lin1_out), .y_valid(lin1_valid)
    );

    // LN + GELU applied combinationally on lin1_out before feeding lin2
    logic signed [7:0] act1 [FNN_HIDDEN];

    /* verilator lint_off LATCH */
    always_comb begin
        // LayerNorm
        begin
            automatic int sum_val = 0;
            automatic int mean_val;
            automatic int var_sum = 0;
            automatic int var_val;
            automatic int isqrt_val;

            for (int i = 0; i < FNN_HIDDEN; i++)
                sum_val = sum_val + int'(lin1_out[i]);
            mean_val = sum_val / FNN_HIDDEN;

            for (int i = 0; i < FNN_HIDDEN; i++) begin
                automatic int c = int'(lin1_out[i]) - mean_val;
                var_sum = var_sum + c * c;
            end
            var_val = var_sum / FNN_HIDDEN;
            isqrt_val = isqrt_approx(var_val);

            for (int i = 0; i < FNN_HIDDEN; i++) begin
                automatic int c = int'(lin1_out[i]) - mean_val;
                automatic int norm = (c * isqrt_val) >>> 7;
                automatic int scaled = ((norm * int'(ln1_gamma[i])) >>> 7) + int'(ln1_beta[i]);
                act1[i] = gelu_fn(sat8(scaled));
            end
        end
    end
    /* verilator lint_on LATCH */

    // ── Stage 2: Linear(FNN_HIDDEN → REPR_DIM) ──────────────────────────
    logic signed [7:0] lin2_out [REPR_DIM];
    logic               lin2_valid;

    linear_layer #(.IN_DIM(FNN_HIDDEN), .OUT_DIM(REPR_DIM), .FRAC_BITS(FRAC2)) u_lin2 (
        .clk(clk), .rst_n(rst_n),
        .x_in(act1), .x_valid(lin1_valid),
        .weight(l2_weight), .bias(l2_bias),
        .y_out(lin2_out), .y_valid(lin2_valid)
    );

    // LN + GELU applied combinationally on lin2_out
    /* verilator lint_off LATCH */
    always_comb begin
        begin
            automatic int sum_val = 0;
            automatic int mean_val;
            automatic int var_sum = 0;
            automatic int var_val;
            automatic int isqrt_val;

            for (int i = 0; i < REPR_DIM; i++)
                sum_val = sum_val + int'(lin2_out[i]);
            mean_val = sum_val / REPR_DIM;

            for (int i = 0; i < REPR_DIM; i++) begin
                automatic int c = int'(lin2_out[i]) - mean_val;
                var_sum = var_sum + c * c;
            end
            var_val = var_sum / REPR_DIM;
            isqrt_val = isqrt_approx(var_val);

            for (int i = 0; i < REPR_DIM; i++) begin
                automatic int c = int'(lin2_out[i]) - mean_val;
                automatic int norm = (c * isqrt_val) >>> 7;
                automatic int scaled = ((norm * int'(ln2_gamma[i])) >>> 7) + int'(ln2_beta[i]);
                repr_out[i] = gelu_fn(sat8(scaled));
            end
        end
    end
    /* verilator lint_on LATCH */

    assign repr_valid = lin2_valid;

endmodule
