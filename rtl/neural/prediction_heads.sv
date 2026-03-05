// ============================================================================
// prediction_heads.sv — 6 Parallel Prediction Heads (INT8)
// ============================================================================
// Each head: Linear(REPR_DIM→HEAD_DIM) → LN(HEAD_DIM) → GELU →
//            Linear(HEAD_DIM→1)
//
// All 6 heads run in parallel from the same repr input.
// Pipeline: 2 cycles (one per linear_layer), LN+GELU combinational.
// Output: 6 signed INT8 predictions.
// ============================================================================

module prediction_heads #(
    parameter int N_HEADS  = 6,
    parameter int REPR_DIM = 64,
    parameter int HEAD_DIM = 16,
    parameter int FRAC1    = 7,
    parameter int FRAC2    = 7
)(
    input  logic                        clk,
    input  logic                        rst_n,

    input  logic signed [7:0]           repr_in  [REPR_DIM],
    input  logic                        repr_valid,

    // Weights for all heads, indexed [head][...]
    input  logic signed [7:0]           h_l1_w  [N_HEADS][HEAD_DIM][REPR_DIM],
    input  logic signed [7:0]           h_l1_b  [N_HEADS][HEAD_DIM],
    input  logic signed [7:0]           h_ln_g  [N_HEADS][HEAD_DIM],
    input  logic signed [7:0]           h_ln_b  [N_HEADS][HEAD_DIM],
    input  logic signed [7:0]           h_l2_w  [N_HEADS][1][HEAD_DIM],
    input  logic signed [7:0]           h_l2_b  [N_HEADS][1],

    output logic signed [7:0]           pred_out [N_HEADS],
    output logic                        pred_valid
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

    function automatic logic signed [7:0] sat8(input int v);
        if (v > 127)       return 8'sd127;
        else if (v < -128) return -8'sd128;
        else               return 8'(v);
    endfunction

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

    // ── Generate 6 heads ─────────────────────────────────────────────────
    logic valid_stage1 [N_HEADS];  // after first linear

    genvar h;
    generate
        for (h = 0; h < N_HEADS; h++) begin : gen_head

            // Stage 1: Linear(REPR_DIM → HEAD_DIM)
            logic signed [7:0] lin1_out [HEAD_DIM];
            logic               lin1_v;

            linear_layer #(.IN_DIM(REPR_DIM), .OUT_DIM(HEAD_DIM), .FRAC_BITS(FRAC1))
            u_lin1 (
                .clk(clk), .rst_n(rst_n),
                .x_in(repr_in), .x_valid(repr_valid),
                .weight(h_l1_w[h]), .bias(h_l1_b[h]),
                .y_out(lin1_out), .y_valid(lin1_v)
            );

            // LN + GELU (combinational on lin1_out)
            logic signed [7:0] act1 [HEAD_DIM];

            /* verilator lint_off LATCH */
            always_comb begin
                begin
                    automatic int sum_val = 0;
                    automatic int mean_val;
                    automatic int var_sum = 0;
                    automatic int var_val;
                    automatic int isqrt_val;

                    for (int i = 0; i < HEAD_DIM; i++)
                        sum_val = sum_val + int'(lin1_out[i]);
                    mean_val = sum_val / HEAD_DIM;

                    for (int i = 0; i < HEAD_DIM; i++) begin
                        automatic int c = int'(lin1_out[i]) - mean_val;
                        var_sum = var_sum + c * c;
                    end
                    var_val = var_sum / HEAD_DIM;
                    isqrt_val = isqrt_approx(var_val);

                    for (int i = 0; i < HEAD_DIM; i++) begin
                        automatic int c = int'(lin1_out[i]) - mean_val;
                        automatic int norm = (c * isqrt_val) >>> 7;
                        automatic int scaled = ((norm * int'(h_ln_g[h][i])) >>> 7) + int'(h_ln_b[h][i]);
                        act1[i] = gelu_fn(sat8(scaled));
                    end
                end
            end
            /* verilator lint_on LATCH */

            // Stage 2: Linear(HEAD_DIM → 1)
            logic signed [7:0] lin2_out [1];
            logic               lin2_v;

            linear_layer #(.IN_DIM(HEAD_DIM), .OUT_DIM(1), .FRAC_BITS(FRAC2))
            u_lin2 (
                .clk(clk), .rst_n(rst_n),
                .x_in(act1), .x_valid(lin1_v),
                .weight(h_l2_w[h]), .bias(h_l2_b[h]),
                .y_out(lin2_out), .y_valid(lin2_v)
            );

            assign pred_out[h] = lin2_out[0];
            assign valid_stage1[h] = lin2_v;
        end
    endgenerate

    // All heads are identical pipeline, so all valid signals are in sync
    assign pred_valid = valid_stage1[0];

endmodule
