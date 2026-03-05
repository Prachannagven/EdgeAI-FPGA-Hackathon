// ============================================================================
// tcn_block.sv — TCN Residual Block (INT8)
// ============================================================================
// One temporal residual block matching PyTorch TCNBlock:
//   path1: CausalConv1d(in, out, k, dil) → LayerNorm(out) → GELU
//   path2: CausalConv1d(out, out, k, dil) → LayerNorm(out) → GELU
//   skip:  1×1 conv if in != out, else identity
//   output = path2 + skip(x)
//
// Implementation: fully streaming. Each posedge-clk with x_valid feeds one
// timestep through both conv layers. The convolutions are combinational MAC
// into registered outputs. LayerNorm and GELU are done combinationally
// between pipeline stages.
//
// For inference on FPGA, Dropout is removed (no-op at eval time).
//
// Parameters:
//   IN_CH      : input channels  (3 for block 0, OUT_CH for blocks 1,2)
//   OUT_CH     : output channels (16)
//   K          : kernel size     (3)
//   DIL        : dilation        (1, 2, 4)
//   FRAC_BITS1 : frac_bits for conv1
//   FRAC_BITS2 : frac_bits for conv2
//   FRAC_SKIP  : frac_bits for skip 1x1 conv (only used if IN_CH != OUT_CH)
// ============================================================================

module tcn_block #(
    parameter int IN_CH      = 3,
    parameter int OUT_CH     = 16,
    parameter int K          = 3,
    parameter int DIL        = 1,
    parameter int FRAC_BITS1 = 7,
    parameter int FRAC_BITS2 = 7,
    parameter int FRAC_SKIP  = 7
)(
    input  logic                        clk,
    input  logic                        rst_n,

    // Input: IN_CH values per timestep
    input  logic signed [7:0]           x_in   [IN_CH],
    input  logic                        x_valid,

    // Conv1 weights
    input  logic signed [7:0]           conv1_weight [OUT_CH][IN_CH][K],
    input  logic signed [7:0]           conv1_bias   [OUT_CH],

    // Conv2 weights
    input  logic signed [7:0]           conv2_weight [OUT_CH][OUT_CH][K],
    input  logic signed [7:0]           conv2_bias   [OUT_CH],

    // Skip projection weights (only used if IN_CH != OUT_CH)
    input  logic signed [7:0]           skip_weight [OUT_CH][IN_CH],
    input  logic signed [7:0]           skip_bias   [OUT_CH],

    // LayerNorm weights: gamma, beta for norm1 and norm2
    input  logic signed [7:0]           norm1_gamma [OUT_CH],
    input  logic signed [7:0]           norm1_beta  [OUT_CH],
    input  logic signed [7:0]           norm2_gamma [OUT_CH],
    input  logic signed [7:0]           norm2_beta  [OUT_CH],

    // Output: OUT_CH values per timestep
    output logic signed [7:0]           y_out  [OUT_CH],
    output logic                        y_valid
);

    // ── GELU LUT (256-entry, indexed by uint8 = signed_input + 128) ──────
    logic signed [7:0] gelu_lut [256];
    initial begin
        // Precomputed GELU(x) for x in [-128..127], Q format matching activations.
        // For INT8 inference, GELU ≈ piecewise: x<-3→0, x>3→x, linear between.
        // We use a 5-segment PWL approximation stored as a LUT.
        for (int i = 0; i < 256; i++) begin
            int sv;
            sv = i - 128;  // signed value -128..127
            // Approximate GELU segments (assuming ~Q4.3 or similar):
            // Segment boundaries depend on quantisation scale, but for a
            // general-purpose LUT we approximate as:
            //   x <= -64  → 0
            //   -64 < x <= -16 → (x + 64) * x / 128  (approximation)
            //   -16 < x <= 16  → x/2 + small correction
            //   x > 16          → x
            // Simplified: for INT8 range, GELU(x) ≈ x for x>0, ≈0 for x<-3σ
            // Best approach: just use x * sigmoid(1.702*x) approximated.
            // For now, use a simple approximation that works well for INT8:
            if (sv <= -96)
                gelu_lut[i] = 8'sd0;
            else if (sv <= -32)
                // Linear ramp from 0 to ~-16 at x=-32
                gelu_lut[i] = 8'(((sv + 96) * 3) >>> 4);
            else if (sv <= 0)
                // x/2 region
                gelu_lut[i] = 8'(sv >>> 1);
            else
                // x > 0: GELU ≈ x
                gelu_lut[i] = 8'(sv);
        end
    end

    function automatic logic signed [7:0] gelu_fn(input logic signed [7:0] x);
        return gelu_lut[x + 128];
    endfunction

    // ── Simplified LayerNorm (combinational) ─────────────────────────────
    // For OUT_CH channels: mean, variance, normalize, scale+shift.
    // Uses the layernorm approach but inline & combinational for speed.
    // In practice for FPGA, we could fuse LN into weights, but we keep it
    // structurally correct per the architecture spec.

    function automatic void layer_norm_vec(
        input  logic signed [7:0] x_vec [OUT_CH],
        input  logic signed [7:0] gamma [OUT_CH],
        input  logic signed [7:0] beta  [OUT_CH],
        output logic signed [7:0] y_vec [OUT_CH]
    );
        int sum_val, mean_val;
        int c_val;
        int var_sum, var_val;
        int isqrt_val;
        int norm, scaled;

        // Compute mean
        sum_val = 0;
        for (int i = 0; i < OUT_CH; i++)
            sum_val = sum_val + int'(x_vec[i]);
        mean_val = sum_val / OUT_CH;

        // Compute variance
        var_sum = 0;
        for (int i = 0; i < OUT_CH; i++) begin
            c_val = int'(x_vec[i]) - mean_val;
            var_sum = var_sum + c_val * c_val;
        end
        var_val = var_sum / OUT_CH;

        // Inverse sqrt approximation (integer)
        // isqrt ≈ 128 / sqrt(var+1), in Q0.7
        if (var_val <= 0)
            isqrt_val = 127;
        else if (var_val <= 1)
            isqrt_val = 127;
        else if (var_val <= 4)
            isqrt_val = 64;
        else if (var_val <= 9)
            isqrt_val = 42;
        else if (var_val <= 16)
            isqrt_val = 32;
        else if (var_val <= 25)
            isqrt_val = 25;
        else if (var_val <= 36)
            isqrt_val = 21;
        else if (var_val <= 49)
            isqrt_val = 18;
        else if (var_val <= 64)
            isqrt_val = 16;
        else if (var_val <= 100)
            isqrt_val = 12;
        else if (var_val <= 256)
            isqrt_val = 8;
        else if (var_val <= 1024)
            isqrt_val = 4;
        else
            isqrt_val = 2;

        // Normalize: n[i] = (x[i]-mean) * isqrt >> 7, then scale: y = n*gamma>>7 + beta
        for (int i = 0; i < OUT_CH; i++) begin
            c_val = int'(x_vec[i]) - mean_val;
            norm = (c_val * isqrt_val) >>> 7;
            scaled = ((norm * int'(gamma[i])) >>> 7) + int'(beta[i]);
            // Saturate
            if (scaled > 127) y_vec[i] = 8'sd127;
            else if (scaled < -128) y_vec[i] = -8'sd128;
            else y_vec[i] = 8'(scaled);
        end
    endfunction

    // ── Conv1: CausalConv1d(IN_CH → OUT_CH) ─────────────────────────────
    logic signed [7:0] conv1_out [OUT_CH];
    logic               conv1_valid;

    causal_conv1d #(
        .IN_CH(IN_CH), .OUT_CH(OUT_CH), .K(K), .DIL(DIL), .FRAC_BITS(FRAC_BITS1)
    ) u_conv1 (
        .clk(clk), .rst_n(rst_n),
        .x_in(x_in), .x_valid(x_valid),
        .weight(conv1_weight), .bias(conv1_bias),
        .y_out(conv1_out), .y_valid(conv1_valid)
    );

    // ── LayerNorm1 + GELU1 (combinational from conv1 output) ────────────
    logic signed [7:0] norm1_out [OUT_CH];
    logic signed [7:0] gelu1_out [OUT_CH];

    always_comb begin
        layer_norm_vec(conv1_out, norm1_gamma, norm1_beta, norm1_out);
        for (int i = 0; i < OUT_CH; i++)
            gelu1_out[i] = gelu_fn(norm1_out[i]);
    end

    // ── Conv2: CausalConv1d(OUT_CH → OUT_CH) ────────────────────────────
    logic signed [7:0] conv2_out [OUT_CH];
    logic               conv2_valid;

    causal_conv1d #(
        .IN_CH(OUT_CH), .OUT_CH(OUT_CH), .K(K), .DIL(DIL), .FRAC_BITS(FRAC_BITS2)
    ) u_conv2 (
        .clk(clk), .rst_n(rst_n),
        .x_in(gelu1_out), .x_valid(conv1_valid),
        .weight(conv2_weight), .bias(conv2_bias),
        .y_out(conv2_out), .y_valid(conv2_valid)
    );

    // ── LayerNorm2 + GELU2 (combinational from conv2 output) ────────────
    logic signed [7:0] norm2_out [OUT_CH];
    logic signed [7:0] gelu2_out [OUT_CH];

    always_comb begin
        layer_norm_vec(conv2_out, norm2_gamma, norm2_beta, norm2_out);
        for (int i = 0; i < OUT_CH; i++)
            gelu2_out[i] = gelu_fn(norm2_out[i]);
    end

    // ── Skip connection ──────────────────────────────────────────────────
    // If IN_CH == OUT_CH: identity (delay-matched to conv1+conv2 = 2 cycles)
    // If IN_CH != OUT_CH: 1×1 conv projection (also needs 2-cycle delay matching)

    // Delay line: x_in needs to be delayed by 2 cycles to match conv1→conv2 pipeline
    logic signed [7:0] skip_d0 [IN_CH];  // 1-cycle delayed
    logic signed [7:0] skip_d1 [IN_CH];  // 2-cycle delayed
    logic               skip_v0, skip_v1;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            skip_v0 <= 1'b0;
            skip_v1 <= 1'b0;
            for (int i = 0; i < IN_CH; i++) begin
                skip_d0[i] <= 8'sd0;
                skip_d1[i] <= 8'sd0;
            end
        end else begin
            skip_v0 <= x_valid;
            skip_v1 <= skip_v0;
            for (int i = 0; i < IN_CH; i++) begin
                skip_d0[i] <= x_in[i];
                skip_d1[i] <= skip_d0[i];
            end
        end
    end

    // Skip projection (combinational)
    logic signed [7:0] skip_out [OUT_CH];

    generate
        if (IN_CH == OUT_CH) begin : g_skip_identity
            always_comb begin
                for (int oc = 0; oc < OUT_CH; oc++)
                    skip_out[oc] = skip_d1[oc];
            end
        end else begin : g_skip_proj
            always_comb begin
                for (int oc = 0; oc < OUT_CH; oc++) begin
                    int acc_s;
                    acc_s = int'(skip_bias[oc]);
                    for (int ic = 0; ic < IN_CH; ic++)
                        acc_s = acc_s + int'(skip_weight[oc][ic]) * int'(skip_d1[ic]);
                    acc_s = acc_s >>> FRAC_SKIP;
                    if (acc_s > 127) skip_out[oc] = 8'sd127;
                    else if (acc_s < -128) skip_out[oc] = -8'sd128;
                    else skip_out[oc] = 8'(acc_s);
                end
            end
        end
    endgenerate

    // ── Residual add + output ────────────────────────────────────────────
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            for (int i = 0; i < OUT_CH; i++)
                y_out[i] <= 8'sd0;
            y_valid <= 1'b0;
        end else begin
            y_valid <= conv2_valid;
            if (conv2_valid) begin
                for (int i = 0; i < OUT_CH; i++) begin
                    int sum_r;
                    sum_r = int'(gelu2_out[i]) + int'(skip_out[i]);
                    if (sum_r > 127) y_out[i] <= 8'sd127;
                    else if (sum_r < -128) y_out[i] <= -8'sd128;
                    else y_out[i] <= 8'(sum_r);
                end
            end
        end
    end

endmodule
