// ============================================================================
// causal_conv1d.sv — Parameterised Causal 1D Convolution (INT8)
// ============================================================================
// Implements Conv1d with left-only padding for causal (no future leakage).
//
// PyTorch equivalent:
//   pad = (kernel_size - 1) * dilation
//   conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
//   out  = conv(x)[:, :, :-pad]        # trim right
//
// On FPGA:
//   - Per input channel: shift register of depth (K-1)*D holding past samples
//   - Each output channel: MAC over K*IN_CH taps + bias
//   - Output quantisation: acc >>> FRAC_BITS, saturate to INT8
//
// Interface:
//   Streaming — one time-step per clock (all IN_CH values presented in parallel).
//   Output appears 1 cycle after input (registered accumulator + quantise).
//   No "warm-up" delay: shift registers start zeroed, matching left-pad behavior.
//
// Parameters:
//   IN_CH      : input channels   (3 for block 0, 16 for blocks 1,2)
//   OUT_CH     : output channels  (16)
//   K          : kernel size      (3)
//   DIL        : dilation         (1, 2, 4)
//   FRAC_BITS  : right-shift for output quantisation
// ============================================================================

module causal_conv1d #(
    parameter int IN_CH     = 3,
    parameter int OUT_CH    = 16,
    parameter int K         = 3,
    parameter int DIL       = 1,
    parameter int FRAC_BITS = 7
)(
    input  logic                        clk,
    input  logic                        rst_n,

    // Input: IN_CH values per timestep
    input  logic signed [7:0]           x_in  [IN_CH],
    input  logic                        x_valid,

    // Weights: [OUT_CH][IN_CH][K] — loaded at boot, constant during inference
    input  logic signed [7:0]           weight [OUT_CH][IN_CH][K],
    input  logic signed [7:0]           bias   [OUT_CH],

    // Output: OUT_CH values per timestep
    output logic signed [7:0]           y_out  [OUT_CH],
    output logic                        y_valid
);

    // ── Shift register depth ─────────────────────────────────────────────
    // For causal conv: we need taps at delays 0, DIL, 2*DIL, ..., (K-1)*DIL
    // Total shift register depth = (K-1) * DIL
    localparam int SR_DEPTH = (K - 1) * DIL;

    // Shift registers: one per input channel, depth SR_DEPTH
    // sr[ch][0] = most recent (1 cycle ago), sr[ch][SR_DEPTH-1] = oldest
    logic signed [7:0] sr [IN_CH][SR_DEPTH];

    // Current input + shift register gives us K taps per channel
    // tap[0] = x_in (current), tap[1] = sr[ch][DIL-1], tap[2] = sr[ch][2*DIL-1], ...

    // ── Shift register update ────────────────────────────────────────────
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            for (int c = 0; c < IN_CH; c++)
                for (int d = 0; d < SR_DEPTH; d++)
                    sr[c][d] <= 8'sd0;
        end else if (x_valid) begin
            for (int c = 0; c < IN_CH; c++) begin
                // Shift everything down by 1
                for (int d = SR_DEPTH - 1; d > 0; d--)
                    sr[c][d] <= sr[c][d-1];
                sr[c][0] <= x_in[c];
            end
        end
    end

    // ── Tap extraction ───────────────────────────────────────────────────
    // tap[ch][ki] = sample at delay ki*DIL from current input
    // tap[ch][0] = current x_in[ch]
    // tap[ch][ki] = sr[ch][ki*DIL - 1]  for ki > 0
    logic signed [7:0] taps [IN_CH][K];

    always_comb begin
        for (int c = 0; c < IN_CH; c++) begin
            taps[c][0] = x_in[c];
            for (int ki = 1; ki < K; ki++)
                taps[c][ki] = sr[c][ki * DIL - 1];
        end
    end

    // ── MAC: compute all output channels in parallel ─────────────────────
    // acc[oc] = bias[oc] + Σ_{ic,ki} weight[oc][ic][ki] * taps[ic][ki]
    logic signed [31:0] acc [OUT_CH];

    always_comb begin
        for (int oc = 0; oc < OUT_CH; oc++) begin
            acc[oc] = 32'(bias[oc]);
            for (int ic = 0; ic < IN_CH; ic++)
                for (int ki = 0; ki < K; ki++)
                    acc[oc] = acc[oc] + 32'(weight[oc][ic][ki]) * 32'(taps[ic][ki]);
        end
    end

    // ── Output quantisation & registration ───────────────────────────────
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            for (int oc = 0; oc < OUT_CH; oc++)
                y_out[oc] <= 8'sd0;
            y_valid <= 1'b0;
        end else begin
            y_valid <= x_valid;
            if (x_valid) begin
                for (int oc = 0; oc < OUT_CH; oc++) begin
                    logic signed [31:0] shifted;
                    shifted = acc[oc] >>> FRAC_BITS;
                    if (shifted > 127)
                        y_out[oc] <= 8'sd127;
                    else if (shifted < -128)
                        y_out[oc] <= -8'sd128;
                    else
                        y_out[oc] <= 8'(shifted);
                end
            end
        end
    end

endmodule
