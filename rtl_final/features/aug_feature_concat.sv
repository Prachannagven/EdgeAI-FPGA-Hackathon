// ============================================================================
// aug_feature_concat.sv — Rescale and concatenate TCN pool output + aug features
// ============================================================================
// Implements the concat step from TCNN_lite quantised inference:
//   pool_out (C channels, Q{POOL_FRAC}) → rescale to Q{CONCAT_FRAC}
//   aug_in   (AUG_DIM channels, Q{AUG_FRAC}) → rescale to Q{CONCAT_FRAC}
//   output   (C + AUG_DIM channels, Q{CONCAT_FRAC})
//
// Timing: 1-cycle combinational rescale, registered output.
//   pool_valid pulse captured, aug_data assumed stable, y_valid next cycle.
//
// In deployment, aug_data[24] is loaded by the PS/AXI before each inference.
// ============================================================================

module aug_feature_concat
    import nn_pkg::*;
#(
    parameter int C          = 64,     // TCN output channels
    parameter int AUG_DIM    = 24,     // augmented feature count
    parameter int POOL_FRAC  = 15,     // pool output Q-format
    parameter int AUG_FRAC   = 11,     // augmented feature Q-format
    parameter int CONCAT_FRAC= 11      // output Q-format (for FNN input)
)(
    input  logic clk,
    input  logic rst_n,

    // ── TCN pool output ─────────────────────────────────────────────
    input  logic                    pool_valid,
    input  logic signed [15:0]      pool_data [C],

    // ── Augmented features (externally provided, stable when pool_valid) ──
    input  logic signed [15:0]      aug_data [AUG_DIM],

    // ── Concatenated output ─────────────────────────────────────────
    output logic                    y_valid,
    output logic signed [15:0]      y_data [C + AUG_DIM]
);

    localparam int D_OUT = C + AUG_DIM;
    localparam int POOL_SHIFT = POOL_FRAC - CONCAT_FRAC;
    localparam int AUG_SHIFT  = AUG_FRAC  - CONCAT_FRAC;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            y_valid <= 1'b0;
            for (int i = 0; i < D_OUT; i++) y_data[i] <= '0;
        end else begin
            y_valid <= 1'b0;
            if (pool_valid) begin
                // Rescale pool channels to CONCAT_FRAC
                for (int i = 0; i < C; i++) begin
                    if (POOL_SHIFT > 0)
                        y_data[i] <= sat16(48'(signed'(pool_data[i])) >>> POOL_SHIFT);
                    else if (POOL_SHIFT < 0)
                        y_data[i] <= sat16(48'(signed'(pool_data[i])) <<< (-POOL_SHIFT));
                    else
                        y_data[i] <= pool_data[i];
                end
                // Rescale aug channels to CONCAT_FRAC
                for (int i = 0; i < AUG_DIM; i++) begin
                    if (AUG_SHIFT > 0)
                        y_data[C + i] <= sat16(48'(signed'(aug_data[i])) >>> AUG_SHIFT);
                    else if (AUG_SHIFT < 0)
                        y_data[C + i] <= sat16(48'(signed'(aug_data[i])) <<< (-AUG_SHIFT));
                    else
                        y_data[C + i] <= aug_data[i];
                end
                y_valid <= 1'b1;
            end
        end
    end

endmodule
