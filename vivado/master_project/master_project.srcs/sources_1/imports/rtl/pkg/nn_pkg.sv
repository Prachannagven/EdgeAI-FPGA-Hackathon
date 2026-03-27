// ============================================================================
// nn_pkg.sv — Shared types and utility functions for INT16 inference
// ============================================================================
// Import with: import nn_pkg::*;
//
// Quantisation conventions (matches quantize_tcnlite.py):
//   Activations : INT16, symmetric, per-layer frac_bits
//   Weights     : INT16, symmetric, per-layer frac_bits
//   Biases      : INT32, at frac_bits = in_frac + w_frac
//   Accumulator : 48-bit  (matches DSP48E1 native P-port width)
//   Requant     : shift = in_frac + w_frac - out_frac
//                 q_round_shift_sat16(acc, shift)  ← use this everywhere
//                 implements (acc + (1 << (shift-1))) >>> shift
//
// Weight memory convention:
//   Each layer's weights live in a dedicated weight_bram instance.
//   The PS loads weights via AXI4-Lite → axi_lite_weight_loader → BRAM Port A.
//   The PL inference engine reads from BRAM Port B.
//   No weights should appear as top-level module ports in block-level RTL.
//
// Contents:
//   sat8()                — Clamp 48-bit signed to INT8  [-128, 127]
//   sat16()               — Clamp 48-bit signed to INT16 [-32768, 32767]
//   q_shift_sat8()        — Truncating right-shift + sat8  (internal use)
//   q_shift_sat16()       — Truncating right-shift + sat16 (internal use)
//   q_round_shift_sat8()  — Rounding right-shift + sat8
//   q_round_shift_sat16() — Rounding right-shift + sat16  ← primary requant
// ============================================================================

package nn_pkg;

    // ── INT8 Saturation ──────────────────────────────────────────────────
    // Accepts 48-bit input to accommodate DSP48E1 accumulator outputs.
    function automatic logic signed [7:0] sat8(input logic signed [47:0] v);
        if (v > 48'sd127)       return 8'sd127;
        else if (v < -48'sd128) return -8'sd128;
        else                    return v[7:0];
    endfunction

    // ── INT16 Saturation ─────────────────────────────────────────────────
    function automatic logic signed [15:0] sat16(input logic signed [47:0] v);
        if (v > 48'sd32767)       return 16'sd32767;
        else if (v < -48'sd32768) return -16'sd32768;
        else                      return v[15:0];
    endfunction

    // ── Truncating right-shift + INT8 saturation ─────────────────────────
    function automatic logic signed [7:0] q_shift_sat8(
        input logic signed [47:0] v,
        input int unsigned frac_bits
    );
        return sat8(v >>> frac_bits);
    endfunction

    // ── Truncating right-shift + INT16 saturation ────────────────────────
    function automatic logic signed [15:0] q_shift_sat16(
        input logic signed [47:0] v,
        input int unsigned frac_bits
    );
        return sat16(v >>> frac_bits);
    endfunction

    // ── Rounding right-shift + INT8 saturation ───────────────────────────
    // Matches Python: (acc + (1 << (shift-1))) >> shift
    function automatic logic signed [7:0] q_round_shift_sat8(
        input logic signed [47:0] v,
        input int unsigned frac_bits
    );
        logic signed [47:0] rounded;
        rounded = (frac_bits == 0) ? v : v + (48'(1) <<< (frac_bits - 1));
        return sat8(rounded >>> frac_bits);
    endfunction

    // ── Rounding right-shift + INT16 saturation ──────────────────────────
    // Primary requantization function for TCNN_lite inference pipeline.
    // shift = in_frac + w_frac - out_frac  (computed by quantize_tcnlite.py)
    function automatic logic signed [15:0] q_round_shift_sat16(
        input logic signed [47:0] v,
        input int unsigned frac_bits
    );
        logic signed [47:0] rounded;
        rounded = (frac_bits == 0) ? v : v + (48'(1) <<< (frac_bits - 1));
        return sat16(rounded >>> frac_bits);
    endfunction

endpackage
