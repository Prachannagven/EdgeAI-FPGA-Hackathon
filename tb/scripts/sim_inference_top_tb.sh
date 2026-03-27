#!/usr/bin/env bash
# ============================================================================
# sim_inference_top_tb.sh — Compile and run the inference_top testbench
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$PWD"

SIM_NAME="tb_inference_top_sim"

echo "══════════════════════════════════════════════════════"
echo "  Inference Top Testbench — Compile & Simulate"
echo "══════════════════════════════════════════════════════"

# ── Step 1: Compile RTL + testbench ──────────────────────
echo "[1/3] Compiling RTL..."
xvlog -sv \
    rtl_final/pkg/nn_pkg.sv \
    rtl_final/primitives/mac.sv \
    rtl_final/primitives/mac_array.sv \
    rtl_final/blocks/avg_pool.sv \
    rtl_final/blocks/linear_layer.sv \
    rtl_final/neural/temporal_block_fast.sv \
    rtl_final/neural/temporal_block_rt.sv \
    rtl_final/neural/tcn_backbone_shared.sv \
    rtl_final/neural/fnn_head.sv \
    rtl_final/features/aug_feature_concat.sv \
    rtl_final/top/inference_top.sv \
    tb/top/tb_inference_top.sv \
    2>&1 | tee tb/test_inference/xvlog.log

# ── Step 2: Elaborate ─────────────────────────────────────
echo "[2/3] Elaborating..."
xelab -debug typical -s "$SIM_NAME" work.tb_inference_top 2>&1 | tee tb/test_inference/xelab.log

# ── Step 3: Simulate ──────────────────────────────────────
echo "[3/3] Running simulation..."
xsim "$SIM_NAME" -runall 2>&1 | tee tb/test_inference/inference_sim.log

echo ""
echo "Done."