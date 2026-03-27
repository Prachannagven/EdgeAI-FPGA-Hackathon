#!/usr/bin/env bash
# ============================================================================
# sim_aug_feature_compute_tb.sh — Compile and run the aug_feature_compute testbench
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$PWD"

SIM_NAME="tb_aug_feature_compute_sim"

echo "══════════════════════════════════════════════════════"
echo "  Aug Feature Compute Testbench — Compile & Simulate"
echo "══════════════════════════════════════════════════════"

# ── Step 1: Compile RTL + testbench ──────────────────────
echo "[1/3] Compiling RTL..."
xvlog -sv \
    rtl_final/features/aug_feature_compute.sv \
    tb/features/tb_aug_feature_compute.sv \
    2>&1 | tee tb/features/xvlog.log

# ── Step 2: Elaborate ─────────────────────────────────────
echo "[2/3] Elaborating..."
xelab -debug typical -s "$SIM_NAME" work.tb_aug_feature_compute 2>&1 | tee tb/features/xelab.log

# ── Step 3: Simulate ──────────────────────────────────────
echo "[3/3] Running simulation..."
xsim "$SIM_NAME" -runall 2>&1 | tee tb/features/aug_feature_compute_sim.log

echo ""
echo "Done."