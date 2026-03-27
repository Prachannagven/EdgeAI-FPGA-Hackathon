#!/usr/bin/env bash
# ============================================================================
# sim_avg_pool_tb.sh — Compile and run the avg_pool testbench
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$PWD"

SIM_NAME="tb_avg_pool_sim"

echo "══════════════════════════════════════════════════════"
echo "  AvgPool Testbench — Compile & Simulate"
echo "══════════════════════════════════════════════════════"

mkdir -p tb/test_tcn

# ── Step 1: Compile RTL + testbench ──────────────────────
echo "[1/3] Compiling RTL..."
xvlog -sv \
    rtl_final/pkg/nn_pkg.sv \
    rtl_final/blocks/avg_pool.sv \
    tb/blocks/tb_avg_pool.sv \
    2>&1 | tee tb/test_tcn/xvlog_avg_pool.log

# ── Step 2: Elaborate ─────────────────────────────────────
echo "[2/3] Elaborating..."
xelab -debug typical -s "$SIM_NAME" work.tb_avg_pool 2>&1 | tee tb/test_tcn/xelab_avg_pool.log

# ── Step 3: Simulate ──────────────────────────────────────
echo "[3/3] Running simulation..."
xsim "$SIM_NAME" -runall 2>&1 | tee tb/test_tcn/avg_pool_sim.log

echo ""
echo "Done."