#!/usr/bin/env bash
# ============================================================================
# sim_spi_slave_tb.sh — Compile and run the spi_slave testbench
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$PWD"

TB_NAME="tb_spi_slave"
SIM_NAME="tb_spi_slave_sim"

echo "══════════════════════════════════════════════════════"
echo "  SPI Slave Testbench — Compile & Simulate"
echo "══════════════════════════════════════════════════════"

# ── Step 1: Compile RTL + testbench ──────────────────────
echo "[1/3] Compiling RTL..."
xvlog -sv \
    rtl_final/primitives/spi_slave.sv \
    tb/primitives/tb_spi_slave.sv \
    2>&1 | tee tb/primitives/xvlog.log

# ── Step 2: Elaborate ─────────────────────────────────────
echo "[2/3] Elaborating..."
xelab -debug typical -s "$SIM_NAME" work.tb_spi_slave 2>&1 | tee tb/primitives/xelab.log

# ── Step 3: Simulate ──────────────────────────────────────
echo "[3/3] Running simulation..."
xsim "$SIM_NAME" -runall 2>&1 | tee tb/primitives/spi_slave_sim.log

echo ""
echo "Done."