#!/usr/bin/env bash
# ============================================================================
# sim_mac_tb.sh — Compile and run the MAC testbench
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$PWD"

SIM_NAME="tb_mac_sim"

echo "══════════════════════════════════════════════════════"
echo "  MAC Testbench — Compile & Simulate"
echo "══════════════════════════════════════════════════════"

# Create test dir if needed
mkdir -p tb/test_mac

# Generate test vectors if not exist
if [ ! -f "tb/test_mac/a_values.hex" ]; then
    echo "[INFO] Generating MAC test vectors..."
    python3 tb/test_mac/gen_mac_vectors.py
fi

# ── Step 1: Compile RTL + testbench ──────────────────────
echo "[1/3] Compiling RTL..."
xvlog -sv \
    rtl_final/pkg/nn_pkg.sv \
    rtl_final/primitives/mac.sv \
    tb/primitives/tb_mac.sv \
    2>&1 | tee tb/test_mac/xvlog.log

# ── Step 2: Elaborate ─────────────────────────────────────
echo "[2/3] Elaborating..."
xelab -debug typical -s "$SIM_NAME" work.tb_mac 2>&1 | tee tb/test_mac/xelab.log

# ── Step 3: Simulate ──────────────────────────────────────
echo "[3/3] Running simulation..."
xsim "$SIM_NAME" -runall 2>&1 | tee tb/test_mac/mac_sim.log

echo ""
echo "Done."