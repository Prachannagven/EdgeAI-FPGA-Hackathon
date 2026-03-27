#!/usr/bin/env bash
# ============================================================================
# sim_linear_layer_tb.sh — Compile and run the linear_layer testbench
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$PWD"

SIM_NAME="tb_linear_layer_sim"

echo "══════════════════════════════════════════════════════"
echo "  Linear Layer Testbench — Compile & Simulate"
echo "══════════════════════════════════════════════════════"

# Create test dir if needed
mkdir -p tb/test_linear

# Generate test vectors if not exist
if [ ! -f "tb/test_linear/input_small.hex" ]; then
    echo "[INFO] Generating linear layer test vectors..."
    python3 tb/test_linear/gen_linear_vectors.py
fi

# ── Step 1: Compile RTL + testbench ──────────────────────
echo "[1/3] Compiling RTL..."
xvlog -sv \
    rtl_final/pkg/nn_pkg.sv \
    rtl_final/primitives/mac.sv \
    rtl_final/blocks/linear_layer.sv \
    tb/blocks/tb_linear_layer.sv \
    2>&1 | tee tb/test_linear/xvlog.log

# ── Step 2: Elaborate ─────────────────────────────────────
echo "[2/3] Elaborating..."
xelab -debug typical -s "$SIM_NAME" work.tb_linear_layer 2>&1 | tee tb/test_linear/xelab.log

# ── Step 3: Simulate ──────────────────────────────────────
echo "[3/3] Running simulation..."
xsim "$SIM_NAME" -runall 2>&1 | tee tb/test_linear/linear_layer_sim.log

echo ""
echo "Done."