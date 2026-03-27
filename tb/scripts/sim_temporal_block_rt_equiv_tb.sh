#!/usr/bin/env bash
# ============================================================================
# sim_temporal_block_rt_equiv_tb.sh — Compare flat and banked memory serving
# around temporal_block_rt using Block 0 golden output as input stimulus.
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

SIM_NAME="tb_temporal_block_rt_equiv_sim"

echo "══════════════════════════════════════════════════════"
echo "  temporal_block_rt Equivalence Testbench"
echo "══════════════════════════════════════════════════════"

if [ ! -f "tb/golden/spi_eval/b1_c1_w.hex.b0" ]; then
    echo "[INFO] Generating banked TCN HEX files from spi_eval assets..."
    python3 tb/golden/gen_banked_hex.py --input-dir tb/golden/spi_eval
fi

echo "[1/3] Compiling RTL..."
xvlog -sv \
    rtl_final/pkg/nn_pkg.sv \
    rtl_final/primitives/mac.sv \
    rtl_final/primitives/mac_array.sv \
    rtl_final/neural/temporal_block_fast.sv \
    rtl_final/neural/temporal_block_rt.sv \
    tb/neural/tb_temporal_block_rt_equiv.sv \
    2>&1 | tail -5

echo "[2/3] Elaborating..."
xelab -debug typical -s "$SIM_NAME" work.tb_temporal_block_rt_equiv 2>&1 | tail -5

echo "[3/3] Running simulation..."
xsim "$SIM_NAME" -runall
