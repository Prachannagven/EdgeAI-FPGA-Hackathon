#!/usr/bin/env bash
# ============================================================================
# sim_spi_tb.sh — Compile and run the SPI-top testbench using Xilinx xsim
# ============================================================================
# Usage:
#   cd EdgeAI-FPGA-Hackathon
#   bash tb/scripts/sim_spi_tb.sh
#
# Prerequisites:
#   - Vivado/xsim on PATH (source settings64.sh)
#   - Golden vectors generated: python3 tb/golden/gen_spi_vectors.py
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$PWD"

SIM_NAME="tb_system_top_spi_sim"

echo "══════════════════════════════════════════════════════"
echo "  SPI Top Testbench — Compile & Simulate"
echo "══════════════════════════════════════════════════════"

# Check golden vectors exist
if [ ! -f "tb/golden/spi_eval/stream_words.hex" ]; then
    echo "[INFO] Generating golden SPI test vectors..."
    python3 tb/golden/gen_spi_vectors.py
fi

# ── Step 1: Compile all RTL sources + testbench ─────────────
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
    rtl_final/features/aug_feature_compute.sv \
    rtl_final/top/inference_top.sv \
    rtl_final/top/stream_proto_ctrl.sv \
    rtl_final/top/system_top_stream.sv \
    rtl_final/top/system_top_stream_pl.sv \
    rtl_final/primitives/spi_slave.sv \
    rtl_final/top/system_top_spi.sv \
    tb/top/tb_system_top_spi.sv \
    2>&1 | tail -5

# ── Step 2: Elaborate ───────────────────────────────────────
echo "[2/3] Elaborating..."
xelab -debug typical -s "$SIM_NAME" work.tb_system_top_spi 2>&1 | tail -5

# ── Step 3: Simulate ────────────────────────────────────────
echo "[3/3] Running simulation..."
xsim "$SIM_NAME" -runall 2>&1 | tee "tb/golden/spi_eval/sim_output.log"

echo ""
echo "Done. Log saved to tb/golden/spi_eval/sim_output.log"
