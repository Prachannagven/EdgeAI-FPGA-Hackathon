#!/usr/bin/env bash
# ============================================================================
# sim_spi_tb_banked.sh — Compile and run the SPI-top testbench using banked
# TCN weight memories to prove behavioral equivalence against the flat-memory
# implementation.
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$PWD"

SIM_NAME="tb_system_top_spi_banked_sim"

echo "══════════════════════════════════════════════════════"
echo "  SPI Top Testbench (Banked TCN Weights)"
echo "══════════════════════════════════════════════════════"

if [ ! -f "tb/golden/spi_eval/stream_words.hex" ]; then
    echo "[INFO] Generating SPI golden vectors..."
    python3 tb/golden/gen_spi_vectors.py
fi

if [ ! -f "tb/golden/spi_eval/b0_c1_w.hex.b0" ]; then
    echo "[INFO] Generating banked TCN HEX files from spi_eval assets..."
    python3 tb/golden/gen_banked_hex.py --input-dir tb/golden/spi_eval
fi

echo "[1/3] Compiling RTL..."
xvlog -sv -d TB_BANKED_WEIGHTS \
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

echo "[2/3] Elaborating..."
xelab -debug typical -s "$SIM_NAME" work.tb_system_top_spi 2>&1 | tail -5

echo "[3/3] Running simulation..."
xsim "$SIM_NAME" -runall 2>&1 | tee "tb/golden/spi_eval/sim_output_banked.log"

echo ""
echo "Done. Log saved to tb/golden/spi_eval/sim_output_banked.log"