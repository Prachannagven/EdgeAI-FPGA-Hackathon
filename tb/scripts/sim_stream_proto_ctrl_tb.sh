#!/usr/bin/env bash
# ============================================================================
# sim_stream_proto_ctrl_tb.sh — Compile and run the stream_proto_ctrl testbench
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$PWD"

SIM_NAME="tb_stream_proto_ctrl_sim"

echo "══════════════════════════════════════════════════════"
echo "  Stream Proto Ctrl Testbench — Compile & Simulate"
echo "══════════════════════════════════════════════════════"

# ── Step 1: Compile RTL + testbench ──────────────────────
echo "[1/3] Compiling RTL..."
xvlog -sv \
    rtl_final/top/stream_proto_ctrl.sv \
    tb/top/tb_stream_proto_ctrl.sv \
    2>&1 | tee tb/top/xvlog_stream.log

# ── Step 2: Elaborate ─────────────────────────────────────
echo "[2/3] Elaborating..."
xelab -debug typical -s "$SIM_NAME" work.tb_stream_proto_ctrl 2>&1 | tee tb/top/xelab_stream.log

# ── Step 3: Simulate ──────────────────────────────────────
echo "[3/3] Running simulation..."
xsim "$SIM_NAME" -runall 2>&1 | tee tb/top/stream_proto_ctrl_sim.log

echo ""
echo "Done."