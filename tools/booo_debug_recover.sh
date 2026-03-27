#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
XSCT="/tools/Xilinx/Vitis/2019.2/bin/xsct"
HWSERVER="/tools/Xilinx/Vitis/2019.2/bin/hw_server"

cd "$ROOT_DIR"

echo "[1/4] Reset stale hw_server processes"
pkill -9 -f 'hw_server|loader -exec hw_server' >/dev/null 2>&1 || true

echo "[2/4] Start clean hw_server on tcp::3121"
nohup "$HWSERVER" -s tcp::3121 >/tmp/hw_server_clean.log 2>&1 &
sleep 2

if ! ss -ltnp | grep -q ':3121'; then
  echo "ERROR: hw_server failed to bind tcp::3121"
  echo "Check /tmp/hw_server_clean.log"
  exit 1
fi

echo "[3/4] Check JTAG target health"
cat >/tmp/xsct_jtag_state_now.tcl <<'EOF'
connect -url tcp:127.0.0.1:3121
puts "JT=[jtag targets]"
puts "TT=[targets]"
exit
EOF
JTAG_STATE="$($XSCT /tmp/xsct_jtag_state_now.tcl 2>&1)"
echo "$JTAG_STATE"

if echo "$JTAG_STATE" | grep -q 'AP transaction error'; then
  echo "ERROR: DAP AP transaction error persists."
  echo "Board-side reset/power-cycle is required before booo can be downloaded."
  exit 2
fi

if ! echo "$JTAG_STATE" | grep -q 'Cortex-A9'; then
  echo "ERROR: Cortex-A9 target is not visible in XSCT target list."
  echo "Recover board/JTAG first (power-cycle board, then re-run this script)."
  exit 3
fi

echo "[4/4] Program bitstream and run booo.elf"
cat >/tmp/booo_dbg_direct_app.tcl <<'EOF'
connect -url tcp:127.0.0.1:3121
jtag targets 1
fpga -file vivado/out/edgeai_zed.bit
targets -set -filter {name =~ "*Cortex-A9*#0"}
rst -processor
after 500
dow vitis/workspace/booo/Debug/booo.elf
con
exit
EOF
"$XSCT" /tmp/booo_dbg_direct_app.tcl

echo "DONE: booo.elf launched."
echo "Now run: .venv/bin/python tools/fpga_uart_runner.py --port /dev/ttyACM0 --smoke-only"
