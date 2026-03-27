# PS UART0 AXI Bridge (ZedBoard)

`uart_axi_bridge.c` is a bare-metal PS app for Zynq that:
- receives commands over PS UART,
- talks to PL `system_top` through AXI-Lite registers,
- reports status/timing/results back over UART.

## What It Controls

AXI register map (from `rtl/top/axi_lite_ctrl.sv`):
- `0x00` `CTRL`:
  - bit0 = start inference
  - bit1 = push sample
  - bit2 = clear buffer (added for full replace flow)
- `0x04` `STATUS`: bit0 busy, bit1 done, bits[7:2] fill_count
- `0x08` `SAMPLE_IN` (int16)
- `0x0C` `TIMESTAMP`
- `0x10` `TIMESTAMP2`
- `0x14..` augmented feature readback
- `0x74..` inference results

## Build/Run (Vitis bare-metal)

1. Create a standalone application for your Zynq PS domain.
2. Add `ps/uart_axi_bridge.c` to sources.
3. Ensure BSP has:
   - `xuartps.h`
   - `xil_io.h`
   - `xtime_l.h`
4. Confirm macros:
   - `UART_DEVICE_ID` (default `XPAR_XUARTPS_0_DEVICE_ID`)
   - `PL_AXI_BASEADDR` (default `0x43C00000`, adjust to your Vivado address map)
5. Program bitstream + run ELF.
6. Open serial terminal at `115200 8N1`.

## UART Commands

- `HELP`
- `STATUS`
- `SETTS <month> <day> <hour> <minute> <dow> <week>`
- `PUSH <sample_int16>`
- `CLEARBUF`
- `REPLACE64 <s0> ... <s63>`
- `RUN`
- `WAIT [timeout_ms]`
- `READRES`
- `READAUG`
- `INFER64 <s0> ... <s63>`

`REPLACE64` and `INFER64` provide full-buffer overwrite from PS over AXI-Lite.

## Notes

- If your board routes USB-UART to UART1, compile with:
  - `-DUART_DEVICE_ID=XPAR_XUARTPS_1_DEVICE_ID`
- Inference timing is measured on PS using `XTime_GetTime` during `WAIT`.
