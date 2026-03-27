// ============================================================================
// system_top_spi.sv — Top-level for SPI-connected RPi ↔ FPGA inference
// ============================================================================
// Pin budget: 6 total
//   clk        — 100 MHz oscillator (Y9 on ZedBoard)
//   rst_n      — active-low reset  (BTNC / T18 on ZedBoard)
//   spi_sclk   — SPI clock from RPi  (Pmod JB1)
//   spi_mosi   — SPI data in         (Pmod JB2)
//   spi_miso   — SPI data out        (Pmod JB3)
//   spi_cs_n   — SPI chip select     (Pmod JB4)
//
// Hierarchy:
//   system_top_spi
//     └─ spi_slave          (SPI ↔ 64-bit word framing)
//     └─ system_top_stream_pl (stream_proto_ctrl → inference pipeline)
// ============================================================================

module system_top_spi #(
    parameter int D_OUT = 7,
    parameter int N_PAR = 8,

    parameter bit USE_INTERNAL_WEIGHT_MEM  = 1'b1,
    parameter bit USE_BANKED_TCN_WEIGHT_MEM = 1'b0,
    parameter     WEIGHT_HEX_DIR  = "",
    parameter     TCN_BANK_HEX_DIR = ""
)(
    input  logic clk,
    input  logic rst_n,

    // ── SPI pins (directly to RPi GPIO header) ──────────────────────
    input  logic spi_sclk,
    input  logic spi_mosi,
    output logic spi_miso,
    input  logic spi_cs_n
);

    // ── Wires between SPI slave and inference system ─────────────────
    logic        in_valid;
    logic [63:0] in_data;

    logic                    pred_valid;
    logic [16*D_OUT-1:0]    pred_stream;
    logic [47:0]            pred_timestamp;

    // ── SPI slave: RPi SPI ↔ 64-bit word framing ────────────────────
    spi_slave #(
        .D_OUT (D_OUT)
    ) u_spi (
        .clk            (clk),
        .rst_n          (rst_n),
        .spi_sclk       (spi_sclk),
        .spi_mosi        (spi_mosi),
        .spi_miso        (spi_miso),
        .spi_cs_n        (spi_cs_n),
        .in_valid        (in_valid),
        .in_data         (in_data),
        .pred_valid      (pred_valid),
        .pred_stream     (pred_stream),
        .pred_timestamp  (pred_timestamp)
    );

    // ── Inference pipeline (stream_proto_ctrl → TCN → FNN) ──────────
    system_top_stream_pl #(
        .D_OUT                    (D_OUT),
        .N_PAR                    (N_PAR),
        .USE_INTERNAL_WEIGHT_MEM  (USE_INTERNAL_WEIGHT_MEM),
        .USE_BANKED_TCN_WEIGHT_MEM(USE_BANKED_TCN_WEIGHT_MEM),
        .WEIGHT_HEX_DIR          (WEIGHT_HEX_DIR),
        .TCN_BANK_HEX_DIR        (TCN_BANK_HEX_DIR)
    ) u_inference (
        .clk            (clk),
        .rst_n          (rst_n),
        .in_valid        (in_valid),
        .in_data         (in_data),
        .start           (pred_valid),
        .pred_stream     (pred_stream),
        .pred_timestamp  (pred_timestamp)
    );

endmodule
