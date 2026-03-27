// ============================================================================
// spi_slave.sv — SPI Mode 0 slave, 64-bit word framing
// ============================================================================
// Receives 8+ bytes from an SPI master (RPi) and emits a 64-bit word with a
// one-cycle in_valid pulse.  Simultaneously shifts out the latest prediction
// on MISO so the master can read results during any transaction.
//
// Protocol:
//   - SPI Mode 0: CPOL=0, CPHA=0 (sample on rising SCLK, change on falling)
//   - Each CS_n-low session: first 64 MOSI bits → in_data[63:0] (MSB first)
//   - On CS_n rising edge (after ≥64 clocks): pulse in_valid
//   - MISO output (loaded on CS_n falling):
//       bit[167]     = has_prediction flag
//       bit[166:160] = 0 (padding)
//       bit[159:48]  = pred_stream[111:0]
//       bit[47:0]    = pred_timestamp[47:0]
//     Total: 168 bits = 21 bytes.  Master reads as many as it needs.
//
// Clocking:
//   All SPI inputs are double-FF synchronised to clk (100 MHz).
//   Works reliably with SPI clocks up to ~4 MHz.
// ============================================================================

module spi_slave #(
    parameter int D_OUT = 7
)(
    input  logic        clk,
    input  logic        rst_n,

    // ── Raw SPI pins (directly from RPi) ─────────────────────────────
    input  logic        spi_sclk,
    input  logic        spi_mosi,
    output logic        spi_miso,
    input  logic        spi_cs_n,

    // ── To stream_proto_ctrl ─────────────────────────────────────────
    output logic        in_valid,
    output logic [63:0] in_data,

    // ── From stream_proto_ctrl (prediction results) ──────────────────
    input  logic                    pred_valid,     // 'start' pulse
    input  logic [16*D_OUT-1:0]    pred_stream,
    input  logic [47:0]            pred_timestamp
);

    // ── CDC: double-FF synchronisers ─────────────────────────────────
    logic [2:0] sclk_sr;
    logic [2:0] cs_n_sr;
    logic [1:0] mosi_sr;

    always_ff @(posedge clk) begin
        sclk_sr <= {sclk_sr[1:0], spi_sclk};
        cs_n_sr <= {cs_n_sr[1:0], spi_cs_n};
        mosi_sr <= {mosi_sr[0],   spi_mosi};
    end

    wire sclk_rise = sclk_sr[1] & ~sclk_sr[2];
    wire sclk_fall = ~sclk_sr[1] & sclk_sr[2];
    wire cs_fall   = ~cs_n_sr[1] & cs_n_sr[2];
    wire cs_rise   = cs_n_sr[1] & ~cs_n_sr[2];
    wire cs_active = ~cs_n_sr[1];

    // ── RX: MOSI → 64-bit shift register ────────────────────────────
    logic [63:0] rx_shift;
    logic [7:0]  bit_cnt;

    // ── TX: prediction → MISO shift register (168 bits) ─────────────
    localparam int TX_BITS = 168;   // 21 bytes
    logic [TX_BITS-1:0] tx_shift;

    // ── Prediction latch ─────────────────────────────────────────────
    logic                    has_pred;
    logic [16*D_OUT-1:0]    pred_latch;
    logic [47:0]            ts_latch;

    // MISO driven from MSB of TX shift register (combinational from FF)
    assign spi_miso = cs_active ? tx_shift[TX_BITS-1] : 1'b0;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rx_shift   <= '0;
            bit_cnt    <= '0;
            in_valid   <= 1'b0;
            in_data    <= '0;
            tx_shift   <= '0;
            has_pred   <= 1'b0;
            pred_latch <= '0;
            ts_latch   <= '0;
        end else begin
            in_valid <= 1'b0;

            // Latch new prediction when inference completes
            if (pred_valid) begin
                has_pred   <= 1'b1;
                pred_latch <= pred_stream;
                ts_latch   <= pred_timestamp;
            end

            // CS_n falling edge: load TX shift register, reset bit counter
            if (cs_fall) begin
                tx_shift <= {has_pred, 7'b0, pred_latch, ts_latch};
                bit_cnt  <= '0;
            end

            // SCLK rising edge: sample MOSI into RX shift register
            if (cs_active && sclk_rise) begin
                rx_shift <= {rx_shift[62:0], mosi_sr[1]};
                bit_cnt  <= bit_cnt + 8'd1;
            end

            // SCLK falling edge: advance TX shift register
            if (cs_active && sclk_fall) begin
                tx_shift <= {tx_shift[TX_BITS-2:0], 1'b0};
            end

            // CS_n rising edge: if we got ≥64 bits, emit the word
            if (cs_rise && bit_cnt >= 8'd64) begin
                in_data  <= rx_shift;
                in_valid <= 1'b1;
                // Clear prediction-ready flag (master has read it)
                has_pred <= 1'b0;
            end
        end
    end

endmodule
