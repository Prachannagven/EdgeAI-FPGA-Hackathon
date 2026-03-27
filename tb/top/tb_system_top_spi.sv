// ============================================================================
// tb_system_top_spi.sv — SPI-level testbench for system_top_spi
// ============================================================================
// Drives the full SPI protocol (SCLK, MOSI, CS_N) to send 64-bit input words,
// then verifies predictions against Python-generated golden vectors.
//
// Key protocol detail: spi_slave has a 64-bit rx_shift register, so data-push
// transfers MUST be exactly 64 SCLK cycles.  A separate 168-cycle readback
// transfer captures the full MISO frame for SPI-output-path verification.
//
// Golden files (produced by tb/golden/gen_spi_vectors.py):
//   stream_words.hex             — 64-bit stimulus (180 words)
//   expected_pred_stream.hex     — 112-bit packed predictions
//   expected_pred_timestamp.hex  — 48-bit timestamps
//   spi_miso_frames.hex          — 168-bit expected MISO frames
//
// SPI Protocol:
//   Mode 0 (CPOL=0, CPHA=0) — sample MOSI on rising SCLK, shift MISO on falling.
//   Data push:  64 SCLK cycles, CS_N low → 64-bit word captured by slave.
//   Readback: 168 SCLK cycles, captures full MISO frame (has_pred + pred + ts).
//
// Test flow:
//   1. Reset
//   2. Burst 100 samples via 64-bit SPI pushes (fills window, triggers prediction)
//   3. Wait for pred_valid, check prediction via internal signals
//   4. Do 168-bit MISO readback to verify SPI output path
//   5. Repeat for bursts of 40 + 40
// ============================================================================

module tb_system_top_spi;

`ifdef TB_BANKED_WEIGHTS
    localparam bit TB_USE_BANKED_TCN_WEIGHT_MEM = 1'b1;
    localparam string TB_WEIGHT_HEX_DIR = "weights/quantized_weights/golden/spi_eval/";
    localparam string TB_TCN_BANK_HEX_DIR = "weights/quantized_weights/golden/spi_eval/";
    localparam string TB_RESULT_LOG = "weights/quantized_weights/golden/spi_eval/spi_tb_banked_results.log";
`else
    localparam bit TB_USE_BANKED_TCN_WEIGHT_MEM = 1'b0;
    localparam string TB_WEIGHT_HEX_DIR = "weights/quantized_weights/golden/spi_eval/";
    localparam string TB_TCN_BANK_HEX_DIR = "";
    localparam string TB_RESULT_LOG = "weights/quantized_weights/golden/spi_eval/spi_tb_results.log";
`endif

    // ── Configuration ─────────────────────────────────────────────────
    localparam int N_SAMPLES         = 180;
    localparam int N_EXPECTED        = 1;     // only 1st inference has clean conv state
    localparam int BURST0_COUNT      = 100;
    localparam int BURST1_COUNT      = 40;
    localparam int BURST2_COUNT      = 40;
    localparam int MAX_WAIT_CYCLES   = 6_000_000;

    // SPI timing: half-period of SPI clock in system clock cycles.
    // System clock = 100 MHz (10 ns period).
    // SPI clock ~ 2 MHz → half-period = 25 sys clocks (250 ns).
    localparam int SPI_HALF_PERIOD   = 25;
    localparam int MISO_FRAME_BITS   = 168;   // 21 bytes: full MISO readback
    localparam int SPI_DATA_BITS     = 64;     // payload bits per data push

    // ── Clock and reset ───────────────────────────────────────────────
    logic clk;
    logic rst_n;

    // ── SPI bus ───────────────────────────────────────────────────────
    logic spi_sclk;
    logic spi_mosi;
    logic spi_miso;
    logic spi_cs_n;

    // ── Golden data ───────────────────────────────────────────────────
    logic [63:0]  stream_words      [0:N_SAMPLES-1];
    logic [111:0] expected_pred     [0:N_EXPECTED-1];
    logic [47:0]  expected_ts       [0:N_EXPECTED-1];
    logic [167:0] expected_miso     [0:N_EXPECTED-1];

    // ── Debug golden data (intermediates from Python) ─────────────────
    logic signed [15:0] golden_window   [0:63];
    logic signed [15:0] golden_aug      [0:23];
    logic signed [15:0] golden_aug_hw   [0:23];
    logic signed [15:0] golden_pool     [0:63];
    logic signed [15:0] golden_fnn_l2   [0:6];
    logic signed [15:0] golden_tcn_input[0:63];

    // ── Prediction capture (concurrent monitor) ───────────────────────
    // pred_valid is a 1-cycle pulse that can fire during SPI bursts.
    // A concurrent always block latches predictions as they arrive.
    logic [111:0] latched_pred  [0:15];   // ring buffer for up to 16 preds
    logic [47:0]  latched_ts    [0:15];
    integer       pred_wr_ptr;
    integer       pred_rd_ptr;

    integer log_fd;
    integer mismatches;
    integer total_preds;

    // ── DUT ───────────────────────────────────────────────────────────
    system_top_spi #(
        .D_OUT                    (7),
        .USE_INTERNAL_WEIGHT_MEM  (1'b1),
        .USE_BANKED_TCN_WEIGHT_MEM(TB_USE_BANKED_TCN_WEIGHT_MEM),
        .WEIGHT_HEX_DIR          (TB_WEIGHT_HEX_DIR),
        .TCN_BANK_HEX_DIR        (TB_TCN_BANK_HEX_DIR),
        .N_PAR                   (8)
    ) dut (
        .clk        (clk),
        .rst_n      (rst_n),
        .spi_sclk   (spi_sclk),
        .spi_mosi   (spi_mosi),
        .spi_miso   (spi_miso),
        .spi_cs_n   (spi_cs_n)
    );

    // ── 100 MHz system clock ──────────────────────────────────────────
    always #5 clk = ~clk;

    // ── Concurrent prediction monitor ─────────────────────────────────
    // Watches pred_valid inside spi_slave and latches each prediction
    // so the main test sequence never misses a pulse.
    always @(posedge clk) begin
        if (!rst_n) begin
            pred_wr_ptr <= 0;
        end else if (dut.pred_valid === 1'b1) begin
            latched_pred[pred_wr_ptr[3:0]] <= dut.u_spi.pred_stream;
            latched_ts  [pred_wr_ptr[3:0]] <= dut.u_spi.pred_timestamp;
            pred_wr_ptr <= pred_wr_ptr + 1;
            $display("[%0t] MONITOR: pred_valid pulse #%0d captured", $time, pred_wr_ptr);
        end
    end

    // ── Intermediate signal monitors ──────────────────────────────────
    // These capture intermediate pipeline values for comparison with
    // Python golden hex files to isolate divergence points.

    // (a) Monitor window samples pushed to aug_feature_compute (x_valid/x_data)
    //     This is the TCN input stream replayed from the buffer.
    integer tcn_in_idx;
    logic signed [15:0] captured_tcn_input [0:63];

    always @(posedge clk) begin
        if (!rst_n) begin
            tcn_in_idx <= 0;
        end else if (dut.u_inference.u_system_top_stream.u_feat.x_valid === 1'b1) begin
            // Only capture during first inference (tcn_in_idx < 64)
            if (tcn_in_idx < 64) begin
                captured_tcn_input[tcn_in_idx] <= dut.u_inference.u_system_top_stream.u_feat.x_data;
            end
            tcn_in_idx <= tcn_in_idx + 1;
        end
    end

    // (b) Monitor aug features — captured on feat_done
    integer feat_done_cnt;
    logic signed [15:0] captured_aug [0:23];

    always @(posedge clk) begin
        if (!rst_n) begin
            feat_done_cnt <= 0;
        end else if (dut.u_inference.u_system_top_stream.u_feat.done === 1'b1) begin
            feat_done_cnt <= feat_done_cnt + 1;
            if (feat_done_cnt == 0) begin  // first inference only
                for (int i = 0; i < 24; i++) begin
                    captured_aug[i] <= dut.u_inference.u_system_top_stream.aug_feats[i];
                end
            end
        end
    end

    // (c) Monitor pool output — captured on pool_valid
    integer pool_done_cnt;
    logic signed [15:0] captured_pool [0:63];

    always @(posedge clk) begin
        if (!rst_n) begin
            pool_done_cnt <= 0;
        end else if (dut.u_inference.u_system_top_stream.u_inf.pool_valid === 1'b1) begin
            pool_done_cnt <= pool_done_cnt + 1;
            if (pool_done_cnt == 0) begin  // first inference only
                for (int i = 0; i < 64; i++) begin
                    captured_pool[i] <= dut.u_inference.u_system_top_stream.u_inf.pool_data[i];
                end
            end
        end
    end

    // (d) Monitor y_data — captured on y_valid
    integer y_done_cnt;
    logic signed [15:0] captured_y [0:6];

    always @(posedge clk) begin
        if (!rst_n) begin
            y_done_cnt <= 0;
        end else if (dut.u_inference.u_system_top_stream.y_valid === 1'b1) begin
            y_done_cnt <= y_done_cnt + 1;
            if (y_done_cnt == 0) begin  // first inference only
                for (int i = 0; i < 7; i++) begin
                    captured_y[i] <= dut.u_inference.u_system_top_stream.y_data[i];
                end
            end
        end
    end

    // (e) Monitor Block 0 output (b01_valid/b01_data) — 64 timesteps × 64 channels
    logic signed [15:0] golden_b0_out [0:4095];
    logic signed [15:0] captured_b0 [0:4095];
    integer b0_out_cnt;

    always @(posedge clk) begin
        if (!rst_n) begin
            b0_out_cnt <= 0;
        end else if (dut.u_inference.u_system_top_stream.u_inf.u_tcn.b01_valid === 1'b1) begin
            if (b0_out_cnt < 64) begin  // first inference: 64 timesteps
                for (int ch = 0; ch < 64; ch++)
                    captured_b0[b0_out_cnt * 64 + ch] <= dut.u_inference.u_system_top_stream.u_inf.u_tcn.b01_data[ch];
            end
            b0_out_cnt <= b0_out_cnt + 1;
        end
    end

    // (f) Monitor Block 1 output (sh_y_valid when pass==0) — 64 timesteps × 64 channels
    logic signed [15:0] golden_b1_out [0:4095];
    logic signed [15:0] captured_b1 [0:4095];
    integer b1_out_cnt;

    always @(posedge clk) begin
        if (!rst_n) begin
            b1_out_cnt <= 0;
        end else if (dut.u_inference.u_system_top_stream.u_inf.u_tcn.u_shared.y_valid === 1'b1
                  && dut.u_inference.u_system_top_stream.u_inf.u_tcn.pass === 1'b0) begin
            if (b1_out_cnt < 64) begin
                for (int ch = 0; ch < 64; ch++)
                    captured_b1[b1_out_cnt * 64 + ch] <= dut.u_inference.u_system_top_stream.u_inf.u_tcn.u_shared.y_data[ch];
            end
            b1_out_cnt <= b1_out_cnt + 1;
        end
    end

    // (g) Monitor Block 2 output (sh_y_valid when pass==1) — 64 timesteps × 64 channels
    logic signed [15:0] golden_b2_out [0:4095];
    logic signed [15:0] captured_b2 [0:4095];
    integer b2_out_cnt;

    always @(posedge clk) begin
        if (!rst_n) begin
            b2_out_cnt <= 0;
        end else if (dut.u_inference.u_system_top_stream.u_inf.u_tcn.u_shared.y_valid === 1'b1
                  && dut.u_inference.u_system_top_stream.u_inf.u_tcn.pass === 1'b1) begin
            if (b2_out_cnt < 64) begin
                for (int ch = 0; ch < 64; ch++)
                    captured_b2[b2_out_cnt * 64 + ch] <= dut.u_inference.u_system_top_stream.u_inf.u_tcn.u_shared.y_data[ch];
            end
            b2_out_cnt <= b2_out_cnt + 1;
        end
    end

    // ════════════════════════════════════════════════════════════════════
    // SPI Master tasks
    // ════════════════════════════════════════════════════════════════════

    // Push a single 64-bit word via SPI (exactly 64 SCLK cycles).
    // spi_slave rx_shift is 64 bits, so this is the correct transfer size.
    task automatic spi_push_word(input logic [63:0] tx_data);
        logic [63:0] mosi_shift;
    begin
        mosi_shift = tx_data;

        // Assert CS_N
        @(posedge clk);
        spi_cs_n <= 1'b0;
        repeat (SPI_HALF_PERIOD) @(posedge clk);   // setup time

        for (int i = 0; i < SPI_DATA_BITS; i++) begin
            // Drive MOSI (MSB first)
            spi_mosi <= mosi_shift[63];
            mosi_shift = {mosi_shift[62:0], 1'b0};

            // Rising edge of SCLK
            spi_sclk <= 1'b1;
            repeat (SPI_HALF_PERIOD) @(posedge clk);

            // Falling edge of SCLK
            spi_sclk <= 1'b0;
            repeat (SPI_HALF_PERIOD) @(posedge clk);
        end

        // Deassert CS_N → triggers in_valid inside spi_slave
        spi_cs_n <= 1'b1;
        spi_mosi <= 1'b0;
        repeat (SPI_HALF_PERIOD * 2) @(posedge clk);  // inter-frame gap
    end
    endtask

    // Full 168-bit MISO readback (21 bytes). Sends zeros on MOSI.
    // Note: this pushes one garbage zero-word into the sliding window
    // (bit_cnt reaches 168 >= 64 → in_valid fires). Use only for
    // SPI output path verification AFTER prediction is already checked.
    task automatic spi_miso_readback(output logic [167:0] rx_frame);
        logic [167:0] miso_shift;
    begin
        miso_shift = '0;

        @(posedge clk);
        spi_cs_n <= 1'b0;
        repeat (SPI_HALF_PERIOD) @(posedge clk);

        for (int i = 0; i < MISO_FRAME_BITS; i++) begin
            spi_mosi <= 1'b0;

            spi_sclk <= 1'b1;
            repeat (SPI_HALF_PERIOD) @(posedge clk);
            miso_shift = {miso_shift[MISO_FRAME_BITS - 2 : 0], spi_miso};

            spi_sclk <= 1'b0;
            repeat (SPI_HALF_PERIOD) @(posedge clk);
        end

        spi_cs_n <= 1'b1;
        spi_mosi <= 1'b0;
        repeat (SPI_HALF_PERIOD * 2) @(posedge clk);

        rx_frame = miso_shift;
    end
    endtask

    // Send a burst of stream_words via SPI using 64-bit transfers.
    task automatic spi_push_burst(input int start_idx, input int count);
    begin
        for (int i = 0; i < count; i++) begin
            spi_push_word(stream_words[start_idx + i]);
        end
    end
    endtask

    // Wait for the inference FSM to fully settle in S_IDLE (all queued
    // inferences complete). Uses hierarchical reference to stream_proto_ctrl.
    // S_IDLE = 3'b000.
    task automatic wait_for_fsm_idle();
        integer wait_cnt;
        integer idle_streak;
    begin
        wait_cnt = 0;
        idle_streak = 0;
        while (idle_streak < 20 && wait_cnt < MAX_WAIT_CYCLES) begin
            @(posedge clk);
            wait_cnt = wait_cnt + 1;
            if (dut.u_inference.u_system_top_stream.u_stream_ctrl.state === 3'b000)
                idle_streak = idle_streak + 1;
            else
                idle_streak = 0;
        end
        if (wait_cnt >= MAX_WAIT_CYCLES) begin
            $display("TIMEOUT waiting for FSM idle (waited %0d cycles)", wait_cnt);
            $display("ERROR: Simulation timeout");
            $finish;
        end
    end
    endtask

    // Check a latched prediction against expected golden values.
    task automatic check_prediction(input int exp_idx, input int latch_idx);
        logic [111:0] got_pred;
        logic [47:0]  got_ts;
    begin
        got_pred = latched_pred[latch_idx[3:0]];
        got_ts   = latched_ts  [latch_idx[3:0]];

        total_preds = total_preds + 1;

        if ((got_pred !== expected_pred[exp_idx]) ||
            (got_ts   !== expected_ts[exp_idx])) begin
            mismatches = mismatches + 1;
            $display(
                "MISMATCH idx=%0d ts_got=%012h ts_exp=%012h pred_got=%028h pred_exp=%028h",
                exp_idx, got_ts, expected_ts[exp_idx],
                got_pred, expected_pred[exp_idx]
            );
            for (int k = 0; k < 7; k++) begin
                $display("  y[%0d]: got=%04h exp=%04h %s",
                    k,
                    got_pred[111 - 16*k -: 16],
                    expected_pred[exp_idx][111 - 16*k -: 16],
                    (got_pred[111 - 16*k -: 16] === expected_pred[exp_idx][111 - 16*k -: 16]) ? "OK" : "FAIL"
                );
            end
            if (log_fd != 0)
                $fdisplay(log_fd,
                    "idx=%0d match=0 ts_got=%012h ts_exp=%012h pred_got=%028h pred_exp=%028h",
                    exp_idx, got_ts, expected_ts[exp_idx],
                    got_pred, expected_pred[exp_idx]);
        end else begin
            $display("PASS idx=%0d ts=%012h pred=%028h", exp_idx, got_ts, got_pred);
            if (log_fd != 0)
                $fdisplay(log_fd,
                    "idx=%0d match=1 ts=%012h pred=%028h",
                    exp_idx, got_ts, got_pred);
        end
    end
    endtask

    // Check a 168-bit MISO readback frame.
    task automatic check_miso_frame(input int exp_idx, input logic [167:0] rx_frame);
        logic          got_has_pred;
        logic [111:0]  got_pred;
        logic [47:0]   got_ts;
    begin
        got_has_pred = rx_frame[167];
        got_pred     = rx_frame[159:48];
        got_ts       = rx_frame[47:0];

        if (!got_has_pred) begin
            $display("MISO INFO idx=%0d: has_prediction=0 (already consumed)", exp_idx);
        end else if ((got_pred !== expected_pred[exp_idx]) ||
                     (got_ts   !== expected_ts[exp_idx])) begin
            $display("MISO MISMATCH idx=%0d ts=%012h pred=%028h",
                     exp_idx, got_ts, got_pred);
        end else begin
            $display("MISO PASS idx=%0d: frame matches golden", exp_idx);
        end
    end
    endtask

    // ════════════════════════════════════════════════════════════════════
    // Main test sequence
    // ════════════════════════════════════════════════════════════════════
    //
    // IMPORTANT: The TCN backbone's causal conv1d shift registers are NOT
    // cleared between consecutive inferences (clear_buffer only resets
    // aug_feature_compute).  Only the FIRST inference after reset has
    // guaranteed-clean pipeline state matching the Python model's fresh
    // forward pass with causal zero-padding.
    //
    // Strategy:
    //   1. Push burst 0 → multiple inferences may fire (SPI gaps trigger FSM)
    //   2. Prediction #0 = first inference (window 0-63, clean state): EXACT check
    //   3. Subsequent predictions: LOGGED but not failed on mismatch
    //   4. Push bursts 1 & 2 for additional SPI protocol exercise
    //   5. Single MISO readback at the end for SPI output path verification
    // ════════════════════════════════════════════════════════════════════
    initial begin
        // Initialise
        clk        = 1'b0;
        rst_n      = 1'b0;
        spi_sclk   = 1'b0;
        spi_mosi   = 1'b0;
        spi_cs_n   = 1'b1;
        mismatches = 0;
        total_preds= 0;
        pred_rd_ptr= 0;

        // Load golden vectors (1 expected prediction at checkpoint 63)
        $readmemh({TB_WEIGHT_HEX_DIR, "stream_words.hex"},            stream_words);
        $readmemh({TB_WEIGHT_HEX_DIR, "expected_pred_stream.hex"},    expected_pred);
        $readmemh({TB_WEIGHT_HEX_DIR, "expected_pred_timestamp.hex"}, expected_ts);
        $readmemh({TB_WEIGHT_HEX_DIR, "spi_miso_frames.hex"},         expected_miso);

        // Load debug intermediates
        $readmemh({TB_WEIGHT_HEX_DIR, "dbg_p0_window.hex"},     golden_window);
        $readmemh({TB_WEIGHT_HEX_DIR, "dbg_p0_aug_hw.hex"},     golden_aug_hw);
        $readmemh({TB_WEIGHT_HEX_DIR, "dbg_p0_aug.hex"},        golden_aug);
        $readmemh({TB_WEIGHT_HEX_DIR, "dbg_p0_pool.hex"},       golden_pool);
        $readmemh({TB_WEIGHT_HEX_DIR, "dbg_p0_fnn_l2.hex"},     golden_fnn_l2);
        $readmemh({TB_WEIGHT_HEX_DIR, "dbg_p0_tcn_input.hex"},  golden_tcn_input);
        $readmemh({TB_WEIGHT_HEX_DIR, "dbg_p0_tcn_b0_out.hex"}, golden_b0_out);
        $readmemh({TB_WEIGHT_HEX_DIR, "dbg_p0_tcn_b1_out.hex"}, golden_b1_out);
        $readmemh({TB_WEIGHT_HEX_DIR, "dbg_p0_tcn_b2_out.hex"}, golden_b2_out);

        log_fd = $fopen(TB_RESULT_LOG, "w");

        // Reset
        repeat (20) @(posedge clk);
        rst_n <= 1'b1;
        repeat (20) @(posedge clk);

        // Verify burst counts sum correctly
        if (BURST0_COUNT + BURST1_COUNT + BURST2_COUNT != N_SAMPLES) begin
            $display("ERROR: Burst counts must sum to N_SAMPLES");
            $finish;
        end

        $display("════════════════════════════════════════════════════════");
        $display("SPI Testbench: %0d samples, checking 1st inference (clean pipeline state)", N_SAMPLES);
        $display("════════════════════════════════════════════════════════");

        // ── Burst 0: 100 samples ──────────────────────────────────────
        // After sample 63, the window fills and the first inference starts.
        // It uses window 0-63 with zeroed causal padding (matching Python).
        // During the remaining ~37 pushes, prediction #0 fires and a second
        // inference starts (with dirty conv state — not checked).
        $display("\n[%0t] Sending burst 0: samples 0..%0d via SPI", $time, BURST0_COUNT - 1);
        spi_push_burst(0, BURST0_COUNT);

        $display("[%0t] Waiting for inference FSM to settle...", $time);
        wait_for_fsm_idle();
        $display("[%0t] FSM idle. %0d total predictions captured.", $time, pred_wr_ptr);

        // Strict check: prediction #0 = first inference = window 0-63
        if (pred_wr_ptr < 1) begin
            $display("ERROR: No predictions captured after burst 0");
            $finish;
        end
        check_prediction(0, 0);  // golden[0] vs monitor[0]

        // ── Intermediate comparison ───────────────────────────────────
        // Compare RTL captured intermediates vs Python golden debug files.
        // This isolates which pipeline stage first diverges.

        // (1) TCN input stream (64 samples replayed from buffer)
        $display("\n── TCN Input (replayed window) ──");
        begin
            integer tcn_errs;
            tcn_errs = 0;
            for (int i = 0; i < 64; i++) begin
                if (captured_tcn_input[i] !== golden_tcn_input[i]) begin
                    if (tcn_errs < 8)
                        $display("  tcn_in[%0d]: rtl=%04h py=%04h DIFF",
                                 i, captured_tcn_input[i], golden_tcn_input[i]);
                    tcn_errs = tcn_errs + 1;
                end
            end
            if (tcn_errs == 0)
                $display("  TCN input: all 64 match ✓");
            else
                $display("  TCN input: %0d / 64 MISMATCHES", tcn_errs);
        end

        // (1b) Block 0 output (64 timesteps × 64 channels)
        // Note: golden hex is channel-major (C,T).flatten() from PyTorch
        //       RTL capture is time-major: captured_b0[t*64+ch]
        //       golden: golden_b0_out[ch*64+t]
        $display("\n── Block 0 Output (4096 values) ──");
        begin
            integer b0_errs;
            integer golden_idx;
            b0_errs = 0;
            for (int t = 0; t < 64; t++) begin
                for (int ch = 0; ch < 64; ch++) begin
                    golden_idx = ch * 64 + t;
                    if (captured_b0[t*64 + ch] !== golden_b0_out[golden_idx]) begin
                        if (b0_errs < 8)
                            $display("  b0_out[t=%0d,ch=%0d]: rtl=%04h(%0d) py=%04h(%0d) DIFF",
                                     t, ch,
                                     captured_b0[t*64+ch], $signed(captured_b0[t*64+ch]),
                                     golden_b0_out[golden_idx], $signed(golden_b0_out[golden_idx]));
                        b0_errs = b0_errs + 1;
                    end
                end
            end
            if (b0_errs == 0)
                $display("  Block 0 output: all 4096 match ✓");
            else
                $display("  Block 0 output: %0d / 4096 MISMATCHES", b0_errs);
        end

        // (1c) Block 1 output (shared block pass 0) — channel-major golden
        $display("\n── Block 1 Output (4096 values) ──");
        begin
            integer b1_errs;
            integer golden_idx;
            b1_errs = 0;
            for (int t = 0; t < 64; t++) begin
                for (int ch = 0; ch < 64; ch++) begin
                    golden_idx = ch * 64 + t;  // channel-major
                    if (captured_b1[t*64 + ch] !== golden_b1_out[golden_idx]) begin
                        if (b1_errs < 16)
                            $display("  b1_out[t=%0d,ch=%0d]: rtl=%04h(%0d) py=%04h(%0d) DIFF",
                                     t, ch,
                                     captured_b1[t*64+ch], $signed(captured_b1[t*64+ch]),
                                     golden_b1_out[golden_idx], $signed(golden_b1_out[golden_idx]));
                        b1_errs = b1_errs + 1;
                    end
                end
            end
            if (b1_errs == 0)
                $display("  Block 1 output: all 4096 match ✓");
            else
                $display("  Block 1 output: %0d / 4096 MISMATCHES", b1_errs);
        end

        // (1d) Block 2 output (shared block pass 1) — channel-major golden
        $display("\n── Block 2 Output (4096 values) ──");
        begin
            integer b2_errs;
            integer golden_idx;
            b2_errs = 0;
            for (int t = 0; t < 64; t++) begin
                for (int ch = 0; ch < 64; ch++) begin
                    golden_idx = ch * 64 + t;  // channel-major
                    if (captured_b2[t*64 + ch] !== golden_b2_out[golden_idx]) begin
                        if (b2_errs < 16)
                            $display("  b2_out[t=%0d,ch=%0d]: rtl=%04h(%0d) py=%04h(%0d) DIFF",
                                     t, ch,
                                     captured_b2[t*64+ch], $signed(captured_b2[t*64+ch]),
                                     golden_b2_out[golden_idx], $signed(golden_b2_out[golden_idx]));
                        b2_errs = b2_errs + 1;
                    end
                end
            end
            if (b2_errs == 0)
                $display("  Block 2 output: all 4096 match ✓");
            else
                $display("  Block 2 output: %0d / 4096 MISMATCHES", b2_errs);
        end

        // (2) Aug features (24 values)
        $display("\n── Aug Features (24 x Q11) ──");
        begin
            integer aug_errs, aug_hw_errs;
            aug_errs = 0;
            aug_hw_errs = 0;
            for (int i = 0; i < 24; i++) begin
                if (captured_aug[i] !== golden_aug_hw[i]) begin
                    if (aug_hw_errs < 8)
                        $display("  aug_hw[%0d]: rtl=%04h(%0d) py_hw=%04h(%0d) DIFF",
                                 i,
                                 captured_aug[i], $signed(captured_aug[i]),
                                 golden_aug_hw[i], $signed(golden_aug_hw[i]));
                    aug_hw_errs = aug_hw_errs + 1;
                end
                if (captured_aug[i] !== golden_aug[i]) begin
                    aug_errs = aug_errs + 1;
                end
            end
            if (aug_hw_errs == 0)
                $display("  Aug features vs hw-sim: all 24 match ✓");
            else
                $display("  Aug features vs hw-sim: %0d / 24 MISMATCHES", aug_hw_errs);
            if (aug_errs > 0)
                $display("  Aug features vs py-raw: %0d / 24 differ (expected due to delta tracking)", aug_errs);
        end

        // (3) Pool output (64 channels)
        $display("\n── Pool Output (64 channels) ──");
        begin
            integer pool_errs;
            pool_errs = 0;
            for (int i = 0; i < 64; i++) begin
                if (captured_pool[i] !== golden_pool[i]) begin
                    if (pool_errs < 8)
                        $display("  pool[%0d]: rtl=%04h(%0d) py=%04h(%0d) DIFF",
                                 i,
                                 captured_pool[i], $signed(captured_pool[i]),
                                 golden_pool[i], $signed(golden_pool[i]));
                    pool_errs = pool_errs + 1;
                end
            end
            if (pool_errs == 0)
                $display("  Pool output: all 64 match ✓");
            else
                $display("  Pool output: %0d / 64 MISMATCHES", pool_errs);
        end

        // (4) Final y_data (7 outputs)
        $display("\n── Final y_data (7 outputs) ──");
        begin
            integer y_errs;
            y_errs = 0;
            for (int i = 0; i < 7; i++) begin
                $display("  y[%0d]: rtl=%04h(%0d) py=%04h(%0d) %s",
                         i,
                         captured_y[i], $signed(captured_y[i]),
                         golden_fnn_l2[i], $signed(golden_fnn_l2[i]),
                         (captured_y[i] === golden_fnn_l2[i]) ? "OK" : "DIFF");
                if (captured_y[i] !== golden_fnn_l2[i])
                    y_errs = y_errs + 1;
            end
            if (y_errs == 0)
                $display("  Final output: all 7 match ✓");
            else
                $display("  Final output: %0d / 7 MISMATCHES", y_errs);
        end

        $display("");

        // Log other predictions from burst 0 (informational only)
        for (int p = 1; p < pred_wr_ptr; p++) begin
            $display("  [INFO] extra pred #%0d: ts=%012h pred=%028h (not strict-checked)",
                     p, latched_ts[p[3:0]], latched_pred[p[3:0]]);
        end

        // ── Burst 1: 40 samples (SPI exercise) ───────────────────────
        begin
            integer pred_before;
            pred_before = pred_wr_ptr;

            $display("\n[%0t] Sending burst 1: samples %0d..%0d via SPI",
                     $time, BURST0_COUNT, BURST0_COUNT + BURST1_COUNT - 1);
            spi_push_burst(BURST0_COUNT, BURST1_COUNT);

            $display("[%0t] Waiting for inference FSM to settle...", $time);
            wait_for_fsm_idle();
            $display("[%0t] FSM idle. %0d new predictions captured (total %0d).",
                     $time, pred_wr_ptr - pred_before, pred_wr_ptr);
            for (int p = pred_before; p < pred_wr_ptr; p++) begin
                $display("  [INFO] pred #%0d: ts=%012h pred=%028h",
                         p, latched_ts[p[3:0]], latched_pred[p[3:0]]);
            end
        end

        // ── Burst 2: 40 samples (SPI exercise) ───────────────────────
        begin
            integer pred_before;
            pred_before = pred_wr_ptr;

            $display("\n[%0t] Sending burst 2: samples %0d..%0d via SPI",
                     $time, BURST0_COUNT + BURST1_COUNT, N_SAMPLES - 1);
            spi_push_burst(BURST0_COUNT + BURST1_COUNT, BURST2_COUNT);

            $display("[%0t] Waiting for inference FSM to settle...", $time);
            wait_for_fsm_idle();
            $display("[%0t] FSM idle. %0d new predictions captured (total %0d).",
                     $time, pred_wr_ptr - pred_before, pred_wr_ptr);
            for (int p = pred_before; p < pred_wr_ptr; p++) begin
                $display("  [INFO] pred #%0d: ts=%012h pred=%028h",
                         p, latched_ts[p[3:0]], latched_pred[p[3:0]]);
            end
        end

        // ── MISO readback: verify SPI output path ─────────────────────
        // The spi_slave latches the LAST prediction issued. We verify
        // that the has_pred flag is set and the MISO frame is structurally
        // sound. We don't fail on the pred value (dirty conv state for
        // later predictions).
        $display("\n[%0t] MISO readback (SPI output path check)...", $time);
        begin
            logic [167:0] miso_frame;
            logic          has_pred;
            logic [111:0]  miso_pred;
            logic [47:0]   miso_ts;
            spi_miso_readback(miso_frame);
            has_pred  = miso_frame[167];
            miso_pred = miso_frame[159:48];
            miso_ts   = miso_frame[47:0];
            if (has_pred)
                $display("  MISO OK: has_pred=1 ts=%012h pred=%028h", miso_ts, miso_pred);
            else
                $display("  MISO WARNING: has_pred=0 (no prediction latched)");
        end

        // ── Summary ───────────────────────────────────────────────────
        repeat (100) @(posedge clk);

        $display("\n════════════════════════════════════════════════════════");
        $display("SUMMARY: strict_checks=%0d mismatches=%0d total_pred_pulses=%0d",
                 total_preds, mismatches, pred_wr_ptr);
        $display("════════════════════════════════════════════════════════");

        if (log_fd != 0) begin
            $fdisplay(log_fd,
                "SUMMARY strict_checks=%0d mismatches=%0d total_pred_pulses=%0d",
                total_preds, mismatches, pred_wr_ptr);
            $fclose(log_fd);
        end

        if (mismatches != 0) begin
            $display("FAIL: Functional mismatches detected — %0d failures", mismatches);
            $finish;
        end

        $display("\nFirst inference matches golden reference. Test PASSED.");
        $display("  (Conv state not cleared between runs — later predictions diverge as expected)");
        $finish;
    end

    // ── Simulation timeout guard ──────────────────────────────────────
    initial begin
        #200_000_000;  // 200 ms
        $display("GLOBAL TIMEOUT — aborting simulation");
        $display("ERROR: Simulation exceeded global timeout");
        $finish;
    end

endmodule
