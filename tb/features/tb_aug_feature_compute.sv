// ============================================================================
// tb_aug_feature_compute.sv — Testbench for aug_feature_compute module
// ============================================================================
// Tests the augmented feature computation:
// - Push samples into circular buffer
// - Trigger inference when buffer is full
// - Verify computed features (calendar, delta, lag, stats)
// - Verify TCN stream output
// ============================================================================

module tb_aug_feature_compute;

    localparam int T_LEN = 64;
    localparam int AUG_DIM = 24;

    logic clk;
    logic rst_n;

    logic                    push_valid;
    logic signed [15:0]      push_data;

    logic [7:0]  ts_month;
    logic [7:0]  ts_day;
    logic [7:0]  ts_hour;
    logic [7:0]  ts_minute;
    logic [7:0]  ts_dow;
    logic [7:0]  ts_week;

    logic        trigger;
    logic        clear_buffer;
    logic        busy;
    logic        done;
    logic signed [15:0] aug_data [AUG_DIM];
    logic        x_valid;
    logic signed [15:0] x_data;
    logic [6:0] fill_count;

    aug_feature_compute #(
        .T_LEN(T_LEN),
        .AUG_DIM(AUG_DIM),
        .IN_FRAC(12),
        .AUG_FRAC(11)
    ) dut (
        .clk,
        .rst_n,
        .push_valid,
        .push_data,
        .ts_month,
        .ts_day,
        .ts_hour,
        .ts_minute,
        .ts_dow,
        .ts_week,
        .trigger,
        .clear_buffer,
        .busy,
        .done,
        .aug_data,
        .x_valid,
        .x_data,
        .fill_count
    );

    always #5 clk = ~clk;

    int errors = 0;
    int passed = 0;
    int done_count = 0;
    int xv_count = 0;
    logic signed [15:0] stream_samples [T_LEN];

    // Monitor done and x_valid pulses concurrently
    always @(posedge clk) begin
        if (done) done_count++;
        if (x_valid) begin
            if (xv_count < T_LEN) stream_samples[xv_count] = x_data;
            xv_count++;
        end
    end

    initial begin
        clk = 0;
        rst_n = 0;
        push_valid = 0;
        push_data = 0;
        ts_month = 1;
        ts_day = 15;
        ts_hour = 12;
        ts_minute = 30;
        ts_dow = 2;
        ts_week = 10;
        trigger = 0;
        clear_buffer = 0;

        repeat (20) @(posedge clk);
        rst_n = 1;
        repeat (10) @(posedge clk);

        // ── Test 1: Fill buffer ──────────────────────────────────────
        $display("=== Test 1: Fill buffer with 64 samples ===");
        for (int i = 0; i < T_LEN; i++) begin
            push_valid = 1;
            push_data = signed'(16'(i * 100));
            @(posedge clk);
        end
        push_valid = 0;
        repeat (5) @(posedge clk);

        $display("Buffer fill_count = %d (expected 64)", fill_count);
        if (fill_count == 64) begin
            $display("PASS: fill_count"); passed++;
        end else begin
            $display("FAIL: fill_count=%0d", fill_count); errors++;
        end

        // ── Test 2: Trigger and wait for completion ──────────────────
        $display("\n=== Test 2: Trigger inference ===");
        done_count = 0;
        xv_count = 0;
        trigger = 1;
        @(posedge clk);
        trigger = 0;

        // Wait for done (total latency ~212 cycles, use 400 margin)
        for (int i = 0; i < 400; i++) begin
            @(posedge clk);
            if (done_count > 0) break;
        end

        if (done_count > 0) begin
            $display("PASS: done pulse received"); passed++;
        end else begin
            $display("FAIL: done not received"); errors++;
        end

        // ── Test 3: Check TCN stream output ──────────────────────────
        $display("\n=== Test 3: TCN stream output ===");
        if (xv_count == T_LEN) begin
            $display("PASS: x_valid pulsed %0d times (expected %0d)", xv_count, T_LEN);
            passed++;
            // Verify ordering: oldest→newest = 0,100,200,...,6300
            begin
                int stream_errors;
                stream_errors = 0;
                for (int i = 0; i < T_LEN; i++) begin
                    if (stream_samples[i] !== signed'(16'(i * 100))) begin
                        if (stream_errors < 5)
                            $display("  MISMATCH stream[%0d]=%0d expected=%0d",
                                     i, stream_samples[i], i*100);
                        stream_errors++;
                    end
                end
                if (stream_errors == 0) begin
                    $display("PASS: stream data matches expected order"); passed++;
                end else begin
                    $display("FAIL: %0d stream mismatches", stream_errors); errors++;
                end
            end
        end else begin
            $display("FAIL: x_valid count=%0d expected %0d", xv_count, T_LEN);
            errors++;
        end

        // ── Test 4: Check aug_data features ──────────────────────────
        $display("\n=== Test 4: Augmented features ===");
        // Calendar features: month=1 → LUT_MONTH_SIN[0] = 1024
        if (aug_data[0] == 16'sd1024) begin
            $display("PASS: aug_data[0] (month_sin) = %0d", aug_data[0]); passed++;
        end else begin
            $display("FAIL: aug_data[0]=%0d expected=1024", aug_data[0]); errors++;
        end
        // DOW=2 → LUT_DOW_SIN[2] = 1997
        if (aug_data[4] == 16'sd1997) begin
            $display("PASS: aug_data[4] (dow_sin) = %0d", aug_data[4]); passed++;
        end else begin
            $display("FAIL: aug_data[4]=%0d expected=1997", aug_data[4]); errors++;
        end
        // Print all features for reference
        for (int i = 0; i < AUG_DIM; i++)
            $display("  aug_data[%0d] = %0d (0x%04h)", i, $signed(aug_data[i]), aug_data[i]);

        $display("\n=== Summary: passed=%0d errors=%0d ===", passed, errors);
        if (errors == 0) $display("All tests passed!");
        $finish;
    end

    initial begin
        #200_000_000;
        $display("TIMEOUT");
        $finish;
    end

endmodule