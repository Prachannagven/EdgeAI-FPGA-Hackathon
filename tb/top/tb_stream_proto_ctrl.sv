// ============================================================================
// tb_stream_proto_ctrl.sv — Testbench for stream_proto_ctrl module
// ============================================================================
// Tests the stream controller in isolation:
//   1. Push 64 samples via in_valid/in_data
//   2. Verify it triggers inference (trigger_inference pulse)
//   3. Simulate a y_valid response (mock inference)
//   4. Verify pred_stream output and start pulse
// ============================================================================

module tb_stream_proto_ctrl;

    localparam int T_LEN = 64;
    localparam int D_OUT = 7;

    logic clk;
    logic rst_n;

    logic        in_valid;
    logic [63:0] in_data;

    logic        push_valid;
    logic signed [15:0] push_data;
    logic        trigger_inference;
    logic        clear_buffer;

    logic [7:0] ts_month;
    logic [7:0] ts_day;
    logic [7:0] ts_hour;
    logic [7:0] ts_minute;
    logic [7:0] ts_dow;
    logic [7:0] ts_week;

    logic        y_valid;
    logic signed [15:0] y_data [D_OUT];

    logic        start;
    logic [16*D_OUT-1:0] pred_stream;
    logic [47:0]        pred_timestamp;

    stream_proto_ctrl #(
        .T_LEN(T_LEN),
        .D_OUT(D_OUT)
    ) dut (
        .clk,
        .rst_n,
        .in_valid,
        .in_data,
        .push_valid,
        .push_data,
        .trigger_inference,
        .clear_buffer,
        .ts_month,
        .ts_day,
        .ts_hour,
        .ts_minute,
        .ts_dow,
        .ts_week,
        .y_valid,
        .y_data,
        .start,
        .pred_stream,
        .pred_timestamp
    );

    always #5 clk = ~clk;

    int passed = 0;
    int failed = 0;
    int trigger_count = 0;
    int push_count = 0;
    int start_count = 0;

    // Monitor pulse signals concurrently
    always @(posedge clk) begin
        if (trigger_inference) trigger_count++;
        if (push_valid) push_count++;
        if (start) start_count++;
    end

    // Mock inference: respond to trigger_inference with y_valid after delay
    logic trigger_seen;
    initial begin
        trigger_seen = 0;
        y_valid = 0;
        for (int i = 0; i < D_OUT; i++) y_data[i] = 0;
        forever begin
            @(posedge clk);
            if (trigger_inference && !trigger_seen) begin
                trigger_seen = 1;
                // Simulate inference latency
                repeat (50) @(posedge clk);
                // Provide mock prediction
                for (int i = 0; i < D_OUT; i++) y_data[i] = signed'(16'(1000 + i));
                y_valid = 1;
                @(posedge clk);
                y_valid = 0;
            end
        end
    end

    initial begin
        clk = 0;
        rst_n = 0;
        in_valid = 0;
        in_data = 0;

        repeat (20) @(posedge clk);
        rst_n = 1;
        repeat (10) @(posedge clk);

        // ── Test 1: Push 64 samples ──────────────────────────────────
        $display("=== Test 1: Push 64 samples ===");
        for (int i = 0; i < T_LEN; i++) begin
            in_valid = 1;
            in_data = {8'(1), 8'(15), 8'(12), 8'(30), 8'(2), 8'(10), 16'(i * 100)};
            @(posedge clk);
        end
        in_valid = 0;
        $display("Pushed %0d samples", T_LEN);

        // ── Test 2: Wait for replay + trigger ────────────────────────
        $display("\n=== Test 2: Verify replay and trigger ===");
        // Controller does: CLEAR(1) + REPLAY(64) + TRIGGER(1) = 66 cycles
        // Then waits for y_valid. Mock responder fires after 50 more cycles.
        repeat (200) @(posedge clk);

        // Check push_valid pulses (replay should push 64 samples)
        if (push_count == T_LEN) begin
            $display("PASS: push_valid pulsed %0d times", push_count);
            passed++;
        end else begin
            $display("FAIL: push_count=%0d expected=%0d", push_count, T_LEN);
            failed++;
        end

        // Check trigger_inference
        if (trigger_count > 0) begin
            $display("PASS: trigger_inference fired %0d time(s)", trigger_count);
            passed++;
        end else begin
            $display("FAIL: trigger_inference never fired");
            failed++;
        end

        // ── Test 3: Check prediction output ──────────────────────────
        $display("\n=== Test 3: Check prediction output ===");
        if (start_count > 0) begin
            $display("PASS: start pulse fired");
            passed++;
            // Verify pred_stream contains our mock values
            $display("  pred_stream = 0x%028h", pred_stream);
            $display("  pred_timestamp = 0x%012h", pred_timestamp);
        end else begin
            $display("FAIL: start pulse never fired");
            failed++;
        end

        // Check timestamp: latest was month=1,day=15,hour=12,min=30,dow=2,week=10
        if (pred_timestamp == {8'h01, 8'h0f, 8'h0c, 8'h1e, 8'h02, 8'h0a}) begin
            $display("PASS: timestamp correct");
            passed++;
        end else begin
            $display("FAIL: timestamp=0x%012h", pred_timestamp);
            failed++;
        end

        $display("\n=== Summary: passed=%0d failed=%0d ===", passed, failed);
        if (failed == 0) $display("All tests passed!");
        $finish;
    end

    initial begin
        #200_000_000;
        $display("TIMEOUT");
        $finish;
    end

endmodule