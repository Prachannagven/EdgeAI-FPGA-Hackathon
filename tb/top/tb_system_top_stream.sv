module tb_system_top_stream;

    localparam string TB_STREAM_GOLDEN_DIR = "weights/quantized_weights/golden/stream_eval/";

    localparam int N_SAMPLES       = 180;
    localparam int N_EXPECTED      = 3;
    localparam int BURST0_COUNT    = 100;
    localparam int BURST1_COUNT    = 40;
    localparam int BURST2_COUNT    = 40;
    localparam int MAX_WAIT_CYCLES = 5000000;

    logic clk;
    logic rst_n;

    logic         in_valid;
    logic [63:0]  in_data;

    logic         start;
    logic [111:0] pred_stream;
    logic [47:0]  pred_timestamp;

    logic [63:0]  stream_words [0:N_SAMPLES-1];
    logic [111:0] expected_pred [0:N_EXPECTED-1];
    logic [47:0]  expected_ts   [0:N_EXPECTED-1];

    integer log_fd;
    integer mismatches;
    integer total_preds;

    system_top_stream_pl #(
        .USE_INTERNAL_WEIGHT_MEM(1'b1),
        .USE_BANKED_TCN_WEIGHT_MEM(1'b0),
        .WEIGHT_HEX_DIR(TB_STREAM_GOLDEN_DIR)
    ) dut (
        .clk(clk),
        .rst_n(rst_n),
        .in_valid(in_valid),
        .in_data(in_data),
        .start(start),
        .pred_stream(pred_stream),
        .pred_timestamp(pred_timestamp)
    );

    always #5 clk = ~clk;

    task automatic push_burst(input int start_idx, input int count);
    begin
        for (int i = 0; i < count; i++) begin
            @(posedge clk);
            in_valid <= 1'b1;
            in_data  <= stream_words[start_idx + i];
        end
        @(posedge clk);
        in_valid <= 1'b0;
        in_data  <= '0;
    end
    endtask

    task automatic wait_and_check(input int exp_idx);
        integer wait_cycles;
    begin
        wait_cycles = 0;
        while ((start !== 1'b1) && (wait_cycles < MAX_WAIT_CYCLES)) begin
            @(posedge clk);
            wait_cycles = wait_cycles + 1;
        end

        if (start !== 1'b1) begin
            $display("TIMEOUT waiting for prediction at exp_idx=%0d", exp_idx);
            $fatal(1, "Simulation timeout waiting for start pulse");
        end

        total_preds = total_preds + 1;
        if ((pred_stream !== expected_pred[exp_idx]) || (pred_timestamp !== expected_ts[exp_idx])) begin
            mismatches = mismatches + 1;
            $display(
                "MISMATCH idx=%0d ts_got=%012h ts_exp=%012h pred_got=%028h pred_exp=%028h",
                exp_idx,
                pred_timestamp,
                expected_ts[exp_idx],
                pred_stream,
                expected_pred[exp_idx]
            );
            if (log_fd != 0) begin
                $fdisplay(
                    log_fd,
                    "idx=%0d match=0 ts_got=%012h ts_exp=%012h pred_got=%028h pred_exp=%028h",
                    exp_idx,
                    pred_timestamp,
                    expected_ts[exp_idx],
                    pred_stream,
                    expected_pred[exp_idx]
                );
            end
        end else begin
            $display("PRED idx=%0d ts=%012h pred=%028h", exp_idx, pred_timestamp, pred_stream);
            if (log_fd != 0) begin
                $fdisplay(
                    log_fd,
                    "idx=%0d match=1 ts=%012h pred=%028h",
                    exp_idx,
                    pred_timestamp,
                    pred_stream
                );
            end
        end
    end
    endtask

    initial begin
        clk = 1'b0;
        rst_n = 1'b0;
        in_valid = 1'b0;
        in_data = '0;
        mismatches = 0;
        total_preds = 0;

        $readmemh({TB_STREAM_GOLDEN_DIR, "stream_words.hex"}, stream_words);
        $readmemh({TB_STREAM_GOLDEN_DIR, "expected_pred_stream.hex"}, expected_pred);
        $readmemh({TB_STREAM_GOLDEN_DIR, "expected_pred_timestamp.hex"}, expected_ts);

        log_fd = $fopen("tb/misc/reports/stream_predictions.log", "w");

        repeat (10) @(posedge clk);
        rst_n <= 1'b1;
        repeat (10) @(posedge clk);

        if (BURST0_COUNT + BURST1_COUNT + BURST2_COUNT != N_SAMPLES) begin
            $fatal(1, "Burst counts must sum to N_SAMPLES");
        end

        push_burst(0, BURST0_COUNT);
        wait_and_check(0);

        push_burst(BURST0_COUNT, BURST1_COUNT);
        wait_and_check(1);

        push_burst(BURST0_COUNT + BURST1_COUNT, BURST2_COUNT);
        wait_and_check(2);

        repeat (20) @(posedge clk);

        if (total_preds != N_EXPECTED) begin
            $display("ERROR total prediction count mismatch: got=%0d expected=%0d", total_preds, N_EXPECTED);
            $fatal(1, "Prediction count mismatch");
        end

        $display(
            "SUMMARY predictions=%0d mismatches=%0d accuracy_pct=%0f",
            total_preds,
            mismatches,
            (total_preds > 0) ? (100.0 * (total_preds - mismatches) / total_preds) : 0.0
        );

        if (log_fd != 0) begin
            $fdisplay(
                log_fd,
                "SUMMARY predictions=%0d mismatches=%0d accuracy_pct=%0f",
                total_preds,
                mismatches,
                (total_preds > 0) ? (100.0 * (total_preds - mismatches) / total_preds) : 0.0
            );
            $fclose(log_fd);
        end

        if (mismatches != 0) begin
            $fatal(1, "Functional mismatches detected");
        end

        $finish;
    end

endmodule
