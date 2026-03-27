// ============================================================================
// tb_linear_layer.sv — Testbench for linear_layer module
// ============================================================================
// Tests linear_layer with properly scaled Q8 weights.
//
// Weight value 256 in INT16 represents 1.0 in Q8 (256 = 1 << 8).
// SHIFT = IN_FRAC + W_FRAC - OUT_FRAC = 8 + 8 - 8 = 8
// So: y[oc] = round_shift_sat16(sum(W[oc][ic]*x[ic]) + bias[oc], 8)
//
// Test 1 (identity-like):
//   W = identity-padded (W[oc][oc]=256, rest=0), bias=0
//   x = [100, 200, 300, 400]
//   Expected: y = [100, 200, 300]
//
// Test 2 (sum with bias):
//   W = all 256 (1.0), bias = [512<<8, 0, -(100<<8)]
//   x = [100, 200, 300, 400]
//   sum_raw = 100*256 + 200*256 + 300*256 + 400*256 = 256000
//   y[0] = round((256000 + 131072) >> 8) = round(387072 >> 8) = 1512
//   y[1] = round((256000 + 0      ) >> 8) = 1000
//   y[2] = round((256000 - 25600  ) >> 8) = 900
// ============================================================================

module tb_linear_layer;

    localparam int D_IN = 4;
    localparam int D_OUT = 3;
    localparam int IN_FRAC = 8;
    localparam int W_FRAC = 8;
    localparam int OUT_FRAC = 8;
    localparam int EN_RELU = 0;
    localparam int W_ADDR_W = 4;
    localparam int B_ADDR_W = 2;
    localparam int SHIFT = IN_FRAC + W_FRAC - OUT_FRAC; // 8

    logic clk;
    logic rst_n;

    logic                    x_valid;
    logic signed [15:0]      x_data [D_IN];

    logic                    y_valid;
    logic signed [15:0]      y_data [D_OUT];

    logic                    w_rd_en;
    logic [W_ADDR_W-1:0]     w_rd_addr;
    logic signed [15:0]     w_rd_data;

    logic                    b_rd_en;
    logic [B_ADDR_W-1:0]    b_rd_addr;
    logic signed [31:0]     b_rd_data;

    linear_layer #(
        .D_IN(D_IN), .D_OUT(D_OUT),
        .IN_FRAC(IN_FRAC), .W_FRAC(W_FRAC), .OUT_FRAC(OUT_FRAC),
        .EN_RELU(EN_RELU),
        .W_ADDR_W(W_ADDR_W), .B_ADDR_W(B_ADDR_W)
    ) dut (
        .clk, .rst_n,
        .x_valid, .x_data,
        .y_valid, .y_data,
        .w_rd_en, .w_rd_addr, .w_rd_data,
        .b_rd_en, .b_rd_addr, .b_rd_data
    );

    always #5 clk = ~clk;

    // Weight and bias memories — loaded per test
    logic signed [15:0] weight_mem [0:15]; // D_OUT * D_IN = 12 (padded)
    logic signed [31:0] bias_mem   [0:3];  // D_OUT = 3 (padded)

    // Model 1-cycle BRAM read latency (registered output)
    always_ff @(posedge clk) begin
        w_rd_data <= weight_mem[w_rd_addr];
        b_rd_data <= bias_mem[b_rd_addr];
    end

    int passed = 0;
    int failed = 0;
    logic got_yv;

    // Helper task: drive one inference and wait for y_valid
    task automatic run_inference(
        input logic signed [15:0] x0, x1, x2, x3,
        output logic signed [15:0] yout [D_OUT],
        output logic valid_seen
    );
        x_data[0] = x0; x_data[1] = x1;
        x_data[2] = x2; x_data[3] = x3;
        x_valid = 1;
        @(posedge clk);
        x_valid = 0;

        valid_seen = 0;
        for (int i = 0; i < 50; i++) begin
            @(posedge clk);
            if (y_valid) begin
                for (int o = 0; o < D_OUT; o++) yout[o] = y_data[o];
                valid_seen = 1;
                return;
            end
        end
    endtask

    // Python-matching expected value
    function automatic logic signed [15:0] expected_y(
        input logic signed [15:0] x [D_IN],
        input int oc
    );
        longint acc;
        longint total;
        longint rounded;
        acc = 0;
        for (int ic = 0; ic < D_IN; ic++)
            acc = acc + longint'(weight_mem[oc * D_IN + ic]) * longint'(x[ic]);
        total = acc + longint'(bias_mem[oc]);
        if (SHIFT > 0)
            rounded = (total + (longint'(1) <<< (SHIFT - 1))) >>> SHIFT;
        else
            rounded = total;
        if (rounded > 32767) return 16'sd32767;
        else if (rounded < -32768) return -16'sd32768;
        else return 16'(signed'(rounded));
    endfunction

    logic signed [15:0] yout [D_OUT];
    logic signed [15:0] exp_vals [D_OUT];

    initial begin
        clk = 0;
        rst_n = 0;
        x_valid = 0;
        for (int i = 0; i < D_IN; i++) x_data[i] = 0;

        repeat (10) @(posedge clk);
        rst_n = 1;
        repeat (5) @(posedge clk);

        // ── Test 1: Identity-like weights ────────────────────────────
        $display("=== Test 1: Identity-like weights ===");
        // W = diag(256, 256, 256) padded with zeros
        // Row 0: [256, 0, 0, 0]  Row 1: [0, 256, 0, 0]  Row 2: [0, 0, 256, 0]
        for (int i = 0; i < 12; i++) weight_mem[i] = 16'sd0;
        weight_mem[0]  = 16'sd256;  // W[0][0] = 1.0 in Q8
        weight_mem[5]  = 16'sd256;  // W[1][1] = 1.0
        weight_mem[10] = 16'sd256;  // W[2][2] = 1.0
        bias_mem[0] = 32'sd0;
        bias_mem[1] = 32'sd0;
        bias_mem[2] = 32'sd0;

        run_inference(16'sd100, 16'sd200, 16'sd300, 16'sd400, yout, got_yv);

        if (!got_yv) begin
            $display("FAIL: y_valid never asserted");
            failed++;
        end else begin
            // Expected: [100, 200, 300]
            for (int oc = 0; oc < D_OUT; oc++) begin
                exp_vals[oc] = expected_y('{16'sd100, 16'sd200, 16'sd300, 16'sd400}, oc);
                if (yout[oc] !== exp_vals[oc]) begin
                    $display("FAIL: y[%0d]=%0d expected=%0d", oc, yout[oc], exp_vals[oc]);
                    failed++;
                end else begin
                    $display("PASS: y[%0d]=%0d", oc, yout[oc]);
                    passed++;
                end
            end
        end

        // Reset between tests
        rst_n = 0;
        repeat (5) @(posedge clk);
        rst_n = 1;
        repeat (5) @(posedge clk);

        // ── Test 2: All-ones weights with bias ───────────────────────
        $display("\n=== Test 2: All-256 weights + bias ===");
        // W[oc][ic] = 256 (1.0 in Q8) for all
        for (int i = 0; i < 12; i++) weight_mem[i] = 16'sd256;
        // bias is in Q(IN_FRAC+W_FRAC) = Q16
        // bias[0] = 512.0 in Q16 = 512 * 65536 = 33554432
        // That overflows INT32, so use a smaller bias:
        // bias[0] = 2.0 in Q16 = 2 << 16 = 131072
        bias_mem[0] = 32'sd131072;   // +2.0 in Q16
        bias_mem[1] = 32'sd0;
        bias_mem[2] = -32'sd25600;   // -0.390625 in Q16

        // x = [100, 200, 300, 400]
        // sum_raw = (100+200+300+400)*256 = 256000
        // y[0] = round_shift((256000 + 131072), 8) = round_shift(387072, 8)
        //      = (387072 + 128) >> 8 = 387200 >> 8 = 1512
        // y[1] = round_shift(256000, 8) = (256000+128)>>8 = 1000
        // y[2] = round_shift(256000 - 25600, 8) = (230400+128)>>8 = 900

        run_inference(16'sd100, 16'sd200, 16'sd300, 16'sd400, yout, got_yv);

        if (!got_yv) begin
            $display("FAIL: y_valid never asserted");
            failed++;
        end else begin
            for (int oc = 0; oc < D_OUT; oc++) begin
                exp_vals[oc] = expected_y('{16'sd100, 16'sd200, 16'sd300, 16'sd400}, oc);
                if (yout[oc] !== exp_vals[oc]) begin
                    $display("FAIL: y[%0d]=%0d expected=%0d", oc, yout[oc], exp_vals[oc]);
                    failed++;
                end else begin
                    $display("PASS: y[%0d]=%0d", oc, yout[oc]);
                    passed++;
                end
            end
        end

        // Reset between tests
        rst_n = 0;
        repeat (5) @(posedge clk);
        rst_n = 1;
        repeat (5) @(posedge clk);

        // ── Test 3: Negative weights + ReLU-off check ────────────────
        $display("\n=== Test 3: Negative weights (should produce negative outputs) ===");
        for (int i = 0; i < 12; i++) weight_mem[i] = -16'sd256; // -1.0 in Q8
        bias_mem[0] = 32'sd0;
        bias_mem[1] = 32'sd0;
        bias_mem[2] = 32'sd0;

        // x = [100, 200, 300, 400]
        // sum_raw = -(100+200+300+400)*256 = -256000
        // y[oc] = round_shift(-256000, 8) = (-256000+128)>>8 = -999

        run_inference(16'sd100, 16'sd200, 16'sd300, 16'sd400, yout, got_yv);

        if (!got_yv) begin
            $display("FAIL: y_valid never asserted");
            failed++;
        end else begin
            for (int oc = 0; oc < D_OUT; oc++) begin
                exp_vals[oc] = expected_y('{16'sd100, 16'sd200, 16'sd300, 16'sd400}, oc);
                if (yout[oc] !== exp_vals[oc]) begin
                    $display("FAIL: y[%0d]=%0d expected=%0d", oc, yout[oc], exp_vals[oc]);
                    failed++;
                end else begin
                    $display("PASS: y[%0d]=%0d", oc, yout[oc]);
                    passed++;
                end
            end
        end

        $display("\n=== Summary: passed=%0d failed=%0d ===", passed, failed);
        if (failed == 0) $display("All tests passed!");
        $finish;
    end

    initial begin
        #50_000_000;
        $display("TIMEOUT");
        $finish;
    end

endmodule