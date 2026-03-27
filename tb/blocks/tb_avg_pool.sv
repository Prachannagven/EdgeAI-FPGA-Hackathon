// ============================================================================
// tb_avg_pool.sv — Testbench for avg_pool module
// ============================================================================

module tb_avg_pool;

    localparam int C = 4;
    localparam int T = 8;
    localparam int IN_FRAC = 8;
    localparam int OUT_FRAC = 8;

    logic clk;
    logic rst_n;

    logic                    x_valid;
    logic signed [15:0]      x_data [C];

    logic                    y_valid;
    logic signed [15:0]      y_data [C];

    avg_pool #(
        .C(C), .T(T), .IN_FRAC(IN_FRAC), .OUT_FRAC(OUT_FRAC)
    ) dut (
        .clk, .rst_n,
        .x_valid, .x_data,
        .y_valid, .y_data
    );

    always #5 clk = ~clk;

    int passed = 0;
    int failed = 0;
    logic y_valid_capture;
    int ramp_val;

    initial begin
        clk = 0;
        rst_n = 0;
        x_valid = 0;
        y_valid_capture = 0;
        ramp_val = 0;
        for (int i = 0; i < C; i++) x_data[i] = 0;

        repeat (10) @(posedge clk);
        rst_n = 1;
        repeat (3) @(posedge clk);

        $display("=== Test 1: Constant input (all 100s) ===");
        
        // Feed T samples of 100
        for (int t = 0; t < T; t++) begin
            for (int c = 0; c < C; c++) begin
                x_data[c] = 16'd100;
            end
            x_valid = 1;
            @(posedge clk);
        end
        x_valid = 0;

        // y_valid is high on the LAST data cycle (cnt goes to T-1)
        // So check y_valid DURING the last data cycle, not after
        y_valid_capture = y_valid;
        
        $display("y_valid: %b output: %0d %0d %0d %0d", 
                 y_valid_capture, y_data[0], y_data[1], y_data[2], y_data[3]);
        
        if (y_valid_capture == 1'b1) begin
            if (y_data[0] == 16'd100) begin
                $display("PASS");
                passed = passed + 1;
            end else begin
                $display("FAIL: expected 100 got %0d", y_data[0]);
                failed = failed + 1;
            end
        end else begin
            $display("FAIL: y_valid not asserted");
            failed = failed + 1;
        end

        // Test 2: Reset and try ramp
        $display("\n=== Test 2: Ramp input (0,10,20,...,70) ===");
        
        rst_n = 0;
        repeat (5) @(posedge clk);
        rst_n = 1;
        repeat (3) @(posedge clk);
        
        // Feed ramp pattern
        for (int t = 0; t < T; t++) begin
            ramp_val = t * 10;
            for (int c = 0; c < C; c++) begin
                x_data[c] = ramp_val;
            end
            x_valid = 1;
            @(posedge clk);
        end
        x_valid = 0;
        
        // Check y_valid on the LAST data cycle
        y_valid_capture = y_valid;
        
        $display("y_valid: %b output: %0d (expected 35)", y_valid_capture, y_data[0]);
        
        if (y_valid_capture == 1'b1 && y_data[0] == 16'd35) begin
            $display("PASS");
            passed = passed + 1;
        end else begin
            $display("FAIL: expected 35 got %0d", y_data[0]);
            failed = failed + 1;
        end

        $display("\n=== Summary: passed=%0d failed=%0d ===", passed, failed);
        
        if (failed == 0)
            $display("All tests passed!");
        
        $finish;
    end

    initial begin
        #50_000_000;
        $display("TIMEOUT");
        $finish;
    end

endmodule