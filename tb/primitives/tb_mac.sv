// ============================================================================
// tb_mac.sv — Testbench for mac module
// ============================================================================
// Tests the MAC (Multiply-Accumulate) unit with Python-generated test vectors.
// ============================================================================

module tb_mac;

    localparam int DATA_WIDTH = 16;
    localparam int ACC_WIDTH = 48;

    logic clk;
    logic rst_n;
    logic clr;
    logic en;
    logic signed [DATA_WIDTH-1:0] a;
    logic signed [DATA_WIDTH-1:0] b;
    logic signed [ACC_WIDTH-1:0] acc_out;

    mac #(
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH(ACC_WIDTH)
    ) dut (
        .clk,
        .rst_n,
        .clr,
        .en,
        .a,
        .b,
        .acc_out
    );

    always #5 clk = ~clk;

    // Load test vectors
    logic signed [DATA_WIDTH-1:0] a_values [0:19];
    logic signed [DATA_WIDTH-1:0] b_values [0:19];
    logic signed [ACC_WIDTH-1:0] init_values [0:19];

    initial begin
        $readmemh("tb/test_mac/a_values.hex", a_values);
        $readmemh("tb/test_mac/b_values.hex", b_values);
        $readmemh("tb/test_mac/init_acc.hex", init_values);
    end

    int passed = 0;
    int failed = 0;
    logic signed [47:0] expected;
    logic signed [47:0] exp_calc;

    initial begin
        clk = 0;
        rst_n = 0;
        clr = 0;
        en = 0;
        a = 0;
        b = 0;

        repeat (10) @(posedge clk);
        rst_n = 1;
        repeat (5) @(posedge clk);

        $display("=== Test: Basic MAC operations ===");
        
        // Test 1: Simple multiply
        clr = 1;
        en = 1;
        @(posedge clk);
        clr = 0;
        a = 16'sd100;
        b = 16'sd200;
        @(posedge clk);
        @(posedge clk);  // MAC has registered output
        // After 1 cycle, acc_out should be 100*200 = 20000
        if (acc_out == 48'sd20000) begin
            $display("PASS: 100 * 200 = %0d", acc_out);
            passed++;
        end else begin
            $display("FAIL: Expected 20000, got %0d", acc_out);
            failed++;
        end

        // Test 2: Negative multiply
        a = -16'sd100;
        @(posedge clk);
        if (acc_out == 48'sd0) begin  // Previous result held, new multiply
            $display("INFO: acc unchanged (expected accumulate)");
        end
        
        // Test 3: Accumulate
        en = 1;
        a = 16'sd10;
        b = 16'sd1;
        @(posedge clk);
        $display("After accumulate: acc = %0d", acc_out);

        // Test 4: Clear
        clr = 1;
        @(posedge clk);
        clr = 0;
        if (acc_out == 48'sd0) begin
            $display("PASS: Clear works");
            passed++;
        end else begin
            $display("FAIL: Clear didn't work, got %0d", acc_out);
            failed++;
        end

        $display("\n=== Test: Simple multiply ===");
        
        for (int i = 0; i < 3; i++) begin
            // Clear
            clr = 1;
            en = 0;
            a = 0;
            b = 0;
            @(posedge clk);
            
            // Set values on next cycle
            clr = 0;
            en = 1;
            a = a_values[i];
            b = b_values[i];
            @(posedge clk);
            @(posedge clk);
            
            exp_calc = 48'(signed'(a_values[i])) * 48'(signed'(b_values[i]));
            
            if (acc_out == exp_calc) begin
                $display("PASS: %0d * %0d = %0d", a, b, acc_out);
                passed++;
            end else begin
                $display("FAIL: %0d * %0d = %0d, expected %0d", a, b, acc_out, exp_calc);
                failed++;
            end
        end

        $display("\n=== Summary: passed=%0d failed=%0d ===", passed, failed);
        
        if (failed > 0)
            $fatal(1, "Some tests failed");
        
        $display("All tests passed!");
        $finish;
    end

    initial begin
        #100_000_000;
        $display("TIMEOUT");
        $finish;
    end

endmodule