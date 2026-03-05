// ============================================================================
// tb_mac_array.sv — Testbench for mac_array
// ============================================================================
// Tests:
//   1. Clear all accumulators
//   2. Dot product: 4 MACs computing 4-element dot products simultaneously
//   3. Verify each MAC independently accumulates correctly
// ============================================================================

`timescale 1ns / 1ps

module tb_mac_array;

    localparam int N       = 4;     // small array for testing
    localparam int ACC_W   = 20;
    localparam int CLK_PER = 10;
    localparam int K_LEN   = 4;     // dot product length

    logic                       clk = 0;
    logic                       rst_n;
    logic                       clr;
    logic                       en;
    logic signed [7:0]          a_vec [N];
    logic signed [7:0]          b_broadcast;
    logic signed [ACC_W-1:0]    acc_vec [N];

    mac_array #(.N_MACS(N), .ACC_WIDTH(ACC_W)) dut (
        .clk         (clk),
        .rst_n       (rst_n),
        .clr         (clr),
        .en          (en),
        .a_vec       (a_vec),
        .b_broadcast (b_broadcast),
        .acc_vec     (acc_vec)
    );

    always #(CLK_PER/2) clk = ~clk;

    int pass_count = 0;
    int fail_count = 0;

    // Weight matrix W[N][K] — each row is a weight vector for one MAC
    // W = [[1, 2, 3, 4],
    //      [5, -1, 2, -3],
    //      [-2, 0, 7, 1],
    //      [4, 4, 4, 4]]
    logic signed [7:0] W [N][K_LEN];

    // Input vector x[K] = [10, -5, 3, 7]
    logic signed [7:0] x_vec [K_LEN];

    // Expected: W·x
    //   row0: 1*10 + 2*(-5) + 3*3 + 4*7 = 10 -10 + 9 + 28 = 37
    //   row1: 5*10 + (-1)*(-5) + 2*3 + (-3)*7 = 50 + 5 + 6 - 21 = 40
    //   row2: -2*10 + 0*(-5) + 7*3 + 1*7 = -20 + 0 + 21 + 7 = 8
    //   row3: 4*10 + 4*(-5) + 4*3 + 4*7 = 40 - 20 + 12 + 28 = 60
    int expected [N];

    initial begin
        $display("========================================");
        $display("  tb_mac_array — starting tests");
        $display("========================================");

        // Init weights
        W[0][0]= 1; W[0][1]= 2; W[0][2]= 3; W[0][3]= 4;
        W[1][0]= 5; W[1][1]=-1; W[1][2]= 2; W[1][3]=-3;
        W[2][0]=-2; W[2][1]= 0; W[2][2]= 7; W[2][3]= 1;
        W[3][0]= 4; W[3][1]= 4; W[3][2]= 4; W[3][3]= 4;

        x_vec[0]=10; x_vec[1]=-5; x_vec[2]=3; x_vec[3]=7;

        expected[0]=37; expected[1]=40; expected[2]=8; expected[3]=60;

        // Reset
        rst_n = 0; clr = 0; en = 0; b_broadcast = 0;
        for (int i = 0; i < N; i++) a_vec[i] = 0;
        @(posedge clk); #1; @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;

        // Test 1: Clear
        clr = 1;
        @(posedge clk); #1;
        clr = 0;
        @(posedge clk); #1;
        begin
            int all_zero = 1;
            for (int i = 0; i < N; i++) begin
                if (acc_vec[i] !== 0) all_zero = 0;
            end
            if (all_zero) begin
                $display("[PASS] clear: all accumulators = 0");
                pass_count++;
            end else begin
                $display("[FAIL] clear: not all zero");
                fail_count++;
            end
        end

        // Test 2: Matrix-vector product — stream K elements
        clr = 1;
        @(posedge clk); #1;
        clr = 0;

        en = 1;
        for (int k = 0; k < K_LEN; k++) begin
            b_broadcast = x_vec[k];
            for (int n = 0; n < N; n++) begin
                a_vec[n] = W[n][k];
            end
            @(posedge clk); #1;
        end
        en = 0;

        // Wait one cycle for last MAC to register
        @(posedge clk); #1;

        for (int n = 0; n < N; n++) begin
            if (acc_vec[n] === ACC_W'(expected[n])) begin
                $display("[PASS] matvec row %0d: acc = %0d (expected %0d)",
                         n, acc_vec[n], expected[n]);
                pass_count++;
            end else begin
                $display("[FAIL] matvec row %0d: acc = %0d (expected %0d)",
                         n, acc_vec[n], expected[n]);
                fail_count++;
            end
        end

        // Summary
        $display("========================================");
        $display("  RESULTS: %0d PASSED, %0d FAILED", pass_count, fail_count);
        $display("========================================");
        if (fail_count == 0) $display("  *** ALL TESTS PASSED ***");
        $finish;
    end

endmodule
