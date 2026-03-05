// ============================================================================
// tb_linear_layer.sv — Testbench for linear_layer
// ============================================================================
`timescale 1ns / 1ps

module tb_linear_layer;

    localparam int CLK_PER = 10;
    localparam int IN_DIM  = 4;
    localparam int OUT_DIM = 3;
    localparam int FRAC    = 7;

    logic clk = 0;
    logic rst_n;
    always #(CLK_PER/2) clk = ~clk;

    logic signed [7:0] x_in    [IN_DIM];
    logic               x_valid;
    logic signed [7:0] weight  [OUT_DIM][IN_DIM];
    logic signed [7:0] bias    [OUT_DIM];
    logic signed [7:0] y_out   [OUT_DIM];
    logic               y_valid;

    linear_layer #(.IN_DIM(IN_DIM), .OUT_DIM(OUT_DIM), .FRAC_BITS(FRAC)) dut (
        .clk(clk), .rst_n(rst_n),
        .x_in(x_in), .x_valid(x_valid),
        .weight(weight), .bias(bias),
        .y_out(y_out), .y_valid(y_valid)
    );

    int pass_cnt = 0, fail_cnt = 0;

    task automatic check(input string name, input int got, input int expected);
        if (got == expected) begin
            pass_cnt++;
            $display("[PASS] %s: got %0d", name, got);
        end else begin
            fail_cnt++;
            $display("[FAIL] %s: got %0d expected %0d", name, got, expected);
        end
    endtask

    initial begin
        $display("========================================");
        $display("  tb_linear_layer — starting tests");
        $display("========================================");

        rst_n = 0; x_valid = 0;
        for (int i = 0; i < IN_DIM; i++) x_in[i] = 0;
        for (int oc = 0; oc < OUT_DIM; oc++) begin
            for (int ic = 0; ic < IN_DIM; ic++)
                weight[oc][ic] = 0;
            bias[oc] = 0;
        end

        @(posedge clk); #1;
        @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;

        // ── Test 1: Identity-like, single output channel ────────────────
        // w[0] = [127, 0, 0, 0], bias[0]=0
        // x = [10, 20, 30, 40]
        // acc = 127*10 = 1270, >> 7 = 9
        $display("\n--- Test 1: Single-channel MAC ---");
        weight[0][0] = 8'sd127;
        x_in[0] = 8'sd10; x_in[1] = 8'sd20; x_in[2] = 8'sd30; x_in[3] = 8'sd40;

        @(posedge clk); #1;
        x_valid = 1'b1;
        @(posedge clk); #1;  // output registered
        x_valid = 1'b0;

        check("y_valid", int'(y_valid), 1);
        check("y[0]", int'($signed(y_out[0])), 9);
        check("y[1]", int'($signed(y_out[1])), 0);  // w=0, bias=0
        check("y[2]", int'($signed(y_out[2])), 0);

        // ── Test 2: Multi-channel with bias ─────────────────────────────
        // w[0] = [64, 64, 0, 0], bias[0]=0  → acc = 64*1 + 64*2 = 192, >>7 = 1
        // w[1] = [0, 0, 64, 64], bias[1]=128 (=1.0 in Q7) → acc = 64*3+64*4+128 = 576, >>7 = 4
        // w[2] = [-128,-128,0,0], bias[2]=0 → acc=-128*1-128*2 = -384, >>7 = -3
        $display("\n--- Test 2: Multi-channel + bias ---");
        for (int oc = 0; oc < OUT_DIM; oc++)
            for (int ic = 0; ic < IN_DIM; ic++)
                weight[oc][ic] = 0;
        for (int oc = 0; oc < OUT_DIM; oc++) bias[oc] = 0;

        weight[0][0] = 8'sd64;  weight[0][1] = 8'sd64;
        weight[1][2] = 8'sd64;  weight[1][3] = 8'sd64;  bias[1] = 8'sd127;
        weight[2][0] = -8'sd128; weight[2][1] = -8'sd128;

        x_in[0] = 8'sd1; x_in[1] = 8'sd2; x_in[2] = 8'sd3; x_in[3] = 8'sd4;

        @(posedge clk); #1;
        x_valid = 1'b1;
        @(posedge clk); #1;
        x_valid = 1'b0;

        // acc[0] = 64+128 = 192, >>7 = 1
        check("mc_y[0]", int'($signed(y_out[0])), 1);
        // acc[1] = 192+192+127 = 575, >>7 = 4
        check("mc_y[1]", int'($signed(y_out[1])), 4);
        // acc[2] = -128-256 = -384, >>7 = -3
        check("mc_y[2]", int'($signed(y_out[2])), -3);

        // ── Test 3: Saturation positive ─────────────────────────────────
        // w[0] = [127,127,127,127], x = [127,127,127,127]
        // acc = 4*127*127 = 64516, >>7 = 504 → sat to 127
        $display("\n--- Test 3: Positive saturation ---");
        for (int ic = 0; ic < IN_DIM; ic++) begin
            weight[0][ic] = 8'sd127;
            x_in[ic] = 8'sd127;
        end
        bias[0] = 0;

        @(posedge clk); #1;
        x_valid = 1'b1;
        @(posedge clk); #1;
        x_valid = 1'b0;

        check("sat_pos", int'($signed(y_out[0])), 127);

        // ── Test 4: Saturation negative ─────────────────────────────────
        // w[0] = [-128,-128,-128,-128], x = [127,127,127,127]
        // acc = 4*(-128)*127 = -65024, >>7 = -508 → sat to -128
        $display("\n--- Test 4: Negative saturation ---");
        for (int ic = 0; ic < IN_DIM; ic++)
            weight[0][ic] = -8'sd128;
        // x still all 127

        @(posedge clk); #1;
        x_valid = 1'b1;
        @(posedge clk); #1;
        x_valid = 1'b0;

        check("sat_neg", int'($signed(y_out[0])), -128);

        // ── Test 5: Valid deasserts after one cycle ─────────────────────
        $display("\n--- Test 5: Valid deassertion ---");
        @(posedge clk); #1;
        check("valid_deasserts", int'(y_valid), 0);

        $display("========================================");
        $display("  RESULTS: %0d PASSED, %0d FAILED", pass_cnt, fail_cnt);
        $display("========================================");
        if (fail_cnt == 0) $display("  *** ALL TESTS PASSED ***");
        $finish;
    end

endmodule
