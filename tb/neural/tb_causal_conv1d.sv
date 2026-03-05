// ============================================================================
// tb_causal_conv1d.sv — Testbench for causal_conv1d
// ============================================================================
// Tests with small 2-in, 2-out, K=3, DIL=1 and DIL=2 instances.
// Hand-computed MAC values verified against the module.
// ============================================================================
`timescale 1ns / 1ps

module tb_causal_conv1d;

    localparam int CLK_PER = 10;

    logic clk = 0;
    logic rst_n;
    always #(CLK_PER/2) clk = ~clk;

    int pass_cnt = 0, fail_cnt = 0;

    // ── Instance 1: IN_CH=2, OUT_CH=2, K=3, DIL=1, FRAC_BITS=0 ─────────
    // FRAC_BITS=0 so output = saturate(acc) — easier to verify by hand.
    localparam int IC1 = 2, OC1 = 2, K1 = 3, D1 = 1, FB1 = 0;

    logic signed [7:0] x1_in [IC1];
    logic               x1_valid;
    logic signed [7:0] w1 [OC1][IC1][K1];
    logic signed [7:0] b1 [OC1];
    logic signed [7:0] y1_out [OC1];
    logic               y1_valid;

    causal_conv1d #(.IN_CH(IC1), .OUT_CH(OC1), .K(K1), .DIL(D1), .FRAC_BITS(FB1))
    dut1 (
        .clk(clk), .rst_n(rst_n),
        .x_in(x1_in), .x_valid(x1_valid),
        .weight(w1), .bias(b1),
        .y_out(y1_out), .y_valid(y1_valid)
    );

    // ── Instance 2: IN_CH=2, OUT_CH=2, K=3, DIL=2, FRAC_BITS=0 ─────────
    localparam int D2 = 2;

    logic signed [7:0] x2_in [IC1];
    logic               x2_valid;
    logic signed [7:0] w2 [OC1][IC1][K1];
    logic signed [7:0] b2 [OC1];
    logic signed [7:0] y2_out [OC1];
    logic               y2_valid;

    causal_conv1d #(.IN_CH(IC1), .OUT_CH(OC1), .K(K1), .DIL(D2), .FRAC_BITS(FB1))
    dut2 (
        .clk(clk), .rst_n(rst_n),
        .x_in(x2_in), .x_valid(x2_valid),
        .weight(w2), .bias(b2),
        .y_out(y2_out), .y_valid(y2_valid)
    );

    task automatic check_oc(input string name,
                            input int got0, got1,
                            input int exp0, exp1);
        if (got0 == exp0 && got1 == exp1) begin
            $display("[PASS] %s: oc0=%0d oc1=%0d", name, got0, got1);
            pass_cnt++;
        end else begin
            $display("[FAIL] %s: got(%0d,%0d) exp(%0d,%0d)", name, got0, got1, exp0, exp1);
            fail_cnt++;
        end
    endtask

    // Feed one timestep to instance 1 and wait for output
    task automatic feed1(input logic signed [7:0] c0, c1,
                         input string name, input int e0, e1);
        @(posedge clk); #1;
        x1_in[0] = c0; x1_in[1] = c1;
        x1_valid = 1'b1;
        @(posedge clk); #1;
        x1_valid = 1'b0;
        check_oc(name, int'($signed(y1_out[0])), int'($signed(y1_out[1])), e0, e1);
    endtask

    // Feed one timestep to instance 2 and wait for output
    task automatic feed2(input logic signed [7:0] c0, c1,
                         input string name, input int e0, e1);
        @(posedge clk); #1;
        x2_in[0] = c0; x2_in[1] = c1;
        x2_valid = 1'b1;
        @(posedge clk); #1;
        x2_valid = 1'b0;
        check_oc(name, int'($signed(y2_out[0])), int'($signed(y2_out[1])), e0, e1);
    endtask

    initial begin
        $display("========================================");
        $display("  tb_causal_conv1d — starting tests");
        $display("========================================");

        rst_n = 0;
        x1_valid = 0; x2_valid = 0;
        for (int i = 0; i < IC1; i++) begin
            x1_in[i] = 0; x2_in[i] = 0;
        end

        // Setup weights for instance 1 (DIL=1):
        // w1[oc][ic][ki] — identity-like: w[0][0][0]=1, w[1][1][0]=1, rest=0
        for (int oc = 0; oc < OC1; oc++)
            for (int ic = 0; ic < IC1; ic++)
                for (int ki = 0; ki < K1; ki++)
                    w1[oc][ic][ki] = 8'sd0;
        // oc0 = 1*x_in[0] + 2*x_in[1] + 0*(older taps)
        w1[0][0][0] = 8'sd1;   // tap 0, ch 0
        w1[0][1][0] = 8'sd2;   // tap 0, ch 1
        // oc1 = sum of all 6 taps (3 taps × 2 ch) with weight 1
        for (int ic = 0; ic < IC1; ic++)
            for (int ki = 0; ki < K1; ki++)
                w1[1][ic][ki] = 8'sd1;
        b1[0] = 8'sd0;
        b1[1] = 8'sd10;  // bias of 10

        // Same weights for instance 2 (DIL=2)
        for (int oc = 0; oc < OC1; oc++)
            for (int ic = 0; ic < IC1; ic++)
                for (int ki = 0; ki < K1; ki++)
                    w2[oc][ic][ki] = w1[oc][ic][ki];
        b2[0] = 8'sd0;
        b2[1] = 8'sd10;

        @(posedge clk); #1;
        @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;

        // ────────────────────────────────────────────────────────────────
        // Instance 1 tests (DIL=1, SR_DEPTH=2)
        // Taps: tap[ch][0]=x_in[ch], tap[ch][1]=sr[ch][0], tap[ch][2]=sr[ch][1]
        // SR starts at 0,0 for both ch.
        //
        // State: sr[0]=[0,0], sr[1]=[0,0]
        // ────────────────────────────────────────────────────────────────
        $display("\n--- DIL=1 tests ---");

        // t=0: x=[3,5], taps: [3,0,0] [5,0,0]
        // oc0 = 1*3 + 2*5 = 13
        // oc1 = 10 + (3+0+0)+(5+0+0) = 18
        feed1(8'sd3, 8'sd5, "d1_t0", 13, 18);

        // t=1: x=[1,2], taps: [1,3,0] [2,5,0]
        // oc0 = 1*1 + 2*2 = 5
        // oc1 = 10 + (1+3+0)+(2+5+0) = 21
        feed1(8'sd1, 8'sd2, "d1_t1", 5, 21);

        // t=2: x=[4,6], taps: [4,1,3] [6,2,5]
        // oc0 = 1*4 + 2*6 = 16
        // oc1 = 10 + (4+1+3)+(6+2+5) = 31
        feed1(8'sd4, 8'sd6, "d1_t2", 16, 31);

        // t=3: x=[0,0], taps: [0,4,1] [0,6,2]
        // oc0 = 0
        // oc1 = 10 + (0+4+1)+(0+6+2) = 23
        feed1(8'sd0, 8'sd0, "d1_t3", 0, 23);

        // ────────────────────────────────────────────────────────────────
        // Instance 2 tests (DIL=2, SR_DEPTH=4)
        // Taps: tap[ch][0]=x_in[ch], tap[ch][1]=sr[ch][1], tap[ch][2]=sr[ch][3]
        // SR starts at [0,0,0,0] for both ch.
        // ────────────────────────────────────────────────────────────────
        $display("\n--- DIL=2 tests ---");

        // t=0: x=[3,5]. SR=[0,0,0,0]. taps: [3,0,0] [5,0,0]
        // oc0=13, oc1=18
        feed2(8'sd3, 8'sd5, "d2_t0", 13, 18);

        // t=1: x=[1,2]. SR ch0=[3,0,0,0] ch1=[5,0,0,0]. taps at SR[1]=0, SR[3]=0
        // taps: [1,0,0] [2,0,0]
        // oc0=1+4=5, oc1=10+1+2=13
        feed2(8'sd1, 8'sd2, "d2_t1", 5, 13);

        // t=2: x=[4,6]. SR ch0=[1,3,0,0] ch1=[2,5,0,0]. taps=sr[1]=3/5, sr[3]=0/0
        // taps: [4,3,0] [6,5,0]
        // oc0=4+12=16, oc1=10+(4+3+0)+(6+5+0)=28
        feed2(8'sd4, 8'sd6, "d2_t2", 16, 28);

        // t=3: x=[7,8]. SR ch0=[4,1,3,0] ch1=[6,2,5,0]. taps=sr[1]=1/2, sr[3]=0/0
        // taps: [7,1,0] [8,2,0]
        // oc0=7+16=23, oc1=10+(7+1+0)+(8+2+0)=28
        feed2(8'sd7, 8'sd8, "d2_t3", 23, 28);

        // t=4: x=[0,0]. SR ch0=[7,4,1,3] ch1=[8,6,2,5]. taps=sr[1]=4/6, sr[3]=3/5
        // taps: [0,4,3] [0,6,5]
        // oc0=0+0=0, oc1=10+(0+4+3)+(0+6+5)=28
        feed2(8'sd0, 8'sd0, "d2_t4", 0, 28);

        // ── Summary ──────────────────────────────────────────────────────
        $display("========================================");
        $display("  RESULTS: %0d PASSED, %0d FAILED", pass_cnt, fail_cnt);
        $display("========================================");
        if (fail_cnt == 0) $display("  *** ALL TESTS PASSED ***");
        $finish;
    end

endmodule
