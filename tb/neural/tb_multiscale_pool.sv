// ============================================================================
// tb_multiscale_pool.sv — Testbench for multiscale_pool
// ============================================================================
`timescale 1ns / 1ps

module tb_multiscale_pool;

    localparam int CLK_PER = 10;
    localparam int CH      = 4;    // small for easy hand-calc
    localparam int SEQ     = 10;
    localparam int LAST_K  = 5;
    localparam int WIN1    = 4;
    localparam int WIN2    = 8;
    localparam int OUT_DIM = CH * (1 + LAST_K + 2);  // 4*8 = 32

    logic clk = 0;
    logic rst_n;
    always #(CLK_PER/2) clk = ~clk;

    logic signed [7:0] x_in [CH];
    logic               x_valid;
    logic signed [7:0] pool_out [OUT_DIM];
    logic               done;

    multiscale_pool #(
        .CH(CH), .SEQ_LEN(SEQ), .LAST_K(LAST_K), .WIN1(WIN1), .WIN2(WIN2)
    ) dut (
        .clk(clk), .rst_n(rst_n), .clear(1'b0),
        .x_in(x_in), .x_valid(x_valid),
        .pool_out(pool_out), .done(done)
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

    // For test: feed timestep t with all channels = value
    task automatic feed_uniform(input int value);
        @(posedge clk); #1;
        for (int ch = 0; ch < CH; ch++)
            x_in[ch] = 8'(value);
        x_valid = 1'b1;
    endtask

    initial begin
        $display("========================================");
        $display("  tb_multiscale_pool — starting tests");
        $display("========================================");

        rst_n = 0; x_valid = 0;
        for (int i = 0; i < CH; i++) x_in[i] = 0;

        @(posedge clk); #1;
        @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;

        // ── Test 1: done not asserted before SEQ_LEN inputs ────────────
        $display("\n--- Test 1: done timing ---");
        check("done_before_input", int'(done), 0);

        // Feed 10 timesteps: t0=10, t1=20, t2=30, ..., t9=100
        // All channels get same value
        for (int t = 0; t < SEQ; t++) begin
            feed_uniform((t + 1) * 10);
        end
        @(posedge clk); #1;
        x_valid = 0;
        @(posedge clk); #1;

        check("done_after_10_inputs", int'(done), 1);

        // ── Test 2: Global mean ─────────────────────────────────────────
        // Values: 10,20,30,40,50,60,70,80,90,100
        // Sum = 550, mean = 550/10 = 55
        $display("\n--- Test 2: Global mean ---");
        for (int ch = 0; ch < CH; ch++)
            check($sformatf("global_mean[%0d]", ch), int'($signed(pool_out[ch])), 55);

        // ── Test 3: Last 5 flat ─────────────────────────────────────────
        // t5=60, t6=70, t7=80, t8=90, t9=100
        // pool_out[CH..CH+LAST_K*CH-1] = last 5 timesteps flattened
        $display("\n--- Test 3: Last-5 flat ---");
        begin
            int base_idx;
            base_idx = CH;
            for (int t = 0; t < LAST_K; t++) begin
                int expected_val;
                expected_val = (SEQ - LAST_K + t + 1) * 10;  // 60,70,80,90,100
                for (int ch = 0; ch < CH; ch++)
                    check($sformatf("last5[t%0d][ch%0d]", t, ch),
                          int'($signed(pool_out[base_idx + t * CH + ch])),
                          expected_val);
            end
        end

        // ── Test 4: Mean of last WIN1=4 timesteps ───────────────────────
        // t6=70, t7=80, t8=90, t9=100 → sum=340, mean=85
        $display("\n--- Test 4: Mean last-%0d ---", WIN1);
        begin
            int base_idx;
            base_idx = CH + LAST_K * CH;
            for (int ch = 0; ch < CH; ch++)
                check($sformatf("mean_%0d[%0d]", WIN1, ch),
                      int'($signed(pool_out[base_idx + ch])), 85);
        end

        // ── Test 5: Mean of last WIN2=8 timesteps ───────────────────────
        // t2=30, t3=40, ..., t9=100 → sum=30+40+50+60+70+80+90+100=520, mean=65
        $display("\n--- Test 5: Mean last-%0d ---", WIN2);
        begin
            int base_idx;
            base_idx = CH + LAST_K * CH + CH;
            for (int ch = 0; ch < CH; ch++)
                check($sformatf("mean_%0d[%0d]", WIN2, ch),
                      int'($signed(pool_out[base_idx + ch])), 65);
        end

        // ── Test 6: Non-uniform channels ────────────────────────────────
        $display("\n--- Test 6: Non-uniform channels ---");
        // Reset and feed with ch-specific values
        rst_n = 0;
        @(posedge clk); #1;
        @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;

        // Feed: x_in[ch] = (t+1) * (ch+1)
        for (int t = 0; t < SEQ; t++) begin
            @(posedge clk); #1;
            for (int ch = 0; ch < CH; ch++)
                x_in[ch] = 8'((t + 1) * (ch + 1));
            x_valid = 1'b1;
        end
        @(posedge clk); #1;
        x_valid = 0;
        @(posedge clk); #1;

        // Global mean for ch0: sum(1..10)/10 = 55/10 = 5  (int division: 55/10=5)
        // Actually: ch0 values = 1,2,3,...,10 → sum=55, mean=5
        // ch1 values = 2,4,6,...,20 → sum=110, mean=11
        // ch2 values = 3,6,9,...,30 → sum=165, mean=16
        // ch3 values = 4,8,12,...,40 → sum=220, mean=22
        check("nonunif_gmean_ch0", int'($signed(pool_out[0])), 5);
        check("nonunif_gmean_ch1", int'($signed(pool_out[1])), 11);
        check("nonunif_gmean_ch2", int'($signed(pool_out[2])), 16);
        check("nonunif_gmean_ch3", int'($signed(pool_out[3])), 22);

        $display("========================================");
        $display("  RESULTS: %0d PASSED, %0d FAILED", pass_cnt, fail_cnt);
        $display("========================================");
        if (fail_cnt == 0) $display("  *** ALL TESTS PASSED ***");
        $finish;
    end

endmodule
