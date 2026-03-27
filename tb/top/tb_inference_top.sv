// ============================================================================
// tb_inference_top.sv — Testbench for inference_top (TCN + FNN pipeline)
// ============================================================================
// Direct test of the inference pipeline without stream control.
// Feeds x_valid/x_data directly to test TCN backbone + concat + FNN.
// ============================================================================

module tb_inference_top;

    localparam int TCN_IN = 1;
    localparam int C = 64;
    localparam int K = 3;
    localparam int T_LEN = 64;
    localparam int N_PAR = 8;
    localparam int AUG_DIM = 24;
    localparam int D_HIDDEN = 128;
    localparam int D_OUT = 7;

    // Q-format parameters
    localparam int B0_IN_FRAC=12, B0_C1_W_FRAC=10, B0_C1_OUT_FRAC=8;
    localparam int B0_C2_W_FRAC=15, B0_C2_OUT_FRAC=9;
    localparam int B0_SK_W_FRAC=13, B0_SK_OUT_FRAC=10;
    localparam int B0_RES_A_SHIFT=-1, B0_RES_B_SHIFT=0;
    localparam int B1_IN_FRAC=10, B1_C1_W_FRAC=14, B1_C1_OUT_FRAC=9;
    localparam int B1_C2_W_FRAC=15, B1_C2_OUT_FRAC=10;
    localparam int B1_RES_A_SHIFT=-1, B1_RES_B_SHIFT=-1;
    localparam int B2_IN_FRAC=11, B2_C1_W_FRAC=14, B2_C1_OUT_FRAC=9;
    localparam int B2_C2_W_FRAC=15, B2_C2_OUT_FRAC=10;
    localparam int B2_RES_A_SHIFT=-2, B2_RES_B_SHIFT=-1;
    localparam int POOL_IN_FRAC=12, POOL_OUT_FRAC=15;
    localparam int AUG_FRAC = 11;
    localparam int CONCAT_FRAC = 11;
    localparam int FNN_L0_W_FRAC=11, FNN_L0_OUT_FRAC=12;
    localparam int FNN_L1_W_FRAC=11, FNN_L1_OUT_FRAC=9;
    localparam int FNN_L2_W_FRAC=15, FNN_L2_OUT_FRAC=12;

    // BRAM widths
    localparam int B0_C1_W_ADDR_W=5, B0_C1_B_ADDR_W=7;
    localparam int B0_C2_W_ADDR_W=11, B0_C2_B_ADDR_W=7;
    localparam int B0_SK_W_ADDR_W=3, B0_SK_B_ADDR_W=7;
    localparam int B1_C1_W_ADDR_W=11, B1_C1_B_ADDR_W=7;
    localparam int B1_C2_W_ADDR_W=11, B1_C2_B_ADDR_W=7;
    localparam int B2_C1_W_ADDR_W=11, B2_C1_B_ADDR_W=7;
    localparam int B2_C2_W_ADDR_W=11, B2_C2_B_ADDR_W=7;
    localparam int FL0_W_ADDR_W=14, FL0_B_ADDR_W=7;
    localparam int FL1_W_ADDR_W=14, FL1_B_ADDR_W=7;
    localparam int FL2_W_ADDR_W=10, FL2_B_ADDR_W=3;

    logic clk;
    logic rst_n;

    logic                    x_valid;
    logic signed [15:0]      x_data [TCN_IN];
    logic signed [15:0]     aug_data [AUG_DIM];

    logic                    y_valid;
    logic signed [15:0]      y_data [D_OUT];
    logic                    pool_valid;
    logic signed [15:0]     pool_data [C];

    // Weight BRAM ports - tie off for now (weights from hex)
    logic b0_c1_w_rd_en; logic [B0_C1_W_ADDR_W-1:0] b0_c1_w_rd_addr;
    logic signed [15:0] b0_c1_w_rd_data [N_PAR];
    logic b0_c1_b_rd_en; logic [B0_C1_B_ADDR_W-1:0] b0_c1_b_rd_addr;
    logic signed [31:0] b0_c1_b_rd_data;
    logic b0_c2_w_rd_en; logic [B0_C2_W_ADDR_W-1:0] b0_c2_w_rd_addr;
    logic signed [15:0] b0_c2_w_rd_data [N_PAR];
    logic b0_c2_b_rd_en; logic [B0_C2_B_ADDR_W-1:0] b0_c2_b_rd_addr;
    logic signed [31:0] b0_c2_b_rd_data;
    logic b0_sk_w_rd_en; logic [B0_SK_W_ADDR_W-1:0] b0_sk_w_rd_addr;
    logic signed [15:0] b0_sk_w_rd_data [N_PAR];
    logic b0_sk_b_rd_en; logic [B0_SK_B_ADDR_W-1:0] b0_sk_b_rd_addr;
    logic signed [31:0] b0_sk_b_rd_data;
    logic b1_c1_w_rd_en; logic [B1_C1_W_ADDR_W-1:0] b1_c1_w_rd_addr;
    logic signed [15:0] b1_c1_w_rd_data [N_PAR];
    logic b1_c1_b_rd_en; logic [B1_C1_B_ADDR_W-1:0] b1_c1_b_rd_addr;
    logic signed [31:0] b1_c1_b_rd_data;
    logic b1_c2_w_rd_en; logic [B1_C2_W_ADDR_W-1:0] b1_c2_w_rd_addr;
    logic signed [15:0] b1_c2_w_rd_data [N_PAR];
    logic b1_c2_b_rd_en; logic [B1_C2_B_ADDR_W-1:0] b1_c2_b_rd_addr;
    logic signed [31:0] b1_c2_b_rd_data;
    logic b2_c1_w_rd_en; logic [B2_C1_W_ADDR_W-1:0] b2_c1_w_rd_addr;
    logic signed [15:0] b2_c1_w_rd_data [N_PAR];
    logic b2_c1_b_rd_en; logic [B2_C1_B_ADDR_W-1:0] b2_c1_b_rd_addr;
    logic signed [31:0] b2_c1_b_rd_data;
    logic b2_c2_w_rd_en; logic [B2_C2_W_ADDR_W-1:0] b2_c2_w_rd_addr;
    logic signed [15:0] b2_c2_w_rd_data [N_PAR];
    logic b2_c2_b_rd_en; logic [B2_C2_B_ADDR_W-1:0] b2_c2_b_rd_addr;
    logic signed [31:0] b2_c2_b_rd_data;
    logic fl0_w_rd_en; logic [FL0_W_ADDR_W-1:0] fl0_w_rd_addr;
    logic signed [15:0] fl0_w_rd_data;
    logic fl0_b_rd_en; logic [FL0_B_ADDR_W-1:0] fl0_b_rd_addr;
    logic signed [31:0] fl0_b_rd_data;
    logic fl1_w_rd_en; logic [FL1_W_ADDR_W-1:0] fl1_w_rd_addr;
    logic signed [15:0] fl1_w_rd_data;
    logic fl1_b_rd_en; logic [FL1_B_ADDR_W-1:0] fl1_b_rd_addr;
    logic signed [31:0] fl1_b_rd_data;
    logic fl2_w_rd_en; logic [FL2_W_ADDR_W-1:0] fl2_w_rd_addr;
    logic signed [15:0] fl2_w_rd_data;
    logic fl2_b_rd_en; logic [FL2_B_ADDR_W-1:0] fl2_b_rd_addr;
    logic signed [31:0] fl2_b_rd_data;

    // Registered BRAM responses (1-cycle read latency, all zeros)
    always_ff @(posedge clk) begin
        for (int g = 0; g < N_PAR; g++) begin
            b0_c1_w_rd_data[g] <= 16'd0;
            b0_c2_w_rd_data[g] <= 16'd0;
            b0_sk_w_rd_data[g] <= 16'd0;
            b1_c1_w_rd_data[g] <= 16'd0;
            b1_c2_w_rd_data[g] <= 16'd0;
            b2_c1_w_rd_data[g] <= 16'd0;
            b2_c2_w_rd_data[g] <= 16'd0;
        end
        b0_c1_b_rd_data <= 32'd0;
        b0_c2_b_rd_data <= 32'd0;
        b0_sk_b_rd_data <= 32'd0;
        b1_c1_b_rd_data <= 32'd0;
        b1_c2_b_rd_data <= 32'd0;
        b2_c1_b_rd_data <= 32'd0;
        b2_c2_b_rd_data <= 32'd0;
        fl0_w_rd_data <= 16'd0;
        fl0_b_rd_data <= 32'd0;
        fl1_w_rd_data <= 16'd0;
        fl1_b_rd_data <= 32'd0;
        fl2_w_rd_data <= 16'd0;
        fl2_b_rd_data <= 32'd0;
    end

    inference_top #(
        .TCN_IN(TCN_IN), .C(C), .K(K), .T_LEN(T_LEN), .N_PAR(N_PAR),
        .AUG_DIM(AUG_DIM), .D_HIDDEN(D_HIDDEN), .D_OUT(D_OUT),
        .B0_IN_FRAC(B0_IN_FRAC), .B0_C1_W_FRAC(B0_C1_W_FRAC), .B0_C1_OUT_FRAC(B0_C1_OUT_FRAC),
        .B0_C2_W_FRAC(B0_C2_W_FRAC), .B0_C2_OUT_FRAC(B0_C2_OUT_FRAC),
        .B0_SK_W_FRAC(B0_SK_W_FRAC), .B0_SK_OUT_FRAC(B0_SK_OUT_FRAC),
        .B0_RES_A_SHIFT(B0_RES_A_SHIFT), .B0_RES_B_SHIFT(B0_RES_B_SHIFT),
        .B1_IN_FRAC(B1_IN_FRAC), .B1_C1_W_FRAC(B1_C1_W_FRAC), .B1_C1_OUT_FRAC(B1_C1_OUT_FRAC),
        .B1_C2_W_FRAC(B1_C2_W_FRAC), .B1_C2_OUT_FRAC(B1_C2_OUT_FRAC),
        .B1_RES_A_SHIFT(B1_RES_A_SHIFT), .B1_RES_B_SHIFT(B1_RES_B_SHIFT),
        .B2_IN_FRAC(B2_IN_FRAC), .B2_C1_W_FRAC(B2_C1_W_FRAC), .B2_C1_OUT_FRAC(B2_C1_OUT_FRAC),
        .B2_C2_W_FRAC(B2_C2_W_FRAC), .B2_C2_OUT_FRAC(B2_C2_OUT_FRAC),
        .B2_RES_A_SHIFT(B2_RES_A_SHIFT), .B2_RES_B_SHIFT(B2_RES_B_SHIFT),
        .POOL_IN_FRAC(POOL_IN_FRAC), .POOL_OUT_FRAC(POOL_OUT_FRAC),
        .AUG_FRAC(AUG_FRAC), .CONCAT_FRAC(CONCAT_FRAC),
        .FNN_L0_W_FRAC(FNN_L0_W_FRAC), .FNN_L0_OUT_FRAC(FNN_L0_OUT_FRAC),
        .FNN_L1_W_FRAC(FNN_L1_W_FRAC), .FNN_L1_OUT_FRAC(FNN_L1_OUT_FRAC),
        .FNN_L2_W_FRAC(FNN_L2_W_FRAC), .FNN_L2_OUT_FRAC(FNN_L2_OUT_FRAC),
        .B0_C1_W_ADDR_W(B0_C1_W_ADDR_W), .B0_C1_B_ADDR_W(B0_C1_B_ADDR_W),
        .B0_C2_W_ADDR_W(B0_C2_W_ADDR_W), .B0_C2_B_ADDR_W(B0_C2_B_ADDR_W),
        .B0_SK_W_ADDR_W(B0_SK_W_ADDR_W), .B0_SK_B_ADDR_W(B0_SK_B_ADDR_W),
        .B1_C1_W_ADDR_W(B1_C1_W_ADDR_W), .B1_C1_B_ADDR_W(B1_C1_B_ADDR_W),
        .B1_C2_W_ADDR_W(B1_C2_W_ADDR_W), .B1_C2_B_ADDR_W(B1_C2_B_ADDR_W),
        .B2_C1_W_ADDR_W(B2_C1_W_ADDR_W), .B2_C1_B_ADDR_W(B2_C1_B_ADDR_W),
        .B2_C2_W_ADDR_W(B2_C2_W_ADDR_W), .B2_C2_B_ADDR_W(B2_C2_B_ADDR_W),
        .FL0_W_ADDR_W(FL0_W_ADDR_W), .FL0_B_ADDR_W(FL0_B_ADDR_W),
        .FL1_W_ADDR_W(FL1_W_ADDR_W), .FL1_B_ADDR_W(FL1_B_ADDR_W),
        .FL2_W_ADDR_W(FL2_W_ADDR_W), .FL2_B_ADDR_W(FL2_B_ADDR_W)
    ) dut (
        .clk(clk), .rst_n(rst_n),
        .x_valid(x_valid), .x_data(x_data),
        .aug_data(aug_data),
        .y_valid(y_valid), .y_data(y_data),
        .pool_valid(pool_valid), .pool_data(pool_data),
        .b0_c1_w_rd_en(b0_c1_w_rd_en), .b0_c1_w_rd_addr(b0_c1_w_rd_addr), .b0_c1_w_rd_data(b0_c1_w_rd_data),
        .b0_c1_b_rd_en(b0_c1_b_rd_en), .b0_c1_b_rd_addr(b0_c1_b_rd_addr), .b0_c1_b_rd_data(b0_c1_b_rd_data),
        .b0_c2_w_rd_en(b0_c2_w_rd_en), .b0_c2_w_rd_addr(b0_c2_w_rd_addr), .b0_c2_w_rd_data(b0_c2_w_rd_data),
        .b0_c2_b_rd_en(b0_c2_b_rd_en), .b0_c2_b_rd_addr(b0_c2_b_rd_addr), .b0_c2_b_rd_data(b0_c2_b_rd_data),
        .b0_sk_w_rd_en(b0_sk_w_rd_en), .b0_sk_w_rd_addr(b0_sk_w_rd_addr), .b0_sk_w_rd_data(b0_sk_w_rd_data),
        .b0_sk_b_rd_en(b0_sk_b_rd_en), .b0_sk_b_rd_addr(b0_sk_b_rd_addr), .b0_sk_b_rd_data(b0_sk_b_rd_data),
        .b1_c1_w_rd_en(b1_c1_w_rd_en), .b1_c1_w_rd_addr(b1_c1_w_rd_addr), .b1_c1_w_rd_data(b1_c1_w_rd_data),
        .b1_c1_b_rd_en(b1_c1_b_rd_en), .b1_c1_b_rd_addr(b1_c1_b_rd_addr), .b1_c1_b_rd_data(b1_c1_b_rd_data),
        .b1_c2_w_rd_en(b1_c2_w_rd_en), .b1_c2_w_rd_addr(b1_c2_w_rd_addr), .b1_c2_w_rd_data(b1_c2_w_rd_data),
        .b1_c2_b_rd_en(b1_c2_b_rd_en), .b1_c2_b_rd_addr(b1_c2_b_rd_addr), .b1_c2_b_rd_data(b1_c2_b_rd_data),
        .b2_c1_w_rd_en(b2_c1_w_rd_en), .b2_c1_w_rd_addr(b2_c1_w_rd_addr), .b2_c1_w_rd_data(b2_c1_w_rd_data),
        .b2_c1_b_rd_en(b2_c1_b_rd_en), .b2_c1_b_rd_addr(b2_c1_b_rd_addr), .b2_c1_b_rd_data(b2_c1_b_rd_data),
        .b2_c2_w_rd_en(b2_c2_w_rd_en), .b2_c2_w_rd_addr(b2_c2_w_rd_addr), .b2_c2_w_rd_data(b2_c2_w_rd_data),
        .b2_c2_b_rd_en(b2_c2_b_rd_en), .b2_c2_b_rd_addr(b2_c2_b_rd_addr), .b2_c2_b_rd_data(b2_c2_b_rd_data),
        .fl0_w_rd_en(fl0_w_rd_en), .fl0_w_rd_addr(fl0_w_rd_addr), .fl0_w_rd_data(fl0_w_rd_data),
        .fl0_b_rd_en(fl0_b_rd_en), .fl0_b_rd_addr(fl0_b_rd_addr), .fl0_b_rd_data(fl0_b_rd_data),
        .fl1_w_rd_en(fl1_w_rd_en), .fl1_w_rd_addr(fl1_w_rd_addr), .fl1_w_rd_data(fl1_w_rd_data),
        .fl1_b_rd_en(fl1_b_rd_en), .fl1_b_rd_addr(fl1_b_rd_addr), .fl1_b_rd_data(fl1_b_rd_data),
        .fl2_w_rd_en(fl2_w_rd_en), .fl2_w_rd_addr(fl2_w_rd_addr), .fl2_w_rd_data(fl2_w_rd_data),
        .fl2_b_rd_en(fl2_b_rd_en), .fl2_b_rd_addr(fl2_b_rd_addr), .fl2_b_rd_data(fl2_b_rd_data)
    );

    always #5 clk = ~clk;

    int passed = 0;
    int failed = 0;
    int y_valid_count = 0;
    int pool_valid_count = 0;

    initial begin
        clk = 0;
        rst_n = 0;
        x_valid = 0;
        x_data[0] = 0;
        for (int i = 0; i < AUG_DIM; i++) aug_data[i] = 0;

        repeat (10) @(posedge clk);
        rst_n = 1;
        repeat (5) @(posedge clk);

        $display("=== Test: Inference pipeline (weights tied to 0) ===");
        
        // Feed T_LEN samples
        $display("Feeding %0d samples to TCN...", T_LEN);
        for (int t = 0; t < T_LEN; t++) begin
            x_data[0] = 16'd100;  // Simple constant input
            x_valid = 1;
            @(posedge clk);
        end
        x_valid = 0;
        
        $display("Done feeding, waiting for output...");
        
        // Event-driven wait with progress (pipeline needs ~500K+ cycles)
        for (int cyc = 0; cyc < 2_000_000; cyc++) begin
            @(posedge clk);
            if (cyc % 200_000 == 0 && cyc > 0)
                $display("  progress: cycle %0d pool=%0d y=%0d", cyc, pool_valid_count, y_valid_count);
            if (y_valid_count > 0) begin
                $display("  y_valid fired at cycle %0d", cyc);
                break;
            end
        end
        
        $display("pool_valid observed %0d times", pool_valid_count);
        $display("y_valid observed %0d times", y_valid_count);
        
        if (pool_valid_count > 0) begin
            $display("PASS: pool_valid fired");
            passed = passed + 1;
        end else begin
            $display("FAIL: pool_valid never fired");
            failed = failed + 1;
        end
        
        if (y_valid_count > 0) begin
            $display("PASS: y_valid fired");
            passed = passed + 1;
        end else begin
            $display("FAIL: y_valid never fired");
            failed = failed + 1;
        end

        $display("\n=== Summary: passed=%0d failed=%0d ===", passed, failed);
        $finish;
    end

    // Count valid pulses
    always @(posedge clk) begin
        if (pool_valid) pool_valid_count = pool_valid_count + 1;
        if (y_valid) y_valid_count = y_valid_count + 1;
    end

    initial begin
        #500_000_000;
        $display("TIMEOUT at 50ms");
        $finish;
    end

endmodule