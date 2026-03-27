// ============================================================================
// tb_temporal_block_fast.sv — Standalone testbench for Block 0
// ============================================================================
// Tests temporal_block_fast (C_IN=1, C_OUT=64, K=3, D=1, HAS_SKIP_PROJ=1)
// with known input and compares output against Python golden vectors.
//
// Usage:
//   source /tools/Xilinx/Vivado/2019.2/settings64.sh
//   cd EdgeAI-FPGA-Hackathon
//   xvlog -sv rtl_final/pkg/nn_pkg.sv rtl_final/primitives/mac.sv \
//       rtl_final/primitives/mac_array.sv rtl_final/neural/temporal_block_fast.sv \
//       tb/neural/tb_temporal_block_fast.sv
//   xelab -debug typical -s tb_b0_sim work.tb_temporal_block_fast
//   xsim tb_b0_sim -runall
// ============================================================================
`timescale 1ns / 1ps

module tb_temporal_block_fast;
    import nn_pkg::*;

    // ── Parameters matching RTL defaults for Block 0 ─────────────────
    localparam int C_IN       = 1;
    localparam int C_OUT      = 64;
    localparam int K          = 3;
    localparam int DILATION   = 1;
    localparam int T_LEN      = 64;
    localparam int N_PAR      = 8;
    localparam int HAS_SKIP   = 1;

    // Q-format (RTL hardcoded defaults from system_top_stream.sv)
    localparam int IN_FRAC      = 12;
    localparam int C1_W_FRAC    = 10;
    localparam int C1_OUT_FRAC  = 8;
    localparam int C2_W_FRAC    = 15;
    localparam int C2_OUT_FRAC  = 9;
    localparam int SK_W_FRAC    = 13;
    localparam int SK_OUT_FRAC  = 10;
    localparam int RES_A_SHIFT  = -1;
    localparam int RES_B_SHIFT  = 0;

    // Address widths
    localparam int C1_W_ADDR_W = 5;
    localparam int C2_W_ADDR_W = 11;
    localparam int SK_W_ADDR_W = 3;
    localparam int C1_B_ADDR_W = 7;
    localparam int C2_B_ADDR_W = 7;
    localparam int SK_B_ADDR_W = 7;

    // Weight counts
    localparam int C1_TAPS     = C_IN * K;          // 3
    localparam int C2_TAPS     = C_OUT * K;          // 192
    localparam int SK_TAPS     = C_IN;               // 1
    localparam int C1_W_COUNT  = C_OUT * C1_TAPS;    // 192
    localparam int C2_W_COUNT  = C_OUT * C2_TAPS;    // 12288
    localparam int SK_W_COUNT  = C_OUT * SK_TAPS;    // 64

    // ── Signals ──────────────────────────────────────────────────────
    logic        clk, rst_n;
    logic        x_valid;
    logic signed [15:0] x_data [C_IN];
    logic        y_valid;
    logic signed [15:0] y_data [C_OUT];

    // Weight BRAM interface
    logic                    c1_w_rd_en;
    logic [C1_W_ADDR_W-1:0] c1_w_rd_addr;
    logic signed [15:0]     c1_w_rd_data [N_PAR];
    logic                    c1_b_rd_en;
    logic [C1_B_ADDR_W-1:0] c1_b_rd_addr;
    logic signed [31:0]     c1_b_rd_data;

    logic                    c2_w_rd_en;
    logic [C2_W_ADDR_W-1:0] c2_w_rd_addr;
    logic signed [15:0]     c2_w_rd_data [N_PAR];
    logic                    c2_b_rd_en;
    logic [C2_B_ADDR_W-1:0] c2_b_rd_addr;
    logic signed [31:0]     c2_b_rd_data;

    logic                    sk_w_rd_en;
    logic [SK_W_ADDR_W-1:0] sk_w_rd_addr;
    logic signed [15:0]     sk_w_rd_data [N_PAR];
    logic                    sk_b_rd_en;
    logic [SK_B_ADDR_W-1:0] sk_b_rd_addr;
    logic signed [31:0]     sk_b_rd_data;

    // ── Weight memories (flat, like system_top_stream g_flat_tcn_weight_mem) ─
    logic signed [15:0] c1_wmem [0:C1_W_COUNT-1];
    logic signed [15:0] c2_wmem [0:C2_W_COUNT-1];
    logic signed [15:0] sk_wmem [0:SK_W_COUNT-1];
    logic signed [31:0] c1_bmem [0:C_OUT-1];
    logic signed [31:0] c2_bmem [0:C_OUT-1];
    logic signed [31:0] sk_bmem [0:C_OUT-1];

    // ── Input and expected output ────────────────────────────────────
    logic signed [15:0] input_data [0:T_LEN-1];
    logic signed [15:0] expected   [0:T_LEN*C_OUT-1];

    // ── remap_idx — same function as system_top_stream.sv ────────────
    function automatic int remap_idx(input int addr, input int lane, input int taps);
        int grp;
        grp = addr / taps;
        remap_idx = ((grp * N_PAR + lane) * taps) + (addr - grp * taps);
    endfunction

    // ── Load memories ────────────────────────────────────────────────
    initial begin
        $readmemh("tb/golden/block_eval/b0_c1_w.hex", c1_wmem);
        $readmemh("tb/golden/block_eval/b0_c2_w.hex", c2_wmem);
        $readmemh("tb/golden/block_eval/b0_sk_w.hex", sk_wmem);
        $readmemh("tb/golden/block_eval/b0_c1_b.hex", c1_bmem);
        $readmemh("tb/golden/block_eval/b0_c2_b.hex", c2_bmem);
        $readmemh("tb/golden/block_eval/b0_sk_b.hex", sk_bmem);
        $readmemh("tb/golden/block_eval/b0_input.hex", input_data);
        $readmemh("tb/golden/block_eval/b0_expected.hex", expected);
    end

    // ── Weight BRAM read model (1-cycle latency, remap_idx) ──────────
    always_ff @(posedge clk) begin
        if (c1_w_rd_en)
            for (int p = 0; p < N_PAR; p++)
                c1_w_rd_data[p] <= c1_wmem[remap_idx(int'(c1_w_rd_addr), p, C1_TAPS)];
        if (c2_w_rd_en)
            for (int p = 0; p < N_PAR; p++)
                c2_w_rd_data[p] <= c2_wmem[remap_idx(int'(c2_w_rd_addr), p, C2_TAPS)];
        if (sk_w_rd_en)
            for (int p = 0; p < N_PAR; p++)
                sk_w_rd_data[p] <= sk_wmem[remap_idx(int'(sk_w_rd_addr), p, SK_TAPS)];
        if (c1_b_rd_en)
            c1_b_rd_data <= c1_bmem[int'(c1_b_rd_addr)];
        if (c2_b_rd_en)
            c2_b_rd_data <= c2_bmem[int'(c2_b_rd_addr)];
        if (sk_b_rd_en)
            sk_b_rd_data <= sk_bmem[int'(sk_b_rd_addr)];
    end

    // ── DUT ──────────────────────────────────────────────────────────
    temporal_block_fast #(
        .C_IN(C_IN), .C_OUT(C_OUT), .K(K), .DILATION(DILATION),
        .T_LEN(T_LEN), .N_PAR(N_PAR), .HAS_SKIP_PROJ(HAS_SKIP),
        .IN_FRAC(IN_FRAC), .C1_W_FRAC(C1_W_FRAC), .C1_OUT_FRAC(C1_OUT_FRAC),
        .C2_W_FRAC(C2_W_FRAC), .C2_OUT_FRAC(C2_OUT_FRAC),
        .SK_W_FRAC(SK_W_FRAC), .SK_OUT_FRAC(SK_OUT_FRAC),
        .RES_A_SHIFT(RES_A_SHIFT), .RES_B_SHIFT(RES_B_SHIFT),
        .C1_W_ADDR_W(C1_W_ADDR_W), .C2_W_ADDR_W(C2_W_ADDR_W), .SK_W_ADDR_W(SK_W_ADDR_W),
        .C1_B_ADDR_W(C1_B_ADDR_W), .C2_B_ADDR_W(C2_B_ADDR_W), .SK_B_ADDR_W(SK_B_ADDR_W)
    ) dut (
        .clk(clk), .rst_n(rst_n),
        .x_valid(x_valid), .x_data(x_data),
        .y_valid(y_valid), .y_data(y_data),
        .c1_w_rd_en(c1_w_rd_en), .c1_w_rd_addr(c1_w_rd_addr), .c1_w_rd_data(c1_w_rd_data),
        .c1_b_rd_en(c1_b_rd_en), .c1_b_rd_addr(c1_b_rd_addr), .c1_b_rd_data(c1_b_rd_data),
        .c2_w_rd_en(c2_w_rd_en), .c2_w_rd_addr(c2_w_rd_addr), .c2_w_rd_data(c2_w_rd_data),
        .c2_b_rd_en(c2_b_rd_en), .c2_b_rd_addr(c2_b_rd_addr), .c2_b_rd_data(c2_b_rd_data),
        .sk_w_rd_en(sk_w_rd_en), .sk_w_rd_addr(sk_w_rd_addr), .sk_w_rd_data(sk_w_rd_data),
        .sk_b_rd_en(sk_b_rd_en), .sk_b_rd_addr(sk_b_rd_addr), .sk_b_rd_data(sk_b_rd_data)
    );

    // ── Clock ────────────────────────────────────────────────────────
    always #5 clk = ~clk;

    // ── Output capture ───────────────────────────────────────────────
    integer y_count;
    integer mismatches;
    logic signed [15:0] captured [0:T_LEN*C_OUT-1];

    always @(posedge clk) begin
        if (!rst_n) begin
            y_count <= 0;
        end else if (y_valid) begin
            for (int c = 0; c < C_OUT; c++) begin
                captured[y_count * C_OUT + c] <= y_data[c];
            end
            // Print first few timesteps for debug
            if (y_count < 4 || y_count == T_LEN - 1)
                $display("  y_valid t=%0d: ch[0..7] = %0d %0d %0d %0d %0d %0d %0d %0d",
                    y_count, y_data[0], y_data[1], y_data[2], y_data[3],
                    y_data[4], y_data[5], y_data[6], y_data[7]);
            y_count <= y_count + 1;
        end
    end

    // ── Main test ────────────────────────────────────────────────────
    initial begin
        clk = 0; rst_n = 0; x_valid = 0;
        x_data[0] = 0;
        mismatches = 0;

        // Reset
        repeat (10) @(posedge clk);
        rst_n = 1;
        repeat (5) @(posedge clk);

        $display("=== Block 0 Testbench: Feeding %0d timesteps ===", T_LEN);

        // Feed input data — one sample per clock
        for (int i = 0; i < T_LEN; i++) begin
            @(posedge clk);
            x_valid <= 1'b1;
            x_data[0] <= input_data[i];
        end
        @(posedge clk);
        x_valid <= 1'b0;

        // Wait for all outputs to emerge
        wait (y_count == T_LEN);
        repeat (10) @(posedge clk);

        // Compare
        $display("=== Comparing %0d output timesteps ===", T_LEN);
        for (int t = 0; t < T_LEN; t++) begin
            for (int c = 0; c < C_OUT; c++) begin
                if (captured[t * C_OUT + c] !== expected[t * C_OUT + c]) begin
                    if (mismatches < 30)
                        $display("  MISMATCH t=%0d ch=%0d: RTL=%0d expected=%0d",
                            t, c, captured[t*C_OUT+c], expected[t*C_OUT+c]);
                    mismatches = mismatches + 1;
                end
            end
        end

        if (mismatches == 0)
            $display("PASS: All %0d values match!", T_LEN * C_OUT);
        else
            $display("FAIL: %0d / %0d mismatches", mismatches, T_LEN * C_OUT);

        $finish;
    end

    // Timeout
    initial begin
        #10_000_000;
        $display("TIMEOUT after 10ms");
        $finish;
    end

endmodule
