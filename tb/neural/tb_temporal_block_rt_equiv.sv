module tb_temporal_block_rt_equiv;
    import nn_pkg::*;

    localparam string TB_SPI_GOLDEN_DIR = "weights/quantized_weights/golden/spi_eval/";

    localparam int C = 64;
    localparam int K = 3;
    localparam int T_LEN = 64;
    localparam int N_PAR = 8;

    localparam int DILATION_A = 2;
    localparam int DILATION_B = 4;
    localparam int SHIFT_C1_A = 14;
    localparam int SHIFT_C1_B = 14;
    localparam int SHIFT_C2 = 15;
    localparam int RES_A_SHIFT_A = 0;
    localparam int RES_B_SHIFT_A = 0;
    localparam int RES_A_SHIFT_B = -1;
    localparam int RES_B_SHIFT_B = -1;

    localparam int C1_W_ADDR_W = 11;
    localparam int C1_B_ADDR_W = 7;
    localparam int C2_W_ADDR_W = 11;
    localparam int C2_B_ADDR_W = 7;

    localparam int C1_TAPS = C * K;
    localparam int C2_TAPS = C * K;
    localparam int C1_W_COUNT = C * C1_TAPS;
    localparam int C2_W_COUNT = C * C2_TAPS;
    localparam int C1_W_BANK_DEPTH = C1_W_COUNT / N_PAR;
    localparam int C2_W_BANK_DEPTH = C2_W_COUNT / N_PAR;

    logic clk;
    logic rst_n;
    logic cfg_sel;
    logic x_valid;
    logic signed [15:0] x_data [C];

    logic flat_y_valid;
    logic signed [15:0] flat_y_data [C];
    logic banked_y_valid;
    logic signed [15:0] banked_y_data [C];
    logic fast_y_valid;
    logic signed [15:0] fast_y_data [C];

    logic flat_c1_w_rd_en;
    logic [C1_W_ADDR_W-1:0] flat_c1_w_rd_addr;
    logic signed [15:0] flat_c1_w_rd_data [N_PAR];
    logic flat_c1_b_rd_en;
    logic [C1_B_ADDR_W-1:0] flat_c1_b_rd_addr;
    logic signed [31:0] flat_c1_b_rd_data;
    logic flat_c2_w_rd_en;
    logic [C2_W_ADDR_W-1:0] flat_c2_w_rd_addr;
    logic signed [15:0] flat_c2_w_rd_data [N_PAR];
    logic flat_c2_b_rd_en;
    logic [C2_B_ADDR_W-1:0] flat_c2_b_rd_addr;
    logic signed [31:0] flat_c2_b_rd_data;

    logic banked_c1_w_rd_en;
    logic [C1_W_ADDR_W-1:0] banked_c1_w_rd_addr;
    logic signed [15:0] banked_c1_w_rd_data [N_PAR];
    logic banked_c1_b_rd_en;
    logic [C1_B_ADDR_W-1:0] banked_c1_b_rd_addr;
    logic signed [31:0] banked_c1_b_rd_data;
    logic banked_c2_w_rd_en;
    logic [C2_W_ADDR_W-1:0] banked_c2_w_rd_addr;
    logic signed [15:0] banked_c2_w_rd_data [N_PAR];
    logic banked_c2_b_rd_en;
    logic [C2_B_ADDR_W-1:0] banked_c2_b_rd_addr;
    logic signed [31:0] banked_c2_b_rd_data;

    logic fast_c1_w_rd_en;
    logic [C1_W_ADDR_W-1:0] fast_c1_w_rd_addr;
    logic signed [15:0] fast_c1_w_rd_data [N_PAR];
    logic fast_c1_b_rd_en;
    logic [C1_B_ADDR_W-1:0] fast_c1_b_rd_addr;
    logic signed [31:0] fast_c1_b_rd_data;
    logic fast_c2_w_rd_en;
    logic [C2_W_ADDR_W-1:0] fast_c2_w_rd_addr;
    logic signed [15:0] fast_c2_w_rd_data [N_PAR];
    logic fast_c2_b_rd_en;
    logic [C2_B_ADDR_W-1:0] fast_c2_b_rd_addr;
    logic signed [31:0] fast_c2_b_rd_data;
    logic fast_sk_w_rd_en;
    logic [0:0] fast_sk_w_rd_addr;
    logic signed [15:0] fast_sk_w_rd_data [N_PAR];
    logic fast_sk_b_rd_en;
    logic [0:0] fast_sk_b_rd_addr;
    logic signed [31:0] fast_sk_b_rd_data;

    logic signed [15:0] flat_c1_wmem [0:C1_W_COUNT-1];
    logic signed [15:0] flat_c2_wmem [0:C2_W_COUNT-1];
    logic signed [31:0] c1_bmem [0:C-1];
    logic signed [31:0] c2_bmem [0:C-1];

    logic signed [15:0] banked_c1_wmem [N_PAR][0:C1_W_BANK_DEPTH-1];
    logic signed [15:0] banked_c2_wmem [N_PAR][0:C2_W_BANK_DEPTH-1];

    logic signed [15:0] input_b0 [0:C*T_LEN-1];
    logic signed [15:0] expected_b1 [0:C*T_LEN-1];

    integer flat_y_count;
    integer banked_y_count;
    integer fast_y_count;
    integer flat_vs_expected_mismatches;
    integer flat_vs_banked_mismatches;
    integer fast_vs_expected_mismatches;
    integer flat_vs_fast_mismatches;
    integer flat_hold_vs_fast_mismatches;
    integer flat_hold_vs_expected_mismatches;

    function automatic int remap_idx(input int addr, input int lane, input int taps);
        int grp;
        begin
            grp = addr / taps;
            remap_idx = ((grp * N_PAR + lane) * taps) + (addr - grp * taps);
        end
    endfunction

    generate
        for (genvar p = 0; p < N_PAR; p++) begin : g_bank_load
            initial begin
                string c1_name;
                string c2_name;
                c1_name = $sformatf("%sb1_c1_w.hex.b%0d", TB_SPI_GOLDEN_DIR, p);
                c2_name = $sformatf("%sb1_c2_w.hex.b%0d", TB_SPI_GOLDEN_DIR, p);
                $readmemh(c1_name, banked_c1_wmem[p]);
                $readmemh(c2_name, banked_c2_wmem[p]);
            end
        end
    endgenerate

    initial begin
        $readmemh({TB_SPI_GOLDEN_DIR, "b1_c1_w.hex"}, flat_c1_wmem);
        $readmemh({TB_SPI_GOLDEN_DIR, "b1_c2_w.hex"}, flat_c2_wmem);
        $readmemh({TB_SPI_GOLDEN_DIR, "b1_c1_b.hex"}, c1_bmem);
        $readmemh({TB_SPI_GOLDEN_DIR, "b1_c2_b.hex"}, c2_bmem);
        $readmemh({TB_SPI_GOLDEN_DIR, "dbg_p0_tcn_b0_out.hex"}, input_b0);
        $readmemh({TB_SPI_GOLDEN_DIR, "dbg_p0_tcn_b1_out.hex"}, expected_b1);
    end

    always_ff @(posedge clk) begin
        if (flat_c1_w_rd_en)
            for (int p = 0; p < N_PAR; p++)
                flat_c1_w_rd_data[p] <= flat_c1_wmem[remap_idx(int'(flat_c1_w_rd_addr), p, C1_TAPS)];
        if (flat_c2_w_rd_en)
            for (int p = 0; p < N_PAR; p++)
                flat_c2_w_rd_data[p] <= flat_c2_wmem[remap_idx(int'(flat_c2_w_rd_addr), p, C2_TAPS)];
        if (flat_c1_b_rd_en)
            flat_c1_b_rd_data <= c1_bmem[int'(flat_c1_b_rd_addr)];
        if (flat_c2_b_rd_en)
            flat_c2_b_rd_data <= c2_bmem[int'(flat_c2_b_rd_addr)];
    end

    always_ff @(posedge clk) begin
        if (banked_c1_w_rd_en)
            for (int p = 0; p < N_PAR; p++)
                banked_c1_w_rd_data[p] <= banked_c1_wmem[p][int'(banked_c1_w_rd_addr)];
        if (banked_c2_w_rd_en)
            for (int p = 0; p < N_PAR; p++)
                banked_c2_w_rd_data[p] <= banked_c2_wmem[p][int'(banked_c2_w_rd_addr)];
        if (banked_c1_b_rd_en)
            banked_c1_b_rd_data <= c1_bmem[int'(banked_c1_b_rd_addr)];
        if (banked_c2_b_rd_en)
            banked_c2_b_rd_data <= c2_bmem[int'(banked_c2_b_rd_addr)];
    end

    always_ff @(posedge clk) begin
        if (fast_c1_w_rd_en)
            for (int p = 0; p < N_PAR; p++)
                fast_c1_w_rd_data[p] <= flat_c1_wmem[remap_idx(int'(fast_c1_w_rd_addr), p, C1_TAPS)];
        if (fast_c2_w_rd_en)
            for (int p = 0; p < N_PAR; p++)
                fast_c2_w_rd_data[p] <= flat_c2_wmem[remap_idx(int'(fast_c2_w_rd_addr), p, C2_TAPS)];
        if (fast_c1_b_rd_en)
            fast_c1_b_rd_data <= c1_bmem[int'(fast_c1_b_rd_addr)];
        if (fast_c2_b_rd_en)
            fast_c2_b_rd_data <= c2_bmem[int'(fast_c2_b_rd_addr)];
        if (fast_sk_b_rd_en)
            fast_sk_b_rd_data <= '0;
        if (fast_sk_w_rd_en)
            for (int p = 0; p < N_PAR; p++)
                fast_sk_w_rd_data[p] <= '0;
    end

    temporal_block_rt #(
        .C(C), .K(K), .T_LEN(T_LEN), .N_PAR(N_PAR),
        .DILATION_A(DILATION_A), .DILATION_B(DILATION_B),
        .SHIFT_C1_A(SHIFT_C1_A), .SHIFT_C1_B(SHIFT_C1_B),
        .RES_A_SHIFT_A(RES_A_SHIFT_A), .RES_A_SHIFT_B(RES_A_SHIFT_B),
        .RES_B_SHIFT_A(RES_B_SHIFT_A), .RES_B_SHIFT_B(RES_B_SHIFT_B),
        .SHIFT_C2(SHIFT_C2),
        .C1_W_ADDR_W(C1_W_ADDR_W), .C1_B_ADDR_W(C1_B_ADDR_W),
        .C2_W_ADDR_W(C2_W_ADDR_W), .C2_B_ADDR_W(C2_B_ADDR_W)
    ) dut_flat (
        .clk(clk), .rst_n(rst_n),
        .cfg_sel(cfg_sel),
        .x_valid(x_valid), .x_data(x_data),
        .y_valid(flat_y_valid), .y_data(flat_y_data),
        .c1_w_rd_en(flat_c1_w_rd_en), .c1_w_rd_addr(flat_c1_w_rd_addr), .c1_w_rd_data(flat_c1_w_rd_data),
        .c1_b_rd_en(flat_c1_b_rd_en), .c1_b_rd_addr(flat_c1_b_rd_addr), .c1_b_rd_data(flat_c1_b_rd_data),
        .c2_w_rd_en(flat_c2_w_rd_en), .c2_w_rd_addr(flat_c2_w_rd_addr), .c2_w_rd_data(flat_c2_w_rd_data),
        .c2_b_rd_en(flat_c2_b_rd_en), .c2_b_rd_addr(flat_c2_b_rd_addr), .c2_b_rd_data(flat_c2_b_rd_data)
    );

    temporal_block_rt #(
        .C(C), .K(K), .T_LEN(T_LEN), .N_PAR(N_PAR),
        .DILATION_A(DILATION_A), .DILATION_B(DILATION_B),
        .SHIFT_C1_A(SHIFT_C1_A), .SHIFT_C1_B(SHIFT_C1_B),
        .RES_A_SHIFT_A(RES_A_SHIFT_A), .RES_A_SHIFT_B(RES_A_SHIFT_B),
        .RES_B_SHIFT_A(RES_B_SHIFT_A), .RES_B_SHIFT_B(RES_B_SHIFT_B),
        .SHIFT_C2(SHIFT_C2),
        .C1_W_ADDR_W(C1_W_ADDR_W), .C1_B_ADDR_W(C1_B_ADDR_W),
        .C2_W_ADDR_W(C2_W_ADDR_W), .C2_B_ADDR_W(C2_B_ADDR_W)
    ) dut_banked (
        .clk(clk), .rst_n(rst_n),
        .cfg_sel(cfg_sel),
        .x_valid(x_valid), .x_data(x_data),
        .y_valid(banked_y_valid), .y_data(banked_y_data),
        .c1_w_rd_en(banked_c1_w_rd_en), .c1_w_rd_addr(banked_c1_w_rd_addr), .c1_w_rd_data(banked_c1_w_rd_data),
        .c1_b_rd_en(banked_c1_b_rd_en), .c1_b_rd_addr(banked_c1_b_rd_addr), .c1_b_rd_data(banked_c1_b_rd_data),
        .c2_w_rd_en(banked_c2_w_rd_en), .c2_w_rd_addr(banked_c2_w_rd_addr), .c2_w_rd_data(banked_c2_w_rd_data),
        .c2_b_rd_en(banked_c2_b_rd_en), .c2_b_rd_addr(banked_c2_b_rd_addr), .c2_b_rd_data(banked_c2_b_rd_data)
    );

    temporal_block_fast #(
        .C_IN(C), .C_OUT(C), .K(K), .DILATION(DILATION_A), .T_LEN(T_LEN), .N_PAR(N_PAR),
        .HAS_SKIP_PROJ(0),
        .IN_FRAC(9), .C1_W_FRAC(14), .C1_OUT_FRAC(9),
        .C2_W_FRAC(15), .C2_OUT_FRAC(9),
        .SK_W_FRAC(9), .SK_OUT_FRAC(9),
        .RES_A_SHIFT(RES_A_SHIFT_A), .RES_B_SHIFT(RES_B_SHIFT_A),
        .C1_W_ADDR_W(C1_W_ADDR_W), .C1_B_ADDR_W(C1_B_ADDR_W),
        .C2_W_ADDR_W(C2_W_ADDR_W), .C2_B_ADDR_W(C2_B_ADDR_W),
        .SK_W_ADDR_W(1), .SK_B_ADDR_W(1)
    ) dut_fast (
        .clk(clk), .rst_n(rst_n),
        .x_valid(x_valid), .x_data(x_data),
        .y_valid(fast_y_valid), .y_data(fast_y_data),
        .c1_w_rd_en(fast_c1_w_rd_en), .c1_w_rd_addr(fast_c1_w_rd_addr), .c1_w_rd_data(fast_c1_w_rd_data),
        .c1_b_rd_en(fast_c1_b_rd_en), .c1_b_rd_addr(fast_c1_b_rd_addr), .c1_b_rd_data(fast_c1_b_rd_data),
        .c2_w_rd_en(fast_c2_w_rd_en), .c2_w_rd_addr(fast_c2_w_rd_addr), .c2_w_rd_data(fast_c2_w_rd_data),
        .c2_b_rd_en(fast_c2_b_rd_en), .c2_b_rd_addr(fast_c2_b_rd_addr), .c2_b_rd_data(fast_c2_b_rd_data),
        .sk_w_rd_en(fast_sk_w_rd_en), .sk_w_rd_addr(fast_sk_w_rd_addr), .sk_w_rd_data(fast_sk_w_rd_data),
        .sk_b_rd_en(fast_sk_b_rd_en), .sk_b_rd_addr(fast_sk_b_rd_addr), .sk_b_rd_data(fast_sk_b_rd_data)
    );

    always #5 clk = ~clk;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            flat_y_count <= 0;
            banked_y_count <= 0;
            fast_y_count <= 0;
            flat_vs_expected_mismatches <= 0;
            flat_vs_banked_mismatches <= 0;
            fast_vs_expected_mismatches <= 0;
            flat_vs_fast_mismatches <= 0;
            flat_hold_vs_fast_mismatches <= 0;
            flat_hold_vs_expected_mismatches <= 0;
        end else begin
            if (flat_y_valid !== banked_y_valid) begin
                $display("VALID mismatch: flat=%0b banked=%0b flat_count=%0d banked_count=%0d",
                         flat_y_valid, banked_y_valid, flat_y_count, banked_y_count);
                flat_vs_banked_mismatches <= flat_vs_banked_mismatches + 1;
            end

            if (flat_y_valid !== fast_y_valid) begin
                $display("VALID mismatch: flat=%0b fast=%0b flat_count=%0d fast_count=%0d",
                         flat_y_valid, fast_y_valid, flat_y_count, fast_y_count);
                flat_vs_fast_mismatches <= flat_vs_fast_mismatches + 1;
            end

            if (fast_y_valid) begin
                for (int ch = 0; ch < C; ch++) begin
                    int golden_idx_hold;
                    golden_idx_hold = ch * T_LEN + fast_y_count;
                    if (flat_y_data[ch] !== fast_y_data[ch]) begin
                        if (flat_hold_vs_fast_mismatches < 16)
                            $display("FLAT-held vs FAST mismatch t=%0d ch=%0d flat_now=%0d fast=%0d",
                                     fast_y_count, ch, flat_y_data[ch], fast_y_data[ch]);
                        flat_hold_vs_fast_mismatches <= flat_hold_vs_fast_mismatches + 1;
                    end
                    if (flat_y_data[ch] !== expected_b1[golden_idx_hold]) begin
                        if (flat_hold_vs_expected_mismatches < 16)
                            $display("FLAT-held vs expected mismatch t=%0d ch=%0d flat_now=%0d exp=%0d",
                                     fast_y_count, ch, flat_y_data[ch], expected_b1[golden_idx_hold]);
                        flat_hold_vs_expected_mismatches <= flat_hold_vs_expected_mismatches + 1;
                    end
                end
            end

            if (flat_y_valid && banked_y_valid && fast_y_valid) begin
                for (int ch = 0; ch < C; ch++) begin
                    int golden_idx;
                    golden_idx = ch * T_LEN + flat_y_count;
                    if (flat_y_data[ch] !== expected_b1[golden_idx]) begin
                        if (flat_vs_expected_mismatches < 16)
                            $display("FLAT vs expected mismatch t=%0d ch=%0d flat=%0d exp=%0d",
                                     flat_y_count, ch, flat_y_data[ch], expected_b1[golden_idx]);
                        flat_vs_expected_mismatches <= flat_vs_expected_mismatches + 1;
                    end
                    if (flat_y_data[ch] !== banked_y_data[ch]) begin
                        if (flat_vs_banked_mismatches < 16)
                            $display("FLAT vs BANKED mismatch t=%0d ch=%0d flat=%0d banked=%0d",
                                     flat_y_count, ch, flat_y_data[ch], banked_y_data[ch]);
                        flat_vs_banked_mismatches <= flat_vs_banked_mismatches + 1;
                    end
                    if (fast_y_data[ch] !== expected_b1[golden_idx]) begin
                        if (fast_vs_expected_mismatches < 16)
                            $display("FAST vs expected mismatch t=%0d ch=%0d fast=%0d exp=%0d",
                                     flat_y_count, ch, fast_y_data[ch], expected_b1[golden_idx]);
                        fast_vs_expected_mismatches <= fast_vs_expected_mismatches + 1;
                    end
                    if (flat_y_data[ch] !== fast_y_data[ch]) begin
                        if (flat_vs_fast_mismatches < 16)
                            $display("FLAT vs FAST mismatch t=%0d ch=%0d flat=%0d fast=%0d",
                                     flat_y_count, ch, flat_y_data[ch], fast_y_data[ch]);
                        flat_vs_fast_mismatches <= flat_vs_fast_mismatches + 1;
                    end
                end
                flat_y_count <= flat_y_count + 1;
                banked_y_count <= banked_y_count + 1;
                fast_y_count <= fast_y_count + 1;
            end else begin
                if (flat_y_valid)
                    flat_y_count <= flat_y_count + 1;
                if (banked_y_valid)
                    banked_y_count <= banked_y_count + 1;
                if (fast_y_valid)
                    fast_y_count <= fast_y_count + 1;
            end
        end
    end

    initial begin
        clk = 1'b0;
        rst_n = 1'b0;
        cfg_sel = 1'b0;
        x_valid = 1'b0;
        for (int ch = 0; ch < C; ch++)
            x_data[ch] = '0;

        repeat (10) @(posedge clk);
        rst_n = 1'b1;
        repeat (5) @(posedge clk);

        $display("=== temporal_block_rt equivalence: Block 1 flat vs banked ===");
        for (int t = 0; t < T_LEN; t++) begin
            @(posedge clk);
            x_valid <= 1'b1;
            for (int ch = 0; ch < C; ch++)
                x_data[ch] <= input_b0[ch * T_LEN + t];
        end
        @(posedge clk);
        x_valid <= 1'b0;
        for (int ch = 0; ch < C; ch++)
            x_data[ch] <= '0;

        wait (flat_y_count == T_LEN && banked_y_count == T_LEN && fast_y_count == T_LEN);
        repeat (10) @(posedge clk);

        $display("flat outputs seen=%0d banked outputs seen=%0d fast outputs seen=%0d", flat_y_count, banked_y_count, fast_y_count);
        if (flat_vs_expected_mismatches == 0)
            $display("PASS: flat instance matches expected Block 1 golden");
        else
            $display("FAIL: flat instance mismatches expected Block 1 golden (%0d mismatches)", flat_vs_expected_mismatches);

        if (fast_vs_expected_mismatches == 0)
            $display("PASS: fast instance matches expected Block 1 golden");
        else
            $display("FAIL: fast instance mismatches expected Block 1 golden (%0d mismatches)", fast_vs_expected_mismatches);

        if (flat_vs_banked_mismatches == 0)
            $display("PASS: banked instance matches flat instance exactly");
        else
            $display("FAIL: banked instance mismatches flat instance (%0d mismatches)", flat_vs_banked_mismatches);

        if (flat_vs_fast_mismatches == 0)
            $display("PASS: rt flat instance matches fast instance exactly");
        else
            $display("FAIL: rt flat instance mismatches fast instance (%0d mismatches)", flat_vs_fast_mismatches);

        if (flat_hold_vs_fast_mismatches == 0)
            $display("PASS: rt data held one cycle later matches fast instance");
        else
            $display("FAIL: rt data held one cycle later mismatches fast instance (%0d mismatches)", flat_hold_vs_fast_mismatches);

        if (flat_hold_vs_expected_mismatches == 0)
            $display("PASS: rt data held one cycle later matches expected Block 1 golden");
        else
            $display("FAIL: rt data held one cycle later mismatches expected Block 1 golden (%0d mismatches)", flat_hold_vs_expected_mismatches);

        $finish;
    end

    initial begin
        #20_000_000;
        $display("TIMEOUT after 20ms");
        $finish;
    end

endmodule