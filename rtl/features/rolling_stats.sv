// ============================================================================
// rolling_stats.sv — Incremental Rolling Mean and Std-Dev (INT16 Fixed-Point)
// ============================================================================
// Maintains 9 rolling means (windows: 5,10,15,30,60,180,360,720,1440)
// and 4 rolling stds (windows: 15,60,360,1440) = 13 features total.
// All values INT16 Q8.7. Streaming interface.
// ============================================================================

module rolling_stats #(
    parameter int WIDTH     = 16,
    parameter int FRAC_BITS = 7,
    parameter int BUF_DEPTH = 1440
)(
    input  logic                        clk,
    input  logic                        rst_n,

    input  logic signed [WIDTH-1:0]     sample,
    input  logic                        sample_valid,

    output logic [$clog2(BUF_DEPTH)-1:0] cb_rd_lag,
    input  logic signed [WIDTH-1:0]      cb_rd_data,
    input  logic [$clog2(BUF_DEPTH):0]   cb_count,

    output logic signed [WIDTH-1:0]     means [9],
    output logic signed [WIDTH-1:0]     stds  [4],
    output logic                        out_valid
);

    localparam int MEAN_WINS [9] = '{5, 10, 15, 30, 60, 180, 360, 720, 1440};
    localparam int STD_WINS  [4] = '{15, 60, 360, 1440};
    localparam int STD_MEAN_IDX [4] = '{2, 4, 6, 8};

    logic signed [31:0] sums    [9];
    logic signed [47:0] sum_sqs [4];

    typedef enum logic [1:0] {
        S_IDLE,
        S_READ_LAGS,
        S_COMPUTE,
        S_OUTPUT
    } state_t;

    state_t state;
    logic [3:0] rd_idx;
    logic signed [WIDTH-1:0] old_vals [9];
    logic signed [WIDTH-1:0] new_sample_r;

    function automatic logic signed [WIDTH-1:0] sat16(input logic signed [31:0] v);
        if (v > 32'sd32767)       return 16'sd32767;
        else if (v < -32'sd32768) return -16'sd32768;
        else                      return WIDTH'(v);
    endfunction

    function automatic logic [15:0] isqrt32(input logic [31:0] val);
        logic [31:0] root, trial;
        root = 0;
        for (int i = 15; i >= 0; i--) begin
            trial = root | (32'(1) << i);
            if (trial * trial <= val)
                root = trial;
        end
        return root[15:0];
    endfunction

    // ── Combinational: compute means and stds from current accumulators ──
    logic signed [WIDTH-1:0] means_comb [9];
    logic signed [WIDTH-1:0] stds_comb  [4];
    logic signed [31:0] new_sq_val;
    logic signed [31:0] old_sq_vals [4];

    /* verilator lint_off LATCH */
    always_comb begin
        new_sq_val = 32'(new_sample_r) * 32'(new_sample_r);
        for (int i = 0; i < 4; i++)
            old_sq_vals[i] = 32'(old_vals[STD_MEAN_IDX[i]]) * 32'(old_vals[STD_MEAN_IDX[i]]);

        for (int i = 0; i < 9; i++) begin
            automatic logic [$clog2(BUF_DEPTH):0] eff_count;
            eff_count = (cb_count < ($clog2(BUF_DEPTH)+1)'(MEAN_WINS[i]))
                      ? cb_count : ($clog2(BUF_DEPTH)+1)'(MEAN_WINS[i]);
            if (eff_count == 0)
                means_comb[i] = '0;
            else
                means_comb[i] = sat16(sums[i] / 32'(signed'({1'b0, eff_count})));
        end

        for (int i = 0; i < 4; i++) begin
            automatic int mi = STD_MEAN_IDX[i];
            automatic logic [$clog2(BUF_DEPTH):0] eff_count;
            eff_count = (cb_count < ($clog2(BUF_DEPTH)+1)'(STD_WINS[i]))
                      ? cb_count : ($clog2(BUF_DEPTH)+1)'(STD_WINS[i]);
            if (eff_count < 2) begin
                stds_comb[i] = '0;
            end else begin
                automatic logic signed [31:0] mean_val;
                automatic logic signed [47:0] mean_sq;
                automatic logic signed [47:0] var_val;
                automatic logic [31:0] var_unsigned;
                mean_val = sums[mi] / 32'(signed'({1'b0, eff_count}));
                mean_sq  = 48'(mean_val) * 48'(mean_val);
                var_val  = sum_sqs[i] / 48'(signed'({1'b0, eff_count})) - mean_sq;
                if (var_val < 0) var_unsigned = '0;
                else             var_unsigned = 32'(var_val);
                stds_comb[i] = WIDTH'(isqrt32(var_unsigned));
            end
        end
    end
    /* verilator lint_on LATCH */

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= S_IDLE;
            rd_idx       <= '0;
            out_valid    <= 1'b0;
            new_sample_r <= '0;
            for (int i = 0; i < 9; i++) begin
                sums[i]    <= '0;
                means[i]   <= '0;
                old_vals[i] <= '0;
            end
            for (int i = 0; i < 4; i++) begin
                sum_sqs[i] <= '0;
                stds[i]    <= '0;
            end
        end else begin
            out_valid <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (sample_valid) begin
                        new_sample_r <= sample;
                        rd_idx <= '0;
                        state  <= S_READ_LAGS;
                    end
                end

                S_READ_LAGS: begin
                    // Capture current read data (lag set by comb block for rd_idx)
                    old_vals[rd_idx] <= cb_rd_data;

                    if (rd_idx < 4'd8) begin
                        rd_idx <= rd_idx + 1;
                    end else begin
                        state <= S_COMPUTE;
                    end
                end

                S_COMPUTE: begin
                    for (int i = 0; i < 9; i++) begin
                        if (cb_count >= ($clog2(BUF_DEPTH)+1)'(MEAN_WINS[i]))
                            sums[i] <= sums[i] + 32'(new_sample_r) - 32'(old_vals[i]);
                        else
                            sums[i] <= sums[i] + 32'(new_sample_r);
                    end

                    for (int i = 0; i < 4; i++) begin
                        if (cb_count >= ($clog2(BUF_DEPTH)+1)'(STD_WINS[i]))
                            sum_sqs[i] <= sum_sqs[i] + 48'(new_sq_val) - 48'(old_sq_vals[i]);
                        else
                            sum_sqs[i] <= sum_sqs[i] + 48'(new_sq_val);
                    end

                    state <= S_OUTPUT;
                end

                S_OUTPUT: begin
                    for (int i = 0; i < 9; i++)
                        means[i] <= means_comb[i];
                    for (int i = 0; i < 4; i++)
                        stds[i] <= stds_comb[i];
                    out_valid <= 1'b1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

    always_comb begin
        cb_rd_lag = '0;
        if (state == S_READ_LAGS)
            cb_rd_lag = $clog2(BUF_DEPTH)'(MEAN_WINS[rd_idx]);
    end

endmodule
