// ============================================================================
// multiscale_pool.sv — Multi-Scale Pooling (INT8)
// ============================================================================
// Matches PyTorch MultiScalePoolSmall:
//   1. global_mean : mean over all SEQ_LEN timesteps      → CH values
//   2. last5_flat  : last 5 timesteps flattened            → CH*5 values
//   3. mean10      : mean over last 10 timesteps           → CH values
//   4. mean20      : mean over last 20 timesteps           → CH values
//   Total output: CH*(1 + 5 + 1 + 1) = CH*8 values
//
// Operation:
//   - Streaming input: one CH-wide timestep per clock with x_valid
//   - Internally buffers SEQ_LEN timesteps in a shift register
//   - After SEQ_LEN valid inputs, asserts `done` and computes all pools
//   - Pooling outputs are available combinationally when done=1
//
// Division for mean: uses right-shift approximation
//   mean_50 ≈ sum / 64  (>>6, slight underestimate)
//   mean_10 ≈ sum / 16  (>>4, slight overestimate, then >>>1 correction)
//   mean_20 ≈ sum / 32  (>>5, slight overestimate)
//
// Actually: we use exact integer division via repeated subtract or
// simply accumulate and divide. For FPGA we use >>> with rounding.
// ============================================================================

module multiscale_pool #(
    parameter int CH      = 16,
    parameter int SEQ_LEN = 50,
    parameter int LAST_K  = 5,
    parameter int WIN1    = 10,
    parameter int WIN2    = 20
)(
    input  logic                        clk,
    input  logic                        rst_n,
    input  logic                        clear,

    // Streaming input: one timestep per clock
    input  logic signed [7:0]           x_in   [CH],
    input  logic                        x_valid,

    // Pooled output (active when done=1)
    output logic signed [7:0]           pool_out [CH * (1 + LAST_K + 2)],
    output logic                        done
);

    localparam int OUT_DIM = CH * (1 + LAST_K + 2);  // 128 for CH=16

    // ── Timestep buffer ──────────────────────────────────────────────────
    logic signed [7:0] ts_buf [SEQ_LEN][CH];
    int unsigned       cnt;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cnt <= 0;
        end else if (clear) begin
            cnt <= 0;
        end else if (x_valid) begin
            // Shift buffer: newest at index cnt
            for (int ch = 0; ch < CH; ch++)
                ts_buf[cnt % SEQ_LEN][ch] <= x_in[ch];
            if (cnt < SEQ_LEN)
                cnt <= cnt + 1;
            else
                cnt <= cnt;  // saturate — we don't expect more than SEQ_LEN
        end
    end

    assign done = (cnt == unsigned'(SEQ_LEN));

    // ── Saturation helper ───────────────────────────────────────────────
    function automatic logic signed [7:0] sat8(input int v);
        if (v > 127)       return 8'sd127;
        else if (v < -128) return -8'sd128;
        else               return 8'(v);
    endfunction

    // ── Pooling logic (combinational, valid when done=1) ─────────────────
    /* verilator lint_off LATCH */
    always_comb begin
        for (int i = 0; i < OUT_DIM; i++)
            pool_out[i] = 8'sd0;

        if (done) begin
            // ── 1. Global mean (all SEQ_LEN timesteps) ──────────────────
            for (int ch = 0; ch < CH; ch++) begin
                automatic int sum_g = 0;
                for (int t = 0; t < SEQ_LEN; t++)
                    sum_g = sum_g + int'(ts_buf[t][ch]);
                pool_out[ch] = sat8(sum_g / SEQ_LEN);
            end

            // ── 2. Last 5 timesteps, flattened ──────────────────────────
            for (int t = 0; t < LAST_K; t++)
                for (int ch = 0; ch < CH; ch++)
                    pool_out[CH + t * CH + ch] = ts_buf[SEQ_LEN - LAST_K + t][ch];

            // ── 3. Mean of last WIN1=10 timesteps ───────────────────────
            for (int ch = 0; ch < CH; ch++) begin
                automatic int sum_w = 0;
                for (int t = SEQ_LEN - WIN1; t < SEQ_LEN; t++)
                    sum_w = sum_w + int'(ts_buf[t][ch]);
                pool_out[CH + LAST_K * CH + ch] = sat8(sum_w / WIN1);
            end

            // ── 4. Mean of last WIN2=20 timesteps ───────────────────────
            for (int ch = 0; ch < CH; ch++) begin
                automatic int sum_w = 0;
                for (int t = SEQ_LEN - WIN2; t < SEQ_LEN; t++)
                    sum_w = sum_w + int'(ts_buf[t][ch]);
                pool_out[CH + LAST_K * CH + CH + ch] = sat8(sum_w / WIN2);
            end
        end
    end
    /* verilator lint_on LATCH */

endmodule
