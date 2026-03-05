// ============================================================================
// last_vals_and_deltas.sv — Last-5 Values + 4 Lag Deltas (INT16 Fixed-Point)
// ============================================================================
// Produces 9 features:
//   5 raw values : p(t-4), p(t-3), p(t-2), p(t-1), p(t)
//   4 lag deltas : p(t) - p(t-1), p(t) - p(t-5),
//                  p(t) - p(t-15), p(t) - p(t-30)
//
// Uses the circular buffer's lag-read to fetch historical values.
// FSM reads 7 distinct lags (0,1,2,3,4,5,15,30) then computes.
//
// Latency: ~10 cycles (7 lag reads + compute + output).
// ============================================================================

module last_vals_and_deltas #(
    parameter int WIDTH     = 16,
    parameter int BUF_DEPTH = 1440
)(
    input  logic                        clk,
    input  logic                        rst_n,

    input  logic signed [WIDTH-1:0]     sample,
    input  logic                        sample_valid,

    // Circular buffer read interface
    output logic [$clog2(BUF_DEPTH)-1:0] cb_rd_lag,
    input  logic signed [WIDTH-1:0]      cb_rd_data,
    input  logic [$clog2(BUF_DEPTH):0]   cb_count,

    // Outputs
    output logic signed [WIDTH-1:0]     last_vals [5],    // p(t-4)..p(t)
    output logic signed [WIDTH-1:0]     lag_deltas [4],   // Δ1, Δ5, Δ15, Δ30
    output logic                        out_valid
);

    localparam int ADDR_W = $clog2(BUF_DEPTH);

    // Lags to read: 0,1,2,3,4 for last_vals; 1,5,15,30 for deltas
    // Combined unique lags: 0,1,2,3,4,5,15,30 = 8 reads
    localparam int N_READS = 8;
    localparam int READ_LAGS [N_READS] = '{0, 1, 2, 3, 4, 5, 15, 30};

    typedef enum logic [1:0] {
        S_IDLE,
        S_READ,
        S_OUTPUT
    } state_t;

    state_t state;
    logic [3:0] rd_idx;
    logic signed [WIDTH-1:0] vals [N_READS];  // cached lag read values

    // Saturation
    function automatic logic signed [WIDTH-1:0] sat16(input logic signed [31:0] v);
        if (v > 32'sd32767)       return 16'sd32767;
        else if (v < -32'sd32768) return -16'sd32768;
        else                      return WIDTH'(v);
    endfunction

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state     <= S_IDLE;
            rd_idx    <= '0;
            out_valid <= 1'b0;
            for (int i = 0; i < N_READS; i++)
                vals[i] <= '0;
            for (int i = 0; i < 5; i++)
                last_vals[i] <= '0;
            for (int i = 0; i < 4; i++)
                lag_deltas[i] <= '0;
        end else begin
            out_valid <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (sample_valid) begin
                        rd_idx <= '0;
                        state  <= S_READ;
                    end
                end

                S_READ: begin
                    // Capture current cycle's read data (lag set by comb block)
                    // cb_rd_data reflects READ_LAGS[rd_idx] combinationally
                    vals[rd_idx] <= cb_rd_data;

                    if (rd_idx < 4'(N_READS - 1)) begin
                        rd_idx <= rd_idx + 1;
                    end else begin
                        state <= S_OUTPUT;
                    end
                end

                S_OUTPUT: begin
                    // last_vals = [p(t-4), p(t-3), p(t-2), p(t-1), p(t)]
                    // vals[0]=lag0=p(t), vals[1]=lag1=p(t-1), ..., vals[4]=lag4=p(t-4)
                    last_vals[0] <= vals[4];  // p(t-4) — oldest first
                    last_vals[1] <= vals[3];  // p(t-3)
                    last_vals[2] <= vals[2];  // p(t-2)
                    last_vals[3] <= vals[1];  // p(t-1)
                    last_vals[4] <= vals[0];  // p(t) — newest

                    // lag_deltas: p(t) - p(t-j) for j in [1, 5, 15, 30]
                    // vals[0]=p(t), vals[1]=lag1, vals[5]=lag5, vals[6]=lag15, vals[7]=lag30
                    lag_deltas[0] <= sat16(32'(vals[0]) - 32'(vals[1]));   // Δ1
                    lag_deltas[1] <= sat16(32'(vals[0]) - 32'(vals[5]));   // Δ5
                    lag_deltas[2] <= sat16(32'(vals[0]) - 32'(vals[6]));   // Δ15
                    lag_deltas[3] <= sat16(32'(vals[0]) - 32'(vals[7]));   // Δ30

                    out_valid <= 1'b1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

    // ── Lag address generation ───────────────────────────────────────────
    always_comb begin
        cb_rd_lag = '0;
        if (state == S_READ)
            cb_rd_lag = ADDR_W'(READ_LAGS[rd_idx]);
    end

endmodule
