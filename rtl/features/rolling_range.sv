// ============================================================================
// rolling_range.sv — Rolling Min/Max Range Tracker (INT16 Fixed-Point)
// ============================================================================
// Tracks rolling range (max - min) over 3 windows: [30, 360, 1440] steps.
// Outputs 3 features.
//
// Design:
//   For each window, maintains a sorted deque (monotonic queue) for both
//   min and max tracking. On FPGA with small windows relative to BRAM,
//   we use a simpler approach: re-scan from the circular buffer on demand.
//
//   Simplified approach for FPGA: maintain running min/max with periodic
//   re-scan when an element is evicted. Since the circ_buffer has lag-read,
//   we do a full window scan on each new sample using an FSM.
//
//   For efficiency at large windows, we use incremental updates:
//   - If new sample extends the range (new min or max), update immediately
//   - If evicted sample was the old min/max, trigger a rescan
//   - Rescan reads window elements one-per-cycle from circ_buffer
//
// All values are INT16 Q8.7 fixed-point.
// ============================================================================

module rolling_range #(
    parameter int WIDTH     = 16,
    parameter int BUF_DEPTH = 1440
)(
    input  logic                        clk,
    input  logic                        rst_n,

    // New sample
    input  logic signed [WIDTH-1:0]     sample,
    input  logic                        sample_valid,

    // Circular buffer read interface
    output logic [$clog2(BUF_DEPTH)-1:0] cb_rd_lag,
    input  logic signed [WIDTH-1:0]      cb_rd_data,
    input  logic [$clog2(BUF_DEPTH):0]   cb_count,

    // Outputs: range[0..2] = max-min for windows [30, 360, 1440]
    output logic signed [WIDTH-1:0]     ranges [3],
    output logic                        out_valid
);

    localparam int ADDR_W = $clog2(BUF_DEPTH);
    localparam int WINDOWS [3] = '{30, 360, 1440};

    // ── Per-window min/max trackers ──────────────────────────────────────
    logic signed [WIDTH-1:0] win_min [3];
    logic signed [WIDTH-1:0] win_max [3];
    logic signed [WIDTH-1:0] evicted [3]; // sample being evicted from each window

    // ── FSM ──────────────────────────────────────────────────────────────
    typedef enum logic [2:0] {
        S_IDLE,
        S_FETCH_OLD,     // Read evicted samples (3 cycles)
        S_CHECK,         // Determine if rescan needed
        S_RESCAN,        // Re-scan window to find new min/max
        S_OUTPUT
    } state_t;

    state_t state;
    logic [1:0]  fetch_idx;       // 0..2 for fetching evicted values
    logic [1:0]  rescan_win;      // which window needs rescan (0..2)
    logic [ADDR_W-1:0] rescan_lag;
    logic [ADDR_W-1:0] rescan_end;
    logic        needs_rescan [3];
    logic signed [WIDTH-1:0] new_sample_r;

    // Combinational helpers
    logic full_flags [3];
    logic next_rescan_found;
    logic [1:0] next_rescan_idx;

    // Saturation to signed WIDTH
    function automatic logic signed [WIDTH-1:0] sat_w(input logic signed [31:0] v);
        localparam logic signed [31:0] MAX_V =  (1 << (WIDTH-1)) - 1;
        localparam logic signed [31:0] MIN_V = -(1 << (WIDTH-1));
        if (v > MAX_V)      return WIDTH'(MAX_V);
        else if (v < MIN_V) return WIDTH'(MIN_V);
        else                return WIDTH'(v);
    endfunction

    // Combinational: compute full flags and next rescan index
    always_comb begin
        for (int i = 0; i < 3; i++)
            full_flags[i] = (cb_count >= (ADDR_W+1)'(WINDOWS[i]));

        next_rescan_found = 1'b0;
        next_rescan_idx   = '0;
        for (int i = 2; i >= 0; i--) begin
            if (needs_rescan[i] && 2'(i) != rescan_win && !next_rescan_found) begin
                next_rescan_found = 1'b1;
                next_rescan_idx   = 2'(i);
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state      <= S_IDLE;
            out_valid  <= 1'b0;
            fetch_idx  <= '0;
            rescan_win <= '0;
            rescan_lag <= '0;
            rescan_end <= '0;
            new_sample_r <= '0;
            for (int i = 0; i < 3; i++) begin
                win_min[i]     <= 16'sd32767;
                win_max[i]     <= -16'sd32768;
                evicted[i]     <= '0;
                needs_rescan[i] <= 1'b0;
                ranges[i]      <= '0;
            end
        end else begin
            out_valid <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (sample_valid) begin
                        new_sample_r <= sample;
                        fetch_idx <= '0;
                        state <= S_FETCH_OLD;
                    end
                end

                S_FETCH_OLD: begin
                    evicted[fetch_idx] <= cb_rd_data;
                    if (fetch_idx < 2'd2) begin
                        fetch_idx <= fetch_idx + 1;
                    end else begin
                        state <= S_CHECK;
                    end
                end

                S_CHECK: begin
                    // For each window: update min/max or trigger rescan
                    for (int i = 0; i < 3; i++) begin
                        // Quick update with new sample
                        if (new_sample_r < win_min[i])
                            win_min[i] <= new_sample_r;
                        if (new_sample_r > win_max[i])
                            win_max[i] <= new_sample_r;

                        // Check if evicted element was the extremum
                        if (full_flags[i]) begin
                            needs_rescan[i] <= (evicted[i] == win_min[i])
                                            || (evicted[i] == win_max[i]);
                        end else begin
                            needs_rescan[i] <= 1'b0;
                        end
                    end

                    // Find first window needing rescan (priority encoded)
                    rescan_win <= '0;
                    state      <= S_OUTPUT; // default: no rescan needed

                    for (int i = 2; i >= 0; i--) begin
                        if (full_flags[i] &&
                            ((evicted[i] == win_min[i]) || (evicted[i] == win_max[i]))) begin
                            rescan_win <= 2'(i);
                            rescan_lag <= '0;
                            rescan_end <= ADDR_W'(WINDOWS[i] - 1);
                            state <= S_RESCAN;
                            win_min[i] <= 16'sd32767;
                            win_max[i] <= -16'sd32768;
                        end
                    end
                end

                S_RESCAN: begin
                    // Read one element per cycle, update min/max
                    if (cb_rd_data < win_min[rescan_win])
                        win_min[rescan_win] <= cb_rd_data;
                    if (cb_rd_data > win_max[rescan_win])
                        win_max[rescan_win] <= cb_rd_data;

                    if (rescan_lag >= rescan_end) begin
                        needs_rescan[rescan_win] <= 1'b0;

                        if (next_rescan_found) begin
                            rescan_win <= next_rescan_idx;
                            rescan_lag <= '0;
                            rescan_end <= ADDR_W'(WINDOWS[next_rescan_idx] - 1);
                            win_min[next_rescan_idx] <= 16'sd32767;
                            win_max[next_rescan_idx] <= -16'sd32768;
                        end else begin
                            state <= S_OUTPUT;
                        end
                    end else begin
                        rescan_lag <= rescan_lag + 1;
                    end
                end

                S_OUTPUT: begin
                    for (int i = 0; i < 3; i++) begin
                        ranges[i] <= sat_w(32'(win_max[i]) - 32'(win_min[i]));
                    end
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
        case (state)
            S_FETCH_OLD: begin
                cb_rd_lag = ADDR_W'(WINDOWS[fetch_idx]);
            end
            S_RESCAN: begin
                cb_rd_lag = rescan_lag;
            end
            default: cb_rd_lag = '0;
        endcase
    end

endmodule
