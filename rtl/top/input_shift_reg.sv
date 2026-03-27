// ============================================================================
// input_shift_reg.sv — Persistent sliding-window input buffer
// ============================================================================
// Holds the most recent T_LEN power samples in a circular BRAM buffer.
// On each new sample (push_valid), the oldest is evicted and a new one stored.
//
// When trigger_inference is asserted, the module streams out all T_LEN
// samples (oldest-first) as x_valid/x_data pulses to the TCN backbone.
//
// For deployment on Zynq-7020:
//   PS writes a new power sample each minute via AXI-Lite → axi_lite_ctrl
//   → push_valid + push_data.  PS then asserts trigger_inference.
//   The module replays the 64-sample window without PS involvement.
//
// The shift register saves 63 of 64 input cycles on subsequent inferences
// (only 1 new sample per inference instead of re-transmitting all 64).
//
// Resources: 1 BRAM18 (64 entries × 16 bits), minimal logic.
// ============================================================================

module input_shift_reg
#(
    parameter int T_LEN = 64,
    parameter int N_CH  = 1       // input channels (1 for univariate power)
)(
    input  logic clk,
    input  logic rst_n,

    // ── Push interface (1 new sample) ────────────────────────────────
    input  logic                    push_valid,
    input  logic signed [15:0]      push_data [N_CH],

    // ── Inference trigger ────────────────────────────────────────────
    input  logic                    trigger,
    output logic                    busy,         // high during replay
    output logic                    done,         // 1-cycle pulse after last sample

    // ── Streaming output (to TCN backbone x_valid/x_data) ────────────
    output logic                    x_valid,
    output logic signed [15:0]      x_data [N_CH],

    // ── Status ───────────────────────────────────────────────────────
    output logic [6:0]              fill_count    // how many valid samples stored
);

    localparam int T_W   = $clog2(T_LEN);
    localparam int BUF_W = 16 * N_CH;

    // ── Circular buffer ──────────────────────────────────────────────
    (* ram_style = "block" *) logic [BUF_W-1:0] buf_mem [T_LEN];
    logic [T_W-1:0] head;           // next write position (oldest slot)
    logic [6:0]     cnt;            // number of valid samples

    // ── Read-out FSM ─────────────────────────────────────────────────
    typedef enum logic [1:0] {S_IDLE, S_WAIT, S_STREAM} state_t;
    state_t state;
    logic [T_W-1:0] rd_ptr;        // current read position
    logic [6:0]     rd_cnt;        // samples emitted
    logic           rd_pending;    // BRAM read in flight (1-cycle latency)
    logic [BUF_W-1:0] rd_pack;

    // Pack/unpack
    logic [BUF_W-1:0] push_pack;
    always_comb begin
        for (int c = 0; c < N_CH; c++)
            push_pack[16*c +: 16] = push_data[c];
    end

    assign fill_count = cnt;
    assign busy       = (state != S_IDLE);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            head       <= '0;
            cnt        <= '0;
            state      <= S_IDLE;
            rd_ptr     <= '0;
            rd_cnt     <= '0;
            rd_pending <= 1'b0;
            x_valid    <= 1'b0;
            done       <= 1'b0;
            for (int c = 0; c < N_CH; c++) x_data[c] <= '0;
        end else begin
            x_valid <= 1'b0;
            done    <= 1'b0;

            // ── Push: store new sample ───────────────────────────────
            if (push_valid && state == S_IDLE) begin
                buf_mem[head] <= push_pack;
                head <= (int'(head) + 1 >= T_LEN) ? '0 : T_W'(int'(head) + 1);
                if (int'(cnt) < T_LEN) cnt <= cnt + 1'b1;
            end

            // ── FSM ──────────────────────────────────────────────────
            unique case (state)

            S_IDLE: begin
                if (trigger && cnt == 7'(T_LEN)) begin
                    // Start streaming: oldest sample is at 'head'
                    rd_ptr     <= head;
                    rd_cnt     <= '0;
                    rd_pending <= 1'b0;
                    state      <= S_WAIT;
                end
            end

            // Issue first BRAM read
            S_WAIT: begin
                rd_pack <= buf_mem[rd_ptr];
                rd_ptr  <= (int'(rd_ptr) + 1 >= T_LEN) ? '0 : T_W'(int'(rd_ptr) + 1);
                rd_pending <= 1'b1;
                state      <= S_STREAM;
            end

            // Stream out data
            S_STREAM: begin
                if (rd_pending) begin
                    x_valid <= 1'b1;
                    for (int c = 0; c < N_CH; c++)
                        x_data[c] <= signed'(rd_pack[16*c +: 16]);
                    rd_cnt <= rd_cnt + 1'b1;

                    if (int'(rd_cnt) == T_LEN - 1) begin
                        // Last sample
                        done  <= 1'b1;
                        state <= S_IDLE;
                    end else begin
                        // Issue next read
                        rd_pack <= buf_mem[rd_ptr];
                        rd_ptr  <= (int'(rd_ptr) + 1 >= T_LEN) ? '0 : T_W'(int'(rd_ptr) + 1);
                    end
                end
            end

            default: state <= S_IDLE;
            endcase
        end
    end

endmodule
