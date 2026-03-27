// ============================================================================
// stream_proto_ctrl.sv — Custom stream control interface (non-AXI)
// ============================================================================
// Input protocol:
//   in_valid + in_data[63:0]
//   in_data format = {month, day, hour, minute, dow, week, sample}
//                  = {8b,   8b,  8b,   8b,    8b,  8b,   16b}
//
// Behaviour:
//   - Maintains a 64-entry sliding window FIFO (newest overwrites oldest)
//   - Schedules inference once the window is full
//   - Replays current 64-sample window into aug_feature_compute
//   - Triggers inference and waits for y_valid
//   - Packs y_data[0..6] into a 112-bit stream and pulses start
//
// Output protocol:
//   - pred_stream   : 7x INT16 packed into 112 bits
//   - pred_timestamp: 48-bit timestamp associated with the predicted window
//   - start         : 1-cycle pulse when pred_stream is updated
// ============================================================================

module stream_proto_ctrl #(
    parameter int T_LEN = 64,
    parameter int D_OUT = 7
)(
    input  logic                    clk,
    input  logic                    rst_n,

    // ── Custom input stream ──────────────────────────────────────────
    input  logic                    in_valid,
    input  logic [63:0]             in_data,

    // ── Interface to aug_feature_compute ─────────────────────────────
    output logic                    push_valid,
    output logic signed [15:0]      push_data,
    output logic                    trigger_inference,
    output logic                    clear_buffer,

    output logic [7:0]              ts_month,
    output logic [7:0]              ts_day,
    output logic [7:0]              ts_hour,
    output logic [7:0]              ts_minute,
    output logic [7:0]              ts_dow,
    output logic [7:0]              ts_week,

    // ── Interface from inference output ──────────────────────────────
    input  logic                    y_valid,
    input  logic signed [15:0]      y_data [D_OUT],

    // ── Custom output stream ─────────────────────────────────────────
    output logic                    start,
    output logic [16*D_OUT-1:0]     pred_stream,
    output logic [47:0]             pred_timestamp
);

    localparam int PTR_W = $clog2(T_LEN);

    typedef enum logic [2:0] {
        S_IDLE,
        S_CLEAR,
        S_REPLAY,
        S_TRIGGER,
        S_WAIT_RESULT
    } state_t;

    state_t state;

    // Sliding window storage: keeps most recent T_LEN entries.
    logic [63:0] window_mem [T_LEN];
    logic [PTR_W-1:0] wr_ptr;
    logic [6:0] fill_count;

    logic              pending_run;
    logic [47:0]       latest_timestamp;
    logic [47:0]       run_timestamp;

    logic [PTR_W-1:0]  replay_base_ptr;
    logic [6:0]        replay_count;
    logic [PTR_W-1:0]  replay_addr;
    logic [63:0]       replay_word;

    assign replay_addr = replay_base_ptr + replay_count[PTR_W-1:0];
    assign replay_word = window_mem[replay_addr];

    // Timestamp fields consumed by aug_feature_compute at trigger time.
    assign ts_month  = run_timestamp[47:40];
    assign ts_day    = run_timestamp[39:32];
    assign ts_hour   = run_timestamp[31:24];
    assign ts_minute = run_timestamp[23:16];
    assign ts_dow    = run_timestamp[15:8];
    assign ts_week   = run_timestamp[7:0];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state              <= S_IDLE;
            wr_ptr             <= '0;
            fill_count         <= '0;
            pending_run        <= 1'b0;
            latest_timestamp   <= '0;
            run_timestamp      <= '0;
            replay_base_ptr    <= '0;
            replay_count       <= '0;

            push_valid         <= 1'b0;
            push_data          <= '0;
            trigger_inference  <= 1'b0;
            clear_buffer       <= 1'b0;

            start              <= 1'b0;
            pred_stream        <= '0;
            pred_timestamp     <= '0;
        end else begin
            // Default pulses
            push_valid        <= 1'b0;
            trigger_inference <= 1'b0;
            clear_buffer      <= 1'b0;
            start             <= 1'b0;

            // Control FSM
            unique case (state)
            S_IDLE: begin
                if (pending_run && (fill_count == 7'(T_LEN)) && !in_valid) begin
                    run_timestamp   <= latest_timestamp;
                    replay_base_ptr <= wr_ptr;     // oldest sample when full
                    replay_count    <= '0;
                    pending_run     <= 1'b0;
                    clear_buffer    <= 1'b1;
                    state           <= S_CLEAR;
                end
            end

            S_CLEAR: begin
                state <= S_REPLAY;
            end

            S_REPLAY: begin
                push_valid <= 1'b1;
                push_data  <= signed'(replay_word[15:0]);

                if (replay_count == 7'(T_LEN - 1)) begin
                    state <= S_TRIGGER;
                end else begin
                    replay_count <= replay_count + 7'd1;
                end
            end

            S_TRIGGER: begin
                trigger_inference <= 1'b1;
                state             <= S_WAIT_RESULT;
            end

            S_WAIT_RESULT: begin
                if (y_valid) begin
                    for (int i = 0; i < D_OUT; i++) begin
                        pred_stream[(16*D_OUT - 1) - (16*i) -: 16] <= y_data[i];
                    end
                    pred_timestamp <= run_timestamp;
                    start          <= 1'b1;

                    if (pending_run && (fill_count == 7'(T_LEN)) && !in_valid) begin
                        run_timestamp   <= latest_timestamp;
                        replay_base_ptr <= wr_ptr;
                        replay_count    <= '0;
                        pending_run     <= 1'b0;
                        clear_buffer    <= 1'b1;
                        state           <= S_CLEAR;
                    end else begin
                        state <= S_IDLE;
                    end
                end
            end

            default: state <= S_IDLE;
            endcase

            // Input capture into sliding-window FIFO
            if (in_valid) begin
                window_mem[wr_ptr] <= in_data;
                wr_ptr             <= wr_ptr + PTR_W'(1);

                if (fill_count < 7'(T_LEN)) begin
                    fill_count <= fill_count + 7'd1;
                end

                latest_timestamp <= in_data[63:16];

                if (fill_count >= 7'(T_LEN - 1)) begin
                    pending_run <= 1'b1;
                end
            end
        end
    end

endmodule
