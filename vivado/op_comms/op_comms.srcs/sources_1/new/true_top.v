// true_top.v
// Standalone communication IP top:
// - start pulse captures one 112-bit data word + one 48-bit timestamp
// - timestamp is transmitted first (3x16-bit words), then data (7x16-bit words)
// - Communication timing base is fixed to 800 Hz from 100 MHz input clock

module top (
    input  wire         clk,          // 100MHz
    input  wire         rst,
    input  wire         start,
    input  wire [111:0] stream_data,
    input  wire [47:0]  timestamp,

    output wire         clk_out,
    output wire [3:0]   data_out,
    output wire         time_n_data,
    output wire         done,
    output wire         tx
);

    localparam integer CLK_DIV = 75000;  // 100MHz / 125000 = 800Hz (exact)

    localparam CTRL_IDLE           = 3'd0,
               CTRL_POP_TS         = 3'd1,
               CTRL_LATCH_TS       = 3'd2,
               CTRL_WAIT_TS_DONE   = 3'd3,
               CTRL_POP_DATA       = 3'd4,
               CTRL_LATCH_DATA     = 3'd5,
               CTRL_WAIT_DATA_DONE = 3'd6;

    reg [$clog2(CLK_DIV)-1:0] clk_cnt;
    reg                        slow_clk;

    reg [2:0]   ctrl_state;
    reg         ts_fifo_rd_en;
    reg         data_fifo_rd_en;
    reg         tx_start;
    reg [2:0]   tx_word_count;
    reg [111:0] tx_data_reg;
    reg         time_n_data_reg;
    reg         done_reg;

    reg         start_prev_clk;

    wire [111:0] data_fifo_dout;
    wire [47:0]  ts_fifo_dout;
    wire         data_fifo_full;
    wire         data_fifo_empty;
    wire         ts_fifo_full;
    wire         ts_fifo_empty;
    wire         fifo_push;

    wire         tx_done_int;
    wire         tx_change_unused;

    assign fifo_push = start && !start_prev_clk && !data_fifo_full && !ts_fifo_full;

    always @(posedge clk or posedge rst) begin
        if (rst)
            start_prev_clk <= 0;
        else
            start_prev_clk <= start;
    end

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            clk_cnt  <= 0;
            slow_clk <= 0;
        end else begin
            if (clk_cnt == CLK_DIV/2 - 1) begin
                slow_clk <= ~slow_clk;
                clk_cnt  <= clk_cnt + 1;
            end else if (clk_cnt == CLK_DIV - 1) begin
                slow_clk <= ~slow_clk;
                clk_cnt  <= 0;
            end else begin
                clk_cnt <= clk_cnt + 1;
            end
        end
    end

    fifo_112 #(
        .DATA_W (112),
        .DEPTH  (16),
        .ADDR_W (4)
    ) u_data_fifo (
        .wr_clk (clk),
        .rd_clk (slow_clk),
        .rst  (rst),
        .wr_en  (fifo_push),
        .din    (stream_data),
        .full   (data_fifo_full),
        .rd_en  (data_fifo_rd_en),
        .dout   (data_fifo_dout),
        .empty  (data_fifo_empty)
    );

    fifo_112 #(
        .DATA_W (48),
        .DEPTH  (16),
        .ADDR_W (4)
    ) u_ts_fifo (
        .wr_clk (clk),
        .rd_clk (slow_clk),
        .rst  (rst),
        .wr_en  (fifo_push),
        .din    (timestamp),
        .full   (ts_fifo_full),
        .rd_en  (ts_fifo_rd_en),
        .dout   (ts_fifo_dout),
        .empty  (ts_fifo_empty)
    );

    always @(posedge slow_clk or posedge rst) begin
        if (rst) begin
            ctrl_state  <= CTRL_IDLE;
            ts_fifo_rd_en   <= 0;
            data_fifo_rd_en <= 0;
            tx_start    <= 0;
            tx_word_count <= 3'd0;
            tx_data_reg <= 112'd0;
            time_n_data_reg <= 0;
            done_reg <= 0;
        end else begin
            ts_fifo_rd_en   <= 0;
            data_fifo_rd_en <= 0;
            tx_start        <= 0;
            done_reg        <= 0;

            case (ctrl_state)
                CTRL_IDLE: begin
                    time_n_data_reg <= 0;
                    if (!ts_fifo_empty && !data_fifo_empty) begin
                        ts_fifo_rd_en <= 1;
                        ctrl_state    <= CTRL_POP_TS;
                    end
                end

                CTRL_POP_TS: begin
                    ctrl_state <= CTRL_LATCH_TS;
                end

                CTRL_LATCH_TS: begin
                    tx_data_reg <= {ts_fifo_dout, 64'd0};
                    tx_word_count <= 3'd3;
                    tx_start    <= 1;
                    time_n_data_reg <= 1;
                    ctrl_state  <= CTRL_WAIT_TS_DONE;
                end

                CTRL_WAIT_TS_DONE: begin
                    if (tx_done_int) begin
                        data_fifo_rd_en <= 1;
                        ctrl_state      <= CTRL_POP_DATA;
                    end
                end

                CTRL_POP_DATA: begin
                    ctrl_state <= CTRL_LATCH_DATA;
                end

                CTRL_LATCH_DATA: begin
                    tx_data_reg <= data_fifo_dout;
                    tx_word_count <= 3'd7;
                    tx_start <= 1;
                    time_n_data_reg <= 0;
                    ctrl_state <= CTRL_WAIT_DATA_DONE;
                end

                CTRL_WAIT_DATA_DONE: begin
                    if (tx_done_int) begin
                        done_reg <= 1;
                        ctrl_state <= CTRL_IDLE;
                    end
                end

                default: ctrl_state <= CTRL_IDLE;
            endcase
        end
    end

    fpga_transmitter u_tx (
        .clk     (slow_clk),
        .rst     (rst),
        .start   (tx_start),
        .word_count(tx_word_count),
        .data_in (tx_data_reg),
        .clk_out (clk_out),
        .data_out(data_out),
        .change  (tx_change_unused),
        .done    (tx_done_int),
        .tx      (tx)
    );

    assign time_n_data = tx && time_n_data_reg;
    assign done = done_reg;

endmodule