// dummy_stream_top.v
// Test wrapper that continuously generates timestamp+data packets.
// Hold `start` high to push one packet into FIFO each input clock.
module dummy_stream_top (
    input  wire       clk,      // 100MHz
    input  wire       rst,
    input  wire       start,

    output wire       clk_out,
    output wire [3:0] data_out,
    output wire       time_n_data,
    output wire       done,
    output wire       tx
);

    reg [111:0] stream_data;
    reg [47:0]  timestamp;

    always @(posedge done or posedge rst) begin
        if (rst) begin
            stream_data <= 112'hDEAD_BEEF_1234_5678_ABCD_CAFE_F00D;
            timestamp   <= 48'h1234_ABCD_6769;
        end else if (start) begin
            stream_data <= stream_data +
                           112'h0001_0001_0001_0001_0001_0001_0001;
            timestamp   <= timestamp + 48'd1;
        end
    end

    top u_comm_ip (
        .clk        (clk),
        .rst        (rst),
        .start      (start),
        .stream_data(stream_data),
        .timestamp  (timestamp),
        .clk_out    (clk_out),
        .data_out   (data_out),
        .time_n_data(time_n_data),
        .done       (done),
        .tx         (tx)
    );

endmodule
