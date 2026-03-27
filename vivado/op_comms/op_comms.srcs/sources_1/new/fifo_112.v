// fifo_112.v
// Dual-clock FIFO for payload words (default 112-bit).
module fifo_112 #(
    parameter integer DATA_W = 112,
    parameter integer DEPTH  = 16,
    parameter integer ADDR_W = 4  // log2(DEPTH), DEPTH should be power-of-2
) (
    input  wire         wr_clk,
    input  wire         rd_clk,
    input  wire         rst,

    input  wire         wr_en,
    input  wire [DATA_W-1:0] din,
    output wire         full,

    input  wire         rd_en,
    output reg  [DATA_W-1:0] dout,
    output wire         empty
);

    reg [DATA_W-1:0] mem [0:DEPTH-1];

    reg [ADDR_W:0] wr_ptr_bin;
    reg [ADDR_W:0] wr_ptr_gray;
    reg [ADDR_W:0] rd_ptr_bin;
    reg [ADDR_W:0] rd_ptr_gray;

    reg [ADDR_W:0] rd_ptr_gray_wr_sync1;
    reg [ADDR_W:0] rd_ptr_gray_wr_sync2;
    reg [ADDR_W:0] wr_ptr_gray_rd_sync1;
    reg [ADDR_W:0] wr_ptr_gray_rd_sync2;

    wire [ADDR_W:0] wr_ptr_bin_next;
    wire [ADDR_W:0] wr_ptr_gray_next;
    wire [ADDR_W:0] rd_ptr_bin_next;
    wire [ADDR_W:0] rd_ptr_gray_next;

    wire do_write;
    wire do_read;

    assign wr_ptr_bin_next  = wr_ptr_bin + 1'b1;
    assign wr_ptr_gray_next = (wr_ptr_bin_next >> 1) ^ wr_ptr_bin_next;

    assign rd_ptr_bin_next  = rd_ptr_bin + 1'b1;
    assign rd_ptr_gray_next = (rd_ptr_bin_next >> 1) ^ rd_ptr_bin_next;

    assign full = (wr_ptr_gray_next == {
        ~rd_ptr_gray_wr_sync2[ADDR_W:ADDR_W-1],
         rd_ptr_gray_wr_sync2[ADDR_W-2:0]
    });

    assign empty = (rd_ptr_gray == wr_ptr_gray_rd_sync2);

    assign do_write = wr_en && !full;
    assign do_read  = rd_en && !empty;

    always @(posedge wr_clk or posedge rst) begin
        if (rst) begin
            wr_ptr_bin <= {ADDR_W+1{1'b0}};
            wr_ptr_gray <= {ADDR_W+1{1'b0}};
        end else begin
            if (do_write) begin
                mem[wr_ptr_bin[ADDR_W-1:0]] <= din;
                wr_ptr_bin  <= wr_ptr_bin_next;
                wr_ptr_gray <= wr_ptr_gray_next;
            end
        end
    end

    always @(posedge rd_clk or posedge rst) begin
        if (rst) begin
            rd_ptr_bin <= {ADDR_W+1{1'b0}};
            rd_ptr_gray <= {ADDR_W+1{1'b0}};
            dout <= {DATA_W{1'b0}};
        end else begin
            if (do_read) begin
                dout <= mem[rd_ptr_bin[ADDR_W-1:0]];
                rd_ptr_bin  <= rd_ptr_bin_next;
                rd_ptr_gray <= rd_ptr_gray_next;
            end
        end
    end

    always @(posedge wr_clk or posedge rst) begin
        if (rst) begin
            rd_ptr_gray_wr_sync1 <= {ADDR_W+1{1'b0}};
            rd_ptr_gray_wr_sync2 <= {ADDR_W+1{1'b0}};
        end else begin
            rd_ptr_gray_wr_sync1 <= rd_ptr_gray;
            rd_ptr_gray_wr_sync2 <= rd_ptr_gray_wr_sync1;
        end
    end

    always @(posedge rd_clk or posedge rst) begin
        if (rst) begin
            wr_ptr_gray_rd_sync1 <= {ADDR_W+1{1'b0}};
            wr_ptr_gray_rd_sync2 <= {ADDR_W+1{1'b0}};
        end else begin
            wr_ptr_gray_rd_sync1 <= wr_ptr_gray;
            wr_ptr_gray_rd_sync2 <= wr_ptr_gray_rd_sync1;
        end
    end

endmodule
