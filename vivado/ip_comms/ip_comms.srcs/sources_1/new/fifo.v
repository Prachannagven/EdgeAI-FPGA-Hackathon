`timescale 1ns / 1ps

module fifo #(
    parameter DEPTH = 16
    )(
    input i_clk,
    input i_wr_en,
    input [63:0] i_wr_data,
    output o_full,
    output o_d_valid,
    output [63:0] o_data
    );

    localparam PTR_W = (DEPTH <= 2) ? 1 :
                       (DEPTH <= 4) ? 2 :
                       (DEPTH <= 8) ? 3 :
                       (DEPTH <= 16) ? 4 :
                       (DEPTH <= 32) ? 5 :
                       (DEPTH <= 64) ? 6 :
                       (DEPTH <= 128) ? 7 :
                       (DEPTH <= 256) ? 8 :
                       (DEPTH <= 512) ? 9 : 10;

    reg [63:0] r_mem [0:DEPTH-1];
    reg [PTR_W-1:0] r_wr_ptr;
    reg [PTR_W-1:0] r_rd_ptr;
    reg [PTR_W:0] r_count;
    reg r_d_valid;
    reg [63:0] r_data;

    wire w_empty;
    wire w_do_write;
    wire w_do_read;

    integer i;

    assign w_empty = (r_count == 0);
    assign o_full = (r_count == DEPTH);
    assign w_do_write = i_wr_en && !o_full;
    assign w_do_read = !w_empty;

    assign o_d_valid = r_d_valid;
    assign o_data = r_data;

    initial begin
        r_wr_ptr = {PTR_W{1'b0}};
        r_rd_ptr = {PTR_W{1'b0}};
        r_count = {(PTR_W+1){1'b0}};
        r_d_valid = 1'b0;
        r_data = 64'd0;
        for (i = 0; i < DEPTH; i = i + 1) begin
            r_mem[i] = 64'd0;
        end
    end

    always @(posedge i_clk) begin
        r_d_valid <= 1'b0;

        if (w_do_write) begin
            r_mem[r_wr_ptr] <= i_wr_data;
            if (r_wr_ptr == (DEPTH - 1)) begin
                r_wr_ptr <= {PTR_W{1'b0}};
            end else begin
                r_wr_ptr <= r_wr_ptr + 1'b1;
            end
        end

        if (w_do_read) begin
            r_data <= r_mem[r_rd_ptr];
            r_d_valid <= 1'b1;
            if (r_rd_ptr == (DEPTH - 1)) begin
                r_rd_ptr <= {PTR_W{1'b0}};
            end else begin
                r_rd_ptr <= r_rd_ptr + 1'b1;
            end
        end

        case ({w_do_write, w_do_read})
            2'b10: r_count <= r_count + 1'b1;
            2'b01: r_count <= r_count - 1'b1;
            default: r_count <= r_count;
        endcase
    end

endmodule