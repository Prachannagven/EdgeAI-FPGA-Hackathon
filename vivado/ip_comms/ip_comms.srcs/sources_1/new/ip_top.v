`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 20.03.2026 17:46:50
// Design Name: 
// Module Name: ip_top
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////



module ip_top(
    input i_clk,
    input [13:0] i_data,
    input i_d_valid,
    output o_ready,

    output o_d_valid,
    output [63:0] o_data
    );

    wire w_rec_d_valid;
    wire [63:0] w_rec_data;
    wire w_fifo_full;

    rec_protocol u_rec_protocol (
        .i_clk(i_clk),
        .i_data(i_data),
        .i_d_valid(i_d_valid),
        .o_d_valid(w_rec_d_valid),
        .o_data(w_rec_data)
    );

    fifo u_fifo (
        .i_clk(i_clk),
        .i_wr_en(w_rec_d_valid),
        .i_wr_data(w_rec_data),
        .o_full(w_fifo_full),
        .o_d_valid(o_d_valid),
        .o_data(o_data)
    );

    assign o_ready = ~w_fifo_full;

endmodule
