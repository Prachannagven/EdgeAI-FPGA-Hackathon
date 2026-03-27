`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 20.03.2026 17:40:48
// Design Name: 
// Module Name: rec_protocol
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


module rec_protocol(
    input i_clk,
    input [13:0] i_data,
    input i_d_valid,
    output reg o_d_valid,
    output reg [63:0] o_data
    );

    reg [55:0] r_payload;
    reg [2:0] r_pkt_count;

    initial begin
        r_payload = 56'd0;
        r_pkt_count = 3'd0;
        o_d_valid = 1'b0;
        o_data = 64'd0;
    end

    always @(posedge i_clk) begin
        o_d_valid <= 1'b0;

        if (i_d_valid) begin
            if (r_pkt_count < 3'd4) begin
                r_payload <= {r_payload[41:0], i_data};
                r_pkt_count <= r_pkt_count + 3'd1;
            end else begin
                o_data <= {r_payload, i_data[13:6]};
                o_d_valid <= 1'b1;
                r_payload <= 56'd0;
                r_pkt_count <= 3'd0;
            end
        end
    end

endmodule
