// ============================================================================
// mac_array.sv — Parallel array of MAC units
// ============================================================================
// Weight-stationary: each cycle, one input element (b_broadcast) is broadcast
// to all N_MACS units; each unit multiplies by its own weight (a_vec[n]).
// a_vec is wired from the weight_bram Port B output in the parent block.
//
// Parameters:
//   N_MACS     : number of parallel MAC units (output channels)
//   DATA_WIDTH : operand bit-width (default 16 for INT16)
//   ACC_WIDTH  : accumulator bit-width (default 48 = DSP48E1 native width)
// ============================================================================

module mac_array
    import nn_pkg::*;
#(
    parameter int N_MACS     = 64,
    parameter int DATA_WIDTH = 16,
    parameter int ACC_WIDTH  = 48
)(
    input  logic                              clk,
    input  logic                              rst_n,
    input  logic                              clr,
    input  logic                              en,
    input  logic signed [DATA_WIDTH-1:0]      a_vec [N_MACS],
    input  logic signed [DATA_WIDTH-1:0]      b_broadcast,
    output logic signed [ACC_WIDTH-1:0]       acc_vec [N_MACS]
);

    genvar i;
    generate
        for (i = 0; i < N_MACS; i++) begin : gen_mac
            mac #(
                .DATA_WIDTH (DATA_WIDTH),
                .ACC_WIDTH  (ACC_WIDTH)
            ) u_mac (
                .clk     (clk),
                .rst_n   (rst_n),
                .clr     (clr),
                .en      (en),
                .a       (a_vec[i]),
                .b       (b_broadcast),
                .acc_out (acc_vec[i])
            );
        end
    endgenerate

endmodule
