// ============================================================================
// mac_array.sv — Parallel array of INT8 MAC units
// ============================================================================
// Computes a matrix-vector product one input element at a time:
//
//   For each input element k (k = 0..K-1):
//     acc[n] += weight[n][k] * input[k]    for n = 0..N_MACS-1
//
// Usage pattern (weight-stationary for small layers):
//   1. Assert `clr` for 1 cycle to zero accumulators
//   2. For each of K input elements:
//      - Drive `b_broadcast` = input[k]
//      - Drive `a_vec[n]` = weight[n][k]  for all n
//      - Assert `en` for 1 cycle
//   3. After K cycles, read `acc_vec` — contains the output vector
//
// For the LightTCN model, N_MACS=64 covers the widest layer (trunk 172→128).
// Narrower layers just leave unused MACs idle (en=0 or a=0).
//
// Parameters:
//   N_MACS    : number of parallel MAC units (default 64)
//   ACC_WIDTH : accumulator bit-width per MAC (default 20)
// ============================================================================
 
module mac_array #(
    parameter int N_MACS    = 64,
    parameter int ACC_WIDTH = 20
)(
    input  logic                              clk,
    input  logic                              rst_n,
    input  logic                              clr,        // clear all accumulators
    input  logic                              en,         // enable MAC for all units
    input  logic signed [7:0]                 a_vec [N_MACS],  // per-MAC weight input
    input  logic signed [7:0]                 b_broadcast,     // shared activation input
    output logic signed [ACC_WIDTH-1:0]       acc_vec [N_MACS] // accumulated results
);

    genvar i;
    generate
        for (i = 0; i < N_MACS; i++) begin : gen_mac
            mac_int8 #(.ACC_WIDTH(ACC_WIDTH)) u_mac (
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
