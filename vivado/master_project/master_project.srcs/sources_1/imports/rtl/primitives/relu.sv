// ============================================================================
// relu.sv — Combinational ReLU activation
// ============================================================================
// Computes y = max(0, x) for signed fixed-point data.
// Used after every Conv1d and Linear layer in TCNN_lite.
//
// Parameters:
//   DATA_WIDTH : operand bit-width (default 16 for INT16)
//
// Implementation: sign bit test — if x < 0 output 0, else pass x through.
// Zero latency (combinational).
// ============================================================================

module relu
    import nn_pkg::*;
#(
    parameter int DATA_WIDTH = 16
)(
    input  logic signed [DATA_WIDTH-1:0] x,
    output logic signed [DATA_WIDTH-1:0] y
);

    assign y = x[DATA_WIDTH-1] ? '0 : x;

endmodule
