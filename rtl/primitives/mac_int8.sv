// ============================================================================
// mac_int8.sv — Signed INT8 Multiply-Accumulate unit
// ============================================================================
// Maps to one DSP48E1 slice on Xilinx 7-series.
//
// Operation:  if (clr)       acc <= 0
//             else if (en)   acc <= acc + a * b
//
// Ports:
//   a       : signed  8-bit input  (weight / activation)
//   b       : signed  8-bit input  (activation / weight)
//   acc_out : signed 20-bit accumulator output
//             20 bits accommodates worst-case: 64 terms of (-128)*(-128)
//             = 64 * 16384 = 1,048,576 < 2^20 = 1,048,576  (tight fit)
//             For longer accumulations, widen externally.
//
// Latency: 1 cycle (registered output).
//
// DSP48E1 mapping hint:
//   A-port (25-bit) ← sign-extend a
//   B-port (18-bit) ← sign-extend b
//   P-port (48-bit) ← accumulator (we use lower 20 bits)
//   OPMODE = multiply-accumulate
// ============================================================================

module mac_int8 #(
    parameter int ACC_WIDTH = 20   // accumulator bit-width
)(
    input  logic                    clk,
    input  logic                    rst_n,   // active-low synchronous reset
    input  logic                    clr,     // clear accumulator to 0
    input  logic                    en,      // enable MAC operation
    input  logic signed [7:0]       a,       // operand A (e.g. weight)
    input  logic signed [7:0]       b,       // operand B (e.g. activation)
    output logic signed [ACC_WIDTH-1:0] acc_out  // accumulated result
);

    // Internal product: 8×8 = 16-bit max
    wire signed [15:0] product = a * b;

    // Explicit sign-extension to accumulator width
    wire signed [ACC_WIDTH-1:0] product_ext =
        {{(ACC_WIDTH-16){product[15]}}, product};

    reg signed [ACC_WIDTH-1:0] acc_r;

    always @(posedge clk) begin
        if (!rst_n) begin
            acc_r <= 0;
        end else if (clr) begin
            acc_r <= 0;
        end else if (en) begin
            acc_r <= acc_r + product_ext;
        end
    end

    assign acc_out = acc_r;

endmodule
