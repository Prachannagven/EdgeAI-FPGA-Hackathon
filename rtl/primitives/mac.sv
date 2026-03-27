// ============================================================================
// mac.sv — Parameterised signed Multiply-Accumulate unit
// ============================================================================
// Maps to one DSP48E1 slice on Xilinx 7-series.
//
// Operation:  if (clr)     acc <= 0
//             else if (en) acc <= acc + a * b
//
// Latency: 1 cycle (registered output).
//
// Parameters:
//   DATA_WIDTH : operand bit-width (default 16 for INT16; use 8 for INT8)
//   ACC_WIDTH  : accumulator bit-width (default 48 = DSP48E1 native P-port)
//
// DSP48E1 mapping (Zynq-7020):
//   B-port (18-bit signed) ← operand a  (DATA_WIDTH ≤ 18)
//   A-port (30-bit signed) ← operand b  (DATA_WIDTH ≤ 30)
//   P-port (48-bit)        ← acc_out
//
// Note: this primitive takes operand inputs as ports.
//       Weight operands are fetched from weight_bram by the parent block
//       (linear_layer, causal_conv1d) and wired into a_vec of mac_array.
// ============================================================================

(* use_dsp = "yes" *)
module mac
    import nn_pkg::*;
#(
    parameter int DATA_WIDTH = 16,
    parameter int ACC_WIDTH  = 48
)(
    input  logic                          clk,
    input  logic                          rst_n,
    input  logic                          clr,
    input  logic                          en,
    input  logic signed [DATA_WIDTH-1:0]  a,
    input  logic signed [DATA_WIDTH-1:0]  b,
    output logic signed [ACC_WIDTH-1:0]   acc_out
);

    localparam int PROD_WIDTH = 2 * DATA_WIDTH;

    logic signed [PROD_WIDTH-1:0] product;
    logic signed [ACC_WIDTH-1:0]  product_ext;
    logic signed [ACC_WIDTH-1:0]  acc_r;

    always_comb begin
        product     = a * b;
        product_ext = ACC_WIDTH'(product);
    end

    always_ff @(posedge clk) begin
        if (!rst_n)
            acc_r <= '0;
        else if (clr)
            acc_r <= '0;
        else if (en)
            acc_r <= acc_r + product_ext;
    end

    assign acc_out = acc_r;

endmodule
