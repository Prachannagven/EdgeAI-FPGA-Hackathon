// ============================================================================
// system_top_stream_pl_ref.v — Verilog top shim for system_top_stream_pl
// ============================================================================
// Purpose:
// - Provide a pure Verilog top-level module for Vivado top selection.
// - Preserve existing SystemVerilog implementation under system_top_stream_pl.
// ============================================================================

module system_top_stream_pl_ref #(
    parameter TCN_IN = 1,
    parameter C = 64,
    parameter K = 3,
    parameter T_LEN = 64,
    parameter N_PAR = 8,
    parameter AUG_DIM = 24,
    parameter D_HIDDEN = 128,
    parameter D_OUT = 7,

    parameter USE_INTERNAL_WEIGHT_MEM = 1'b1,
    parameter USE_BANKED_TCN_WEIGHT_MEM = 1'b0,
    parameter WEIGHT_HEX_DIR = "",
    parameter TCN_BANK_HEX_DIR = ""
) (
    input  wire                 clk,
    input  wire                 rst_n,
    input  wire                 in_valid,
    input  wire [63:0]          in_data,
    output wire                 start,
    output wire [16*D_OUT-1:0]  pred_stream,
    output wire [47:0]          pred_timestamp
);

    system_top_stream_pl #(
        .TCN_IN(TCN_IN),
        .C(C),
        .K(K),
        .T_LEN(T_LEN),
        .N_PAR(N_PAR),
        .AUG_DIM(AUG_DIM),
        .D_HIDDEN(D_HIDDEN),
        .D_OUT(D_OUT),
        .USE_INTERNAL_WEIGHT_MEM(USE_INTERNAL_WEIGHT_MEM),
        .USE_BANKED_TCN_WEIGHT_MEM(USE_BANKED_TCN_WEIGHT_MEM),
        .WEIGHT_HEX_DIR(WEIGHT_HEX_DIR),
        .TCN_BANK_HEX_DIR(TCN_BANK_HEX_DIR)
    ) u_system_top_stream_pl (
        .clk(clk),
        .rst_n(rst_n),
        .in_valid(in_valid),
        .in_data(in_data),
        .start(start),
        .pred_stream(pred_stream),
        .pred_timestamp(pred_timestamp)
    );

endmodule
