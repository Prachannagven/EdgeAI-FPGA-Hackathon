// ============================================================================
// system_top_stream_pl.sv — Stream-interface wrapper around system_top_stream
// ============================================================================
// Purpose:
// - Expose a simple custom stream interface for input/output datapath.
// - Keep weight memories internal (HEX/MEM preload) in system_top_stream.
// - Hide legacy external weight BRAM ports from top-level integration.
// ============================================================================

module system_top_stream_pl #(
    parameter int TCN_IN = 1,
    parameter int C = 64,
    parameter int K = 3,
    parameter int T_LEN = 64,
    parameter int N_PAR = 8,
    parameter int AUG_DIM = 24,
    parameter int D_HIDDEN = 128,
    parameter int D_OUT = 7,

    parameter bit USE_INTERNAL_WEIGHT_MEM = 1'b1,
    parameter bit USE_BANKED_TCN_WEIGHT_MEM = 1'b0,
    parameter WEIGHT_HEX_DIR = "",
    parameter TCN_BANK_HEX_DIR = ""
) (
    input  logic                   clk,
    input  logic                   rst_n,

    // Custom stream input from upstream module
    input  logic                   in_valid,
    input  logic [63:0]            in_data,

    // Packed prediction output + associated timestamp
    output logic                   start,
    output logic [16*D_OUT-1:0]    pred_stream,
    output logic [47:0]            pred_timestamp
);

    // Internal tie-offs for legacy external BRAM interfaces.
    logic b0_c1_w_rd_en; logic [4:0]  b0_c1_w_rd_addr; logic signed [15:0] b0_c1_w_rd_data [N_PAR];
    logic b0_c1_b_rd_en; logic [6:0]  b0_c1_b_rd_addr; logic signed [31:0] b0_c1_b_rd_data;
    logic b0_c2_w_rd_en; logic [10:0] b0_c2_w_rd_addr; logic signed [15:0] b0_c2_w_rd_data [N_PAR];
    logic b0_c2_b_rd_en; logic [6:0]  b0_c2_b_rd_addr; logic signed [31:0] b0_c2_b_rd_data;
    logic b0_sk_w_rd_en; logic [2:0]  b0_sk_w_rd_addr; logic signed [15:0] b0_sk_w_rd_data [N_PAR];
    logic b0_sk_b_rd_en; logic [6:0]  b0_sk_b_rd_addr; logic signed [31:0] b0_sk_b_rd_data;
    logic b1_c1_w_rd_en; logic [10:0] b1_c1_w_rd_addr; logic signed [15:0] b1_c1_w_rd_data [N_PAR];
    logic b1_c1_b_rd_en; logic [6:0]  b1_c1_b_rd_addr; logic signed [31:0] b1_c1_b_rd_data;
    logic b1_c2_w_rd_en; logic [10:0] b1_c2_w_rd_addr; logic signed [15:0] b1_c2_w_rd_data [N_PAR];
    logic b1_c2_b_rd_en; logic [6:0]  b1_c2_b_rd_addr; logic signed [31:0] b1_c2_b_rd_data;
    logic b2_c1_w_rd_en; logic [10:0] b2_c1_w_rd_addr; logic signed [15:0] b2_c1_w_rd_data [N_PAR];
    logic b2_c1_b_rd_en; logic [6:0]  b2_c1_b_rd_addr; logic signed [31:0] b2_c1_b_rd_data;
    logic b2_c2_w_rd_en; logic [10:0] b2_c2_w_rd_addr; logic signed [15:0] b2_c2_w_rd_data [N_PAR];
    logic b2_c2_b_rd_en; logic [6:0]  b2_c2_b_rd_addr; logic signed [31:0] b2_c2_b_rd_data;
    logic fl0_w_rd_en;   logic [13:0] fl0_w_rd_addr;   logic signed [15:0] fl0_w_rd_data;
    logic fl0_b_rd_en;   logic [6:0]  fl0_b_rd_addr;   logic signed [31:0] fl0_b_rd_data;
    logic fl1_w_rd_en;   logic [13:0] fl1_w_rd_addr;   logic signed [15:0] fl1_w_rd_data;
    logic fl1_b_rd_en;   logic [6:0]  fl1_b_rd_addr;   logic signed [31:0] fl1_b_rd_data;
    logic fl2_w_rd_en;   logic [9:0]  fl2_w_rd_addr;   logic signed [15:0] fl2_w_rd_data;
    logic fl2_b_rd_en;   logic [2:0]  fl2_b_rd_addr;   logic signed [31:0] fl2_b_rd_data;

    genvar p;
    generate
        for (p = 0; p < N_PAR; p++) begin : g_tie_inputs
            assign b0_c1_w_rd_data[p] = '0;
            assign b0_c2_w_rd_data[p] = '0;
            assign b0_sk_w_rd_data[p] = '0;
            assign b1_c1_w_rd_data[p] = '0;
            assign b1_c2_w_rd_data[p] = '0;
            assign b2_c1_w_rd_data[p] = '0;
            assign b2_c2_w_rd_data[p] = '0;
        end
    endgenerate
    assign b0_c1_b_rd_data = '0;
    assign b0_c2_b_rd_data = '0;
    assign b0_sk_b_rd_data = '0;
    assign b1_c1_b_rd_data = '0;
    assign b1_c2_b_rd_data = '0;
    assign b2_c1_b_rd_data = '0;
    assign b2_c2_b_rd_data = '0;
    assign fl0_w_rd_data   = '0;
    assign fl0_b_rd_data   = '0;
    assign fl1_w_rd_data   = '0;
    assign fl1_b_rd_data   = '0;
    assign fl2_w_rd_data   = '0;
    assign fl2_b_rd_data   = '0;

    system_top_stream #(
        .TCN_IN(TCN_IN), .C(C), .K(K), .T_LEN(T_LEN), .N_PAR(N_PAR),
        .AUG_DIM(AUG_DIM), .D_HIDDEN(D_HIDDEN), .D_OUT(D_OUT),
        .USE_INTERNAL_WEIGHT_MEM(USE_INTERNAL_WEIGHT_MEM),
        .USE_BANKED_TCN_WEIGHT_MEM(USE_BANKED_TCN_WEIGHT_MEM),
        .WEIGHT_HEX_DIR(WEIGHT_HEX_DIR),
        .TCN_BANK_HEX_DIR(TCN_BANK_HEX_DIR),
        // Pass BRAM addr widths for N_PAR=8
        .B0_C1_W_ADDR_W(5), .B0_C1_B_ADDR_W(7),
        .B0_C2_W_ADDR_W(11), .B0_C2_B_ADDR_W(7),
        .B0_SK_W_ADDR_W(3), .B0_SK_B_ADDR_W(7),
        .B1_C1_W_ADDR_W(11), .B1_C1_B_ADDR_W(7),
        .B1_C2_W_ADDR_W(11), .B1_C2_B_ADDR_W(7),
        .B2_C1_W_ADDR_W(11), .B2_C1_B_ADDR_W(7),
        .B2_C2_W_ADDR_W(11), .B2_C2_B_ADDR_W(7),
        .FL0_W_ADDR_W(14), .FL0_B_ADDR_W(7),
        .FL1_W_ADDR_W(14), .FL1_B_ADDR_W(7),
        .FL2_W_ADDR_W(10), .FL2_B_ADDR_W(3)
    ) u_system_top_stream (
        .clk(clk), .rst_n(rst_n),
        .in_valid(in_valid), .in_data(in_data),
        .start(start), .pred_stream(pred_stream), .pred_timestamp(pred_timestamp),

        .b0_c1_w_rd_en(b0_c1_w_rd_en), .b0_c1_w_rd_addr(b0_c1_w_rd_addr), .b0_c1_w_rd_data(b0_c1_w_rd_data),
        .b0_c1_b_rd_en(b0_c1_b_rd_en), .b0_c1_b_rd_addr(b0_c1_b_rd_addr), .b0_c1_b_rd_data(b0_c1_b_rd_data),
        .b0_c2_w_rd_en(b0_c2_w_rd_en), .b0_c2_w_rd_addr(b0_c2_w_rd_addr), .b0_c2_w_rd_data(b0_c2_w_rd_data),
        .b0_c2_b_rd_en(b0_c2_b_rd_en), .b0_c2_b_rd_addr(b0_c2_b_rd_addr), .b0_c2_b_rd_data(b0_c2_b_rd_data),
        .b0_sk_w_rd_en(b0_sk_w_rd_en), .b0_sk_w_rd_addr(b0_sk_w_rd_addr), .b0_sk_w_rd_data(b0_sk_w_rd_data),
        .b0_sk_b_rd_en(b0_sk_b_rd_en), .b0_sk_b_rd_addr(b0_sk_b_rd_addr), .b0_sk_b_rd_data(b0_sk_b_rd_data),
        .b1_c1_w_rd_en(b1_c1_w_rd_en), .b1_c1_w_rd_addr(b1_c1_w_rd_addr), .b1_c1_w_rd_data(b1_c1_w_rd_data),
        .b1_c1_b_rd_en(b1_c1_b_rd_en), .b1_c1_b_rd_addr(b1_c1_b_rd_addr), .b1_c1_b_rd_data(b1_c1_b_rd_data),
        .b1_c2_w_rd_en(b1_c2_w_rd_en), .b1_c2_w_rd_addr(b1_c2_w_rd_addr), .b1_c2_w_rd_data(b1_c2_w_rd_data),
        .b1_c2_b_rd_en(b1_c2_b_rd_en), .b1_c2_b_rd_addr(b1_c2_b_rd_addr), .b1_c2_b_rd_data(b1_c2_b_rd_data),
        .b2_c1_w_rd_en(b2_c1_w_rd_en), .b2_c1_w_rd_addr(b2_c1_w_rd_addr), .b2_c1_w_rd_data(b2_c1_w_rd_data),
        .b2_c1_b_rd_en(b2_c1_b_rd_en), .b2_c1_b_rd_addr(b2_c1_b_rd_addr), .b2_c1_b_rd_data(b2_c1_b_rd_data),
        .b2_c2_w_rd_en(b2_c2_w_rd_en), .b2_c2_w_rd_addr(b2_c2_w_rd_addr), .b2_c2_w_rd_data(b2_c2_w_rd_data),
        .b2_c2_b_rd_en(b2_c2_b_rd_en), .b2_c2_b_rd_addr(b2_c2_b_rd_addr), .b2_c2_b_rd_data(b2_c2_b_rd_data),
        .fl0_w_rd_en(fl0_w_rd_en), .fl0_w_rd_addr(fl0_w_rd_addr), .fl0_w_rd_data(fl0_w_rd_data),
        .fl0_b_rd_en(fl0_b_rd_en), .fl0_b_rd_addr(fl0_b_rd_addr), .fl0_b_rd_data(fl0_b_rd_data),
        .fl1_w_rd_en(fl1_w_rd_en), .fl1_w_rd_addr(fl1_w_rd_addr), .fl1_w_rd_data(fl1_w_rd_data),
        .fl1_b_rd_en(fl1_b_rd_en), .fl1_b_rd_addr(fl1_b_rd_addr), .fl1_b_rd_data(fl1_b_rd_data),
        .fl2_w_rd_en(fl2_w_rd_en), .fl2_w_rd_addr(fl2_w_rd_addr), .fl2_w_rd_data(fl2_w_rd_data),
        .fl2_b_rd_en(fl2_b_rd_en), .fl2_b_rd_addr(fl2_b_rd_addr), .fl2_b_rd_data(fl2_b_rd_data)
    );

endmodule
