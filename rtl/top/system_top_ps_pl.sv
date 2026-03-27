// ============================================================================
// system_top_ps_pl.sv - PS/PL-friendly wrapper around system_top
// ============================================================================
// Purpose:
// - Expose a clean AXI4-Lite slave interface for Vivado IP Integrator.
// - Keep weight memories internal (HEX/MEM preload) in system_top.
// - Hide legacy external weight BRAM ports from top-level integration.
// ============================================================================

module system_top_ps_pl #(
    parameter int AXI_ADDR_W = 12,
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
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 CLK CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF S_AXI, ASSOCIATED_RESET rst_n" *)
    input  logic clk,

    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 RST RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  logic rst_n,

    // AXI4-Lite slave interface. AWPROT/ARPROT are accepted and ignored.
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWADDR" *)
    (* X_INTERFACE_PARAMETER = "PROTOCOL AXI4LITE, ADDR_WIDTH 12, DATA_WIDTH 32" *)
    input  logic [AXI_ADDR_W-1:0] s_axi_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWVALID" *)
    input  logic                  s_axi_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWREADY" *)
    output logic                  s_axi_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWPROT" *)
    input  logic [2:0]            s_axi_awprot,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WDATA" *)
    input  logic [31:0]           s_axi_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WSTRB" *)
    input  logic [3:0]            s_axi_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WVALID" *)
    input  logic                  s_axi_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WREADY" *)
    output logic                  s_axi_wready,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI BRESP" *)
    output logic [1:0]            s_axi_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI BVALID" *)
    output logic                  s_axi_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI BREADY" *)
    input  logic                  s_axi_bready,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARADDR" *)
    input  logic [AXI_ADDR_W-1:0] s_axi_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARVALID" *)
    input  logic                  s_axi_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARREADY" *)
    output logic                  s_axi_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARPROT" *)
    input  logic [2:0]            s_axi_arprot,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RDATA" *)
    output logic [31:0]           s_axi_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RRESP" *)
    output logic [1:0]            s_axi_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RVALID" *)
    output logic                  s_axi_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RREADY" *)
    input  logic                  s_axi_rready
);

    // Unused AXI prot fields for AXI-Lite control block compatibility.
    logic [2:0] _unused_awprot;
    logic [2:0] _unused_arprot;
    assign _unused_awprot = s_axi_awprot;
    assign _unused_arprot = s_axi_arprot;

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

    system_top #(
        .TCN_IN(TCN_IN), .C(C), .K(K), .T_LEN(T_LEN), .N_PAR(N_PAR),
        .AUG_DIM(AUG_DIM), .D_HIDDEN(D_HIDDEN), .D_OUT(D_OUT),
        .AXI_ADDR_W(AXI_ADDR_W),
        .USE_INTERNAL_WEIGHT_MEM(USE_INTERNAL_WEIGHT_MEM),
        .USE_BANKED_TCN_WEIGHT_MEM(USE_BANKED_TCN_WEIGHT_MEM),
        .WEIGHT_HEX_DIR(WEIGHT_HEX_DIR),
        .TCN_BANK_HEX_DIR(TCN_BANK_HEX_DIR)
    ) u_system_top (
        .clk(clk), .rst_n(rst_n),
        .s_awaddr(s_axi_awaddr), .s_awvalid(s_axi_awvalid), .s_awready(s_axi_awready),
        .s_wdata(s_axi_wdata), .s_wstrb(s_axi_wstrb), .s_wvalid(s_axi_wvalid), .s_wready(s_axi_wready),
        .s_bresp(s_axi_bresp), .s_bvalid(s_axi_bvalid), .s_bready(s_axi_bready),
        .s_araddr(s_axi_araddr), .s_arvalid(s_axi_arvalid), .s_arready(s_axi_arready),
        .s_rdata(s_axi_rdata), .s_rresp(s_axi_rresp), .s_rvalid(s_axi_rvalid), .s_rready(s_axi_rready),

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
