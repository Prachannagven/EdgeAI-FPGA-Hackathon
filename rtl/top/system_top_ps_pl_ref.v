// ============================================================================
// system_top_ps_pl_ref.v - Verilog shim for Vivado BD module reference
// ============================================================================
// Vivado 2019.2 block-design module reference requires a Verilog top file.
// This shim instantiates the SystemVerilog system_top while exposing AXI4-Lite.
// ============================================================================

module system_top_ps_pl_ref #(
    parameter AXI_ADDR_W = 12,
    parameter TCN_IN = 1,
    parameter C = 64,
    parameter K = 3,
    parameter T_LEN = 64,
    parameter N_PAR = 16,
    parameter AUG_DIM = 24,
    parameter D_HIDDEN = 128,
    parameter D_OUT = 7,
    parameter USE_INTERNAL_WEIGHT_MEM = 1,
    parameter WEIGHT_HEX_DIR = ""
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 CLK CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF S_AXI, ASSOCIATED_RESET rst_n" *)
    input  clk,

    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 RST RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  rst_n,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWADDR" *)
    (* X_INTERFACE_PARAMETER = "PROTOCOL AXI4LITE, ADDR_WIDTH 12, DATA_WIDTH 32" *)
    input  [AXI_ADDR_W-1:0] s_axi_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWVALID" *)
    input                   s_axi_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWREADY" *)
    output                  s_axi_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWPROT" *)
    input  [2:0]            s_axi_awprot,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WDATA" *)
    input  [31:0]           s_axi_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WSTRB" *)
    input  [3:0]            s_axi_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WVALID" *)
    input                   s_axi_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WREADY" *)
    output                  s_axi_wready,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI BRESP" *)
    output [1:0]            s_axi_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI BVALID" *)
    output                  s_axi_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI BREADY" *)
    input                   s_axi_bready,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARADDR" *)
    input  [AXI_ADDR_W-1:0] s_axi_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARVALID" *)
    input                   s_axi_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARREADY" *)
    output                  s_axi_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARPROT" *)
    input  [2:0]            s_axi_arprot,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RDATA" *)
    output [31:0]           s_axi_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RRESP" *)
    output [1:0]            s_axi_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RVALID" *)
    output                  s_axi_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RREADY" *)
    input                   s_axi_rready
);

    wire [2:0] _unused_awprot = s_axi_awprot;
    wire [2:0] _unused_arprot = s_axi_arprot;

    // Legacy external BRAM ports are tied off because system_top uses internal memories.
    wire b0_c1_w_rd_en; wire [3:0]  b0_c1_w_rd_addr; wire signed [15:0] b0_c1_w_rd_data [0:N_PAR-1];
    wire b0_c1_b_rd_en; wire [6:0]  b0_c1_b_rd_addr; wire signed [31:0] b0_c1_b_rd_data;
    wire b0_c2_w_rd_en; wire [9:0]  b0_c2_w_rd_addr; wire signed [15:0] b0_c2_w_rd_data [0:N_PAR-1];
    wire b0_c2_b_rd_en; wire [6:0]  b0_c2_b_rd_addr; wire signed [31:0] b0_c2_b_rd_data;
    wire b0_sk_w_rd_en; wire [1:0]  b0_sk_w_rd_addr; wire signed [15:0] b0_sk_w_rd_data [0:N_PAR-1];
    wire b0_sk_b_rd_en; wire [6:0]  b0_sk_b_rd_addr; wire signed [31:0] b0_sk_b_rd_data;
    wire b1_c1_w_rd_en; wire [9:0]  b1_c1_w_rd_addr; wire signed [15:0] b1_c1_w_rd_data [0:N_PAR-1];
    wire b1_c1_b_rd_en; wire [6:0]  b1_c1_b_rd_addr; wire signed [31:0] b1_c1_b_rd_data;
    wire b1_c2_w_rd_en; wire [9:0]  b1_c2_w_rd_addr; wire signed [15:0] b1_c2_w_rd_data [0:N_PAR-1];
    wire b1_c2_b_rd_en; wire [6:0]  b1_c2_b_rd_addr; wire signed [31:0] b1_c2_b_rd_data;
    wire b2_c1_w_rd_en; wire [9:0]  b2_c1_w_rd_addr; wire signed [15:0] b2_c1_w_rd_data [0:N_PAR-1];
    wire b2_c1_b_rd_en; wire [6:0]  b2_c1_b_rd_addr; wire signed [31:0] b2_c1_b_rd_data;
    wire b2_c2_w_rd_en; wire [9:0]  b2_c2_w_rd_addr; wire signed [15:0] b2_c2_w_rd_data [0:N_PAR-1];
    wire b2_c2_b_rd_en; wire [6:0]  b2_c2_b_rd_addr; wire signed [31:0] b2_c2_b_rd_data;
    wire fl0_w_rd_en;   wire [13:0] fl0_w_rd_addr;   wire signed [15:0] fl0_w_rd_data;
    wire fl0_b_rd_en;   wire [6:0]  fl0_b_rd_addr;   wire signed [31:0] fl0_b_rd_data;
    wire fl1_w_rd_en;   wire [13:0] fl1_w_rd_addr;   wire signed [15:0] fl1_w_rd_data;
    wire fl1_b_rd_en;   wire [6:0]  fl1_b_rd_addr;   wire signed [31:0] fl1_b_rd_data;
    wire fl2_w_rd_en;   wire [9:0]  fl2_w_rd_addr;   wire signed [15:0] fl2_w_rd_data;
    wire fl2_b_rd_en;   wire [2:0]  fl2_b_rd_addr;   wire signed [31:0] fl2_b_rd_data;

    genvar p;
    generate
        for (p = 0; p < N_PAR; p = p + 1) begin : g_tie_data
            assign b0_c1_w_rd_data[p] = 16'sd0;
            assign b0_c2_w_rd_data[p] = 16'sd0;
            assign b0_sk_w_rd_data[p] = 16'sd0;
            assign b1_c1_w_rd_data[p] = 16'sd0;
            assign b1_c2_w_rd_data[p] = 16'sd0;
            assign b2_c1_w_rd_data[p] = 16'sd0;
            assign b2_c2_w_rd_data[p] = 16'sd0;
        end
    endgenerate

    assign b0_c1_b_rd_data = 32'sd0;
    assign b0_c2_b_rd_data = 32'sd0;
    assign b0_sk_b_rd_data = 32'sd0;
    assign b1_c1_b_rd_data = 32'sd0;
    assign b1_c2_b_rd_data = 32'sd0;
    assign b2_c1_b_rd_data = 32'sd0;
    assign b2_c2_b_rd_data = 32'sd0;
    assign fl0_w_rd_data   = 16'sd0;
    assign fl0_b_rd_data   = 32'sd0;
    assign fl1_w_rd_data   = 16'sd0;
    assign fl1_b_rd_data   = 32'sd0;
    assign fl2_w_rd_data   = 16'sd0;
    assign fl2_b_rd_data   = 32'sd0;

    system_top #(
        .TCN_IN(TCN_IN), .C(C), .K(K), .T_LEN(T_LEN), .N_PAR(N_PAR),
        .AUG_DIM(AUG_DIM), .D_HIDDEN(D_HIDDEN), .D_OUT(D_OUT),
        .AXI_ADDR_W(AXI_ADDR_W),
        .USE_INTERNAL_WEIGHT_MEM(USE_INTERNAL_WEIGHT_MEM),
        .WEIGHT_HEX_DIR(WEIGHT_HEX_DIR)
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
