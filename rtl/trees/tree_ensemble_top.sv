// ============================================================================
// tree_ensemble_top.sv — Tree Ensemble Accelerator Top-Level
// ============================================================================
// Assembles tree_node_fetch (BRAM), tree_traversal (walker FSM), and
// ensemble_accumulator (controller + adder) to evaluate a HistGBR ensemble
// for one forecast horizon.
//
// Node BRAM and offset ROM are initialised via $readmemh for simulation.
// For FPGA deployment, data would be loaded via AXI from DDR.
//
// Interface:
//   features[106] (INT16 Q8.7)  +  start  +  n_trees  +  baseline
//   →  prediction (INT32 Q2.13)  +  done
// ============================================================================

module tree_ensemble_top #(
    parameter int  ADDR_W       = 15,
    parameter int  N_TREES_MAX  = 300,
    parameter int  N_FEATS      = 106,
    parameter int  FEAT_W       = 16,
    parameter int  LEAF_W       = 16,
    parameter int  ACC_W        = 32,
    parameter      NODE_FILE    = "",
    parameter      OFFSET_FILE  = ""
)(
    input  logic                                clk,
    input  logic                                rst_n,

    // Feature vector (42 aug Q8.7 + 64 repr sign-extended to INT16)
    input  logic signed [FEAT_W-1:0]            features [N_FEATS],

    // Ensemble control
    input  logic                                start,
    input  logic [$clog2(N_TREES_MAX+1)-1:0]    n_trees,
    input  logic signed [ACC_W-1:0]             baseline,   // Q2.13

    // Write port for node BRAM (unused in $readmemh mode)
    input  logic                                node_wr_en,
    input  logic [ADDR_W-1:0]                   node_wr_addr,
    input  logic [63:0]                         node_wr_data,

    // Write port for offset ROM (for per-horizon reload)
    input  logic                                offset_wr_en,
    input  logic [TREE_IDX_W-1:0]               offset_wr_addr,
    input  logic [ADDR_W-1:0]                   offset_wr_data,

    // Result
    output logic                                done,
    output logic signed [ACC_W-1:0]             prediction
);

    localparam int TREE_IDX_W = $clog2(N_TREES_MAX + 1);

    // ---- Internal wires ---------------------------------------------------
    // Traversal ↔ BRAM
    wire [ADDR_W-1:0]           trav_node_addr;
    wire [63:0]                 trav_node_data;

    // Accumulator ↔ Traversal
    wire                        trav_start_w;
    wire [ADDR_W-1:0]           trav_tree_base_w;
    wire                        trav_done_w;
    wire signed [LEAF_W-1:0]   trav_leaf_w;

    // Accumulator ↔ Offset ROM
    wire [TREE_IDX_W-1:0]      offset_addr_w;
    wire [ADDR_W-1:0]           offset_data_w;

    // ---- Node BRAM --------------------------------------------------------
    tree_node_fetch #(
        .ADDR_W        (ADDR_W),
        .WIDTH         (64),
        .MEM_INIT_FILE (NODE_FILE)
    ) u_node_bram (
        .clk     (clk),
        .wr_en   (node_wr_en),
        .wr_addr (node_wr_addr),
        .wr_data (node_wr_data),
        .rd_addr (trav_node_addr),
        .rd_data (trav_node_data)
    );

    // ---- Tree Traversal FSM -----------------------------------------------
    tree_traversal #(
        .N_FEATS (N_FEATS),
        .FEAT_W  (FEAT_W),
        .LEAF_W  (LEAF_W),
        .NODE_W  (64),
        .ADDR_W  (ADDR_W)
    ) u_traversal (
        .clk       (clk),
        .rst_n     (rst_n),
        .start     (trav_start_w),
        .tree_base (trav_tree_base_w),
        .features  (features),
        .node_addr (trav_node_addr),
        .node_data (trav_node_data),
        .done      (trav_done_w),
        .leaf_value(trav_leaf_w)
    );

    // ---- Offset ROM (combinational read, writable for reload) -------------
    logic [ADDR_W-1:0] offset_mem [N_TREES_MAX];

    initial if (OFFSET_FILE != "")
        $readmemh(OFFSET_FILE, offset_mem);

    always_ff @(posedge clk)
        if (offset_wr_en)
            offset_mem[offset_wr_addr] <= offset_wr_data;

    assign offset_data_w = offset_mem[offset_addr_w];

    // ---- Ensemble Accumulator ---------------------------------------------
    ensemble_accumulator #(
        .N_TREES_MAX (N_TREES_MAX),
        .LEAF_W      (LEAF_W),
        .ACC_W       (ACC_W),
        .ADDR_W      (ADDR_W),
        .TREE_IDX_W  (TREE_IDX_W)
    ) u_accum (
        .clk            (clk),
        .rst_n          (rst_n),
        .start          (start),
        .n_trees        (n_trees),
        .baseline       (baseline),
        .offset_addr    (offset_addr_w),
        .offset_data    (offset_data_w),
        .trav_start     (trav_start_w),
        .trav_tree_base (trav_tree_base_w),
        .trav_done      (trav_done_w),
        .trav_leaf      (trav_leaf_w),
        .done           (done),
        .prediction     (prediction)
    );

endmodule
