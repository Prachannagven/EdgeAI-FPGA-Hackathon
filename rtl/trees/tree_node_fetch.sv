// ============================================================================
// tree_node_fetch.sv — BRAM Node Storage for Tree Ensemble
// ============================================================================
// Simple dual-port BRAM: write port for loading, registered read port for
// tree traversal.  Optional $readmemh initialisation for simulation.
//
// Packed 64-bit node format:
//   [63]     is_leaf
//   [62:56]  feature_idx     (7 bits)
//   [55:40]  threshold       (INT16 Q8.7)
//   [39:33]  left_child_idx  (7 bits)
//   [32:26]  right_child_idx (7 bits)
//   [25:10]  leaf_value      (INT16 Q2.13)
//   [9:0]    padding
// ============================================================================

module tree_node_fetch #(
    parameter int ADDR_W        = 15,
    parameter int WIDTH         = 64,
    parameter     MEM_INIT_FILE = ""
)(
    input  logic                clk,

    // Write port (for loading tree data)
    input  logic                wr_en,
    input  logic [ADDR_W-1:0]  wr_addr,
    input  logic [WIDTH-1:0]   wr_data,

    // Read port (for traversal, 1-cycle latency)
    input  logic [ADDR_W-1:0]  rd_addr,
    output logic [WIDTH-1:0]   rd_data
);

    localparam int DEPTH = 1 << ADDR_W;

    logic [WIDTH-1:0] mem [DEPTH];

    initial if (MEM_INIT_FILE != "")
        $readmemh(MEM_INIT_FILE, mem);

    always_ff @(posedge clk) begin
        if (wr_en)
            mem[wr_addr] <= wr_data;
        rd_data <= mem[rd_addr];
    end

endmodule
