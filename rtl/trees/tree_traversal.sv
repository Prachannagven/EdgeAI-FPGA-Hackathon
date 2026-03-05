// ============================================================================
// tree_traversal.sv — Single-Tree Walker FSM
// ============================================================================
// Walks one decision tree stored in external BRAM.  Starts at node 0
// (root) relative to `tree_base`, compares features[feat_idx] <= threshold,
// follows left/right child pointers until a leaf node is reached, then
// outputs the leaf value.
//
// Latency: 2 cycles per tree level + 3 overhead  →  2*(depth+1)+1 total.
// Max depth 6 → 15 cycles worst-case per tree.
//
// Node format (64-bit, matching tree_node_fetch / tree_export.py):
//   [63]     is_leaf
//   [62:56]  feature_idx     (7 bits, unsigned)
//   [55:40]  threshold       (INT16 Q8.7, signed)
//   [39:33]  left_child_idx  (7 bits, unsigned)
//   [32:26]  right_child_idx (7 bits, unsigned)
//   [25:10]  leaf_value      (INT16 Q2.13, signed)
//   [9:0]    padding
// ============================================================================

module tree_traversal #(
    parameter int N_FEATS   = 106,
    parameter int FEAT_W    = 16,
    parameter int LEAF_W    = 16,
    parameter int NODE_W    = 64,
    parameter int ADDR_W    = 15
)(
    input  logic                        clk,
    input  logic                        rst_n,

    // Control
    input  logic                        start,
    input  logic [ADDR_W-1:0]           tree_base,

    // Feature vector (all features available simultaneously)
    input  logic signed [FEAT_W-1:0]    features [N_FEATS],

    // Node memory read interface (1-cycle registered BRAM)
    output logic [ADDR_W-1:0]           node_addr,
    input  logic [NODE_W-1:0]           node_data,

    // Result
    output logic                        done,
    output logic signed [LEAF_W-1:0]    leaf_value
);

    // --- Node field extraction (active during S_EXEC) -----------------------
    wire                        nd_is_leaf  = node_data[63];
    wire [6:0]                  nd_feat_idx = node_data[62:56];
    wire signed [15:0]          nd_thresh   = $signed(node_data[55:40]);
    wire [6:0]                  nd_left     = node_data[39:33];
    wire [6:0]                  nd_right    = node_data[32:26];
    wire signed [LEAF_W-1:0]   nd_leaf_val = $signed(node_data[25:10]);

    // Feature look-up (106-input mux, acceptable for Zynq-7020)
    wire signed [FEAT_W-1:0]   sel_feat    = features[nd_feat_idx];

    // --- FSM ----------------------------------------------------------------
    typedef enum logic [1:0] {
        S_IDLE  = 2'd0,
        S_FETCH = 2'd1,
        S_EXEC  = 2'd2,
        S_DONE  = 2'd3
    } state_t;

    state_t state;
    logic [6:0] cur_node;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state      <= S_IDLE;
            cur_node   <= '0;
            leaf_value <= '0;
        end else begin
            case (state)
                // ----- Wait for start pulse -----
                S_IDLE: begin
                    if (start) begin
                        cur_node <= '0;          // root = first node in tree
                        state    <= S_FETCH;
                    end
                end

                // ----- Address is on the bus; BRAM registers data -----
                S_FETCH: begin
                    state <= S_EXEC;
                end

                // ----- node_data now valid — decode and decide ----------
                S_EXEC: begin
                    if (nd_is_leaf) begin
                        leaf_value <= nd_leaf_val;
                        state      <= S_DONE;
                    end else begin
                        cur_node <= (sel_feat <= nd_thresh) ? nd_left : nd_right;
                        state    <= S_FETCH;
                    end
                end

                // ----- One-cycle done pulse -----
                S_DONE: begin
                    state <= S_IDLE;
                end
            endcase
        end
    end

    // --- Outputs (active during traversal) ----------------------------------
    assign node_addr = tree_base + ADDR_W'(cur_node);
    assign done      = (state == S_DONE);

endmodule
