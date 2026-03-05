// ============================================================================
// ensemble_accumulator.sv — Multi-Tree Ensemble Controller + Accumulator
// ============================================================================
// Sequences through `n_trees` trees, drives tree_traversal for each,
// accumulates leaf values into an INT32 result, and adds the baseline.
//
// Interface wires connect to an external tree_traversal instance and an
// external offset ROM (both instantiated in tree_ensemble_top).
//
// Accumulator:  prediction = baseline + Σ leaf_value[t]  (INT32 Q2.13)
// ============================================================================

module ensemble_accumulator #(
    parameter int N_TREES_MAX = 300,
    parameter int LEAF_W      = 16,
    parameter int ACC_W       = 32,
    parameter int ADDR_W      = 15,
    parameter int TREE_IDX_W  = $clog2(N_TREES_MAX + 1)
)(
    input  logic                        clk,
    input  logic                        rst_n,

    // Control
    input  logic                        start,
    input  logic [TREE_IDX_W-1:0]       n_trees,
    input  logic signed [ACC_W-1:0]     baseline,       // Q2.13

    // Offset ROM interface (combinational read)
    output logic [TREE_IDX_W-1:0]       offset_addr,
    input  logic [ADDR_W-1:0]           offset_data,

    // Tree traversal interface (connect to tree_traversal instance)
    output logic                        trav_start,
    output logic [ADDR_W-1:0]           trav_tree_base,
    input  logic                        trav_done,
    input  logic signed [LEAF_W-1:0]    trav_leaf,

    // Result
    output logic                        done,
    output logic signed [ACC_W-1:0]     prediction
);

    // --- FSM ----------------------------------------------------------------
    typedef enum logic [1:0] {
        S_IDLE       = 2'd0,
        S_START_TRAV = 2'd1,
        S_WAIT_TRAV  = 2'd2,
        S_DONE       = 2'd3
    } state_t;

    state_t state;
    logic [TREE_IDX_W-1:0] tree_idx;
    logic signed [ACC_W-1:0] acc;

    // Sign-extend leaf value to accumulator width
    wire signed [ACC_W-1:0] leaf_ext = {{(ACC_W-LEAF_W){trav_leaf[LEAF_W-1]}}, trav_leaf};

    // Offset ROM is addressed combinationally by tree_idx
    assign offset_addr = tree_idx;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state      <= S_IDLE;
            tree_idx   <= '0;
            acc        <= '0;
            prediction <= '0;
        end else begin
            case (state)
                // ----- Wait for start -----
                S_IDLE: begin
                    if (start) begin
                        tree_idx <= '0;
                        acc      <= baseline;
                        state    <= S_START_TRAV;
                    end
                end

                // ----- Launch tree_traversal for current tree -----
                S_START_TRAV: begin
                    state <= S_WAIT_TRAV;
                end

                // ----- Wait for traversal to finish -----
                S_WAIT_TRAV: begin
                    if (trav_done) begin
                        acc <= acc + leaf_ext;
                        if (tree_idx == n_trees - 1) begin
                            prediction <= acc + leaf_ext;
                            state      <= S_DONE;
                        end else begin
                            tree_idx <= tree_idx + 1;
                            state    <= S_START_TRAV;
                        end
                    end
                end

                // ----- prediction valid, done pulse -----
                S_DONE: begin
                    state <= S_IDLE;
                end
            endcase
        end
    end

    // --- Combinational outputs ----------------------------------------------
    assign trav_start     = (state == S_START_TRAV);
    assign trav_tree_base = offset_data;    // from offset ROM[tree_idx]
    assign done           = (state == S_DONE);

endmodule
