// ============================================================================
// synth_wrapper.sv — Pin-reduced wrapper for bitstream generation
// ============================================================================
// Wraps system_top_stream_pl and reduces the 160-bit output bus to a small
// registered hash so the design fits within the xc7z020 package pin count.
// All internal logic is preserved; outputs are folded into a few pins to
// prevent Vivado from optimizing away the inference pipeline.
// ============================================================================

module synth_wrapper #(
    parameter TCN_IN  = 1,
    parameter C       = 64,
    parameter K       = 3,
    parameter T_LEN   = 64,
    parameter N_PAR   = 8,
    parameter AUG_DIM = 24,
    parameter D_HIDDEN = 128,
    parameter D_OUT   = 7,
    parameter USE_INTERNAL_WEIGHT_MEM   = 1'b1,
    parameter USE_BANKED_TCN_WEIGHT_MEM = 1'b0,
    parameter WEIGHT_HEX_DIR  = "",
    parameter TCN_BANK_HEX_DIR = ""
) (
    input  wire                clk,
    input  wire                rst_n,
    input  wire                in_valid,
    input  wire [63:0]         in_data,
    output wire                start,
    output wire [7:0]          pred_hash       // XOR-folded output (8 pins)
);

    wire [16*D_OUT-1:0] pred_stream;
    wire [47:0]         pred_timestamp;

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
    ) u_core (
        .clk            (clk),
        .rst_n          (rst_n),
        .in_valid       (in_valid),
        .in_data        (in_data),
        .start          (start),
        .pred_stream    (pred_stream),
        .pred_timestamp (pred_timestamp)
    );

    // Fold 112-bit pred_stream and 48-bit pred_timestamp into 8-bit hash
    // to preserve all internal logic while fitting IO pin budget.
    reg [7:0] hash_r;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            hash_r <= 8'd0;
        else
            hash_r <= pred_stream[7:0]   ^ pred_stream[15:8]   ^
                      pred_stream[23:16]  ^ pred_stream[31:24]  ^
                      pred_stream[39:32]  ^ pred_stream[47:40]  ^
                      pred_stream[55:48]  ^ pred_stream[63:56]  ^
                      pred_stream[71:64]  ^ pred_stream[79:72]  ^
                      pred_stream[87:80]  ^ pred_stream[95:88]  ^
                      pred_stream[103:96] ^ pred_stream[111:104] ^
                      pred_timestamp[7:0] ^ pred_timestamp[15:8] ^
                      pred_timestamp[23:16] ^ pred_timestamp[31:24] ^
                      pred_timestamp[39:32] ^ pred_timestamp[47:40];
    end

    assign pred_hash = hash_r;

endmodule
