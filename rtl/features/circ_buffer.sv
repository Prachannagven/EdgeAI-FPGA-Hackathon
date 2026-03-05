// ============================================================================
// circ_buffer.sv — Circular BRAM Buffer for Power History
// ============================================================================
// Stores DEPTH samples of signed 16-bit power values in a circular buffer.
// One write port (new sample), one read port (read at arbitrary lag).
//
// Interface:
//   push(sample)  : writes sample at head, advances head pointer
//   read_lag(lag)  : returns sample from (head - lag) mod DEPTH
//                    lag=0 → most recent, lag=1 → one step back, etc.
//
// The buffer maps to Block RAM on Zynq-7020.
// DEPTH=1440 fits in a single 36Kb BRAM (1440 × 16 = 23040 bits).
//
// count tracks how many samples have been written (0..DEPTH).
// ============================================================================

module circ_buffer #(
    parameter int DEPTH = 1440,
    parameter int WIDTH = 16
)(
    input  logic                        clk,
    input  logic                        rst_n,

    // Write port
    input  logic signed [WIDTH-1:0]     wr_data,
    input  logic                        wr_en,

    // Read port: lag-based access
    input  logic [$clog2(DEPTH)-1:0]    rd_lag,
    output logic signed [WIDTH-1:0]     rd_data,

    // Status
    output logic [$clog2(DEPTH):0]      count
);

    localparam int ADDR_W = $clog2(DEPTH);

    // ── Storage ──────────────────────────────────────────────────────────
    logic signed [WIDTH-1:0] mem [DEPTH];

    // Head pointer: points to the NEXT write location
    logic [ADDR_W-1:0] head;

    // ── Write logic ──────────────────────────────────────────────────────
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            head  <= '0;
            count <= '0;
        end else if (wr_en) begin
            mem[head] <= wr_data;
            head <= (head == ADDR_W'(DEPTH - 1)) ? '0 : head + 1;
            if (count < DEPTH[ADDR_W:0])
                count <= count + 1;
        end
    end

    // ── Read logic: rd_lag=0 → most recent written sample ────────────────
    // Most recent is at (head - 1) mod DEPTH when count > 0.
    // lag=N means N steps back from most recent = (head - 1 - N) mod DEPTH.
    logic [ADDR_W-1:0] rd_addr;

    always_comb begin
        // head points to next write slot, so last written = head-1
        // lag=0 → head-1, lag=1 → head-2, etc.
        logic [ADDR_W:0] raw_addr;
        raw_addr = {1'b0, head} - 1 - {1'b0, rd_lag};
        // Modular wrap: if negative, add DEPTH
        if (raw_addr[ADDR_W])  // MSB set = underflow
            rd_addr = ADDR_W'(raw_addr + DEPTH);
        else if (raw_addr >= DEPTH)
            rd_addr = ADDR_W'(raw_addr - DEPTH);
        else
            rd_addr = ADDR_W'(raw_addr);
    end

    assign rd_data = mem[rd_addr];

endmodule
