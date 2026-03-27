// ============================================================================
// axi_lite_ctrl.sv — AXI4-Lite control/data slave for inference system
// ============================================================================
// Register map for PS↔PL communication:
//
//   Offset  Name            R/W   Description
//   0x00    CTRL            W     [0] start_inference, [1] push_sample,
//                                 [2] clear_buffer
//                                 (self-clearing: write 1 to trigger)
//   0x04    STATUS          R     [0] busy, [1] done, [7:2] fill_count
//   0x08    SAMPLE_IN       W     Normalised sample (INT16 in bits [15:0])
//   0x0C    TIMESTAMP       W     [31:24] month, [23:16] day, [15:8] hour, [7:0] minute
//   0x10    TIMESTAMP2      W     [15:8] dow (0-6), [7:0] week (1-52)
//   0x14-0x70 AUG_DATA[0..23] R   Computed features (read-only from PL)
//   0x74-0x8C RESULT[0..6]  R     FNN output (INT16 in bits [15:0])
//
// Total address space: 0x90 = 144 bytes
//
// Typical PS flow:
//   1. Write new sample to SAMPLE_IN (0x08)
//   2. Write TIMESTAMP (0x0C) and TIMESTAMP2 (0x10)
//   3. Write CTRL[1] = 1 to push sample into buffer
//      Optional: write CTRL[2] = 1 once to clear/replace whole buffer
//   4. (repeat 1-3 until 64 samples buffered)
//   5. Write CTRL[0] = 1 to start inference
//   6. Poll STATUS until done=1
//   7. Read RESULT[0..6]
// ============================================================================

module axi_lite_ctrl
#(
    parameter int AXI_ADDR_W = 12,    // address width (from AXI interconnect)
    parameter int AUG_DIM    = 24,
    parameter int D_OUT      = 7
)(
    input  logic aclk,
    input  logic aresetn,

    // ── AXI4-Lite Write Address ──────────────────────────────────────
    input  logic [AXI_ADDR_W-1:0] s_awaddr,
    input  logic                   s_awvalid,
    output logic                   s_awready,
    // ── AXI4-Lite Write Data ─────────────────────────────────────────
    input  logic [31:0]            s_wdata,
    input  logic [3:0]             s_wstrb,
    input  logic                   s_wvalid,
    output logic                   s_wready,
    // ── AXI4-Lite Write Response ─────────────────────────────────────
    output logic [1:0]             s_bresp,
    output logic                   s_bvalid,
    input  logic                   s_bready,
    // ── AXI4-Lite Read Address ───────────────────────────────────────
    input  logic [AXI_ADDR_W-1:0] s_araddr,
    input  logic                   s_arvalid,
    output logic                   s_arready,
    // ── AXI4-Lite Read Data ──────────────────────────────────────────
    output logic [31:0]            s_rdata,
    output logic [1:0]             s_rresp,
    output logic                   s_rvalid,
    input  logic                   s_rready,

    // ── Interface to aug_feature_compute ──────────────────────────────
    output logic                    push_valid,
    output logic signed [15:0]      push_data,
    output logic                    trigger_inference,
    output logic                    clear_buffer,

    // ── Timestamp outputs (to aug_feature_compute) ───────────────────
    output logic [7:0]              ts_month,
    output logic [7:0]              ts_day,
    output logic [7:0]              ts_hour,
    output logic [7:0]              ts_minute,
    output logic [7:0]              ts_dow,
    output logic [7:0]              ts_week,

    // ── Computed features (read-only, from aug_feature_compute) ──────
    input  logic signed [15:0]      aug_feat_in [AUG_DIM],

    // ── Status from inference pipeline ───────────────────────────────
    input  logic                    inf_busy,
    input  logic                    inf_done,
    input  logic [6:0]              fill_count,

    // ── Results from FNN output ──────────────────────────────────────
    input  logic                    y_valid,
    input  logic signed [15:0]      y_data [D_OUT]
);

    // ── Register file ────────────────────────────────────────────────
    logic signed [15:0] sample_reg;
    logic [31:0]        timestamp_reg;
    logic [31:0]        timestamp2_reg;
    logic signed [15:0] result_regs [D_OUT];
    logic               done_sticky;

    // Output assignments
    assign push_data  = sample_reg;
    assign ts_month   = timestamp_reg[31:24];
    assign ts_day     = timestamp_reg[23:16];
    assign ts_hour    = timestamp_reg[15:8];
    assign ts_minute  = timestamp_reg[7:0];
    assign ts_dow     = timestamp2_reg[15:8];
    assign ts_week    = timestamp2_reg[7:0];

    // ── Capture results on y_valid ───────────────────────────────────
    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            done_sticky <= 1'b0;
            for (int i = 0; i < D_OUT; i++) result_regs[i] <= '0;
        end else begin
            if (y_valid) begin
                for (int i = 0; i < D_OUT; i++) result_regs[i] <= y_data[i];
                done_sticky <= 1'b1;
            end
            if (trigger_inference) done_sticky <= 1'b0;
        end
    end

    // ── AXI4-Lite Write FSM ─────────────────────────────────────────
    //  AW and W accepted in any order; response after both captured.
    //  Key: awready / wready / bvalid are 1-cycle pulses driven by
    //       combinational logic so that the handshake is visible the
    //       same cycle it is accepted.  A registered "got_aw / got_w"
    //       pair tracks progress.
    // ──────────────────────────────────────────────────────────────────
    logic [AXI_ADDR_W-1:0] wr_addr;
    logic                   got_aw, got_w;
    logic                   wr_resp_ff;  // 1 while bvalid is asserted

    // Word address for register decode (use latched addr if AW
    // arrived in a previous cycle, otherwise the live bus).
    logic [5:0] dec_waddr;
    assign dec_waddr = got_aw ? wr_addr[7:2] : s_awaddr[7:2];

    assign s_bresp = 2'b00;  // OKAY

    // Combinational ready / valid — no 1-cycle latency
    assign s_awready = !aresetn ? 1'b0 : (!got_aw && !wr_resp_ff);
    assign s_wready  = !aresetn ? 1'b0 : (!got_w  && !wr_resp_ff);
    assign s_bvalid  = wr_resp_ff;

    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            got_aw           <= 1'b0;
            got_w            <= 1'b0;
            wr_resp_ff       <= 1'b0;
            push_valid       <= 1'b0;
            trigger_inference<= 1'b0;
            clear_buffer     <= 1'b0;
            sample_reg       <= '0;
            timestamp_reg    <= '0;
            timestamp2_reg   <= '0;
            wr_addr          <= '0;
        end else begin
            // Self-clearing pulses
            push_valid        <= 1'b0;
            trigger_inference <= 1'b0;
            clear_buffer      <= 1'b0;

            // ── Response phase: hold bvalid until bready ──────────
            if (wr_resp_ff) begin
                if (s_bready) begin
                    wr_resp_ff <= 1'b0;   // handshake done
                    got_aw     <= 1'b0;
                    got_w      <= 1'b0;
                end
            end else begin
                // ── Address channel ────────────────────────────────
                if (s_awvalid && s_awready) begin
                    wr_addr <= s_awaddr;
                    got_aw  <= 1'b1;
                end

                // ── Data channel ───────────────────────────────────
                if (s_wvalid && s_wready) begin
                    got_w <= 1'b1;
                end

                // ── Both channels captured → decode + enter resp ──
                //  Accept AW+W on the same cycle (combinational
                //  readies), so check the "will-be" values.
                if ((got_aw || (s_awvalid && s_awready)) &&
                    (got_w  || (s_wvalid  && s_wready ))) begin
                    // Decode register write
                    case (dec_waddr)
                        6'h00: begin  // CTRL
                            if (s_wdata[0]) trigger_inference <= 1'b1;
                            if (s_wdata[1]) push_valid        <= 1'b1;
                            if (s_wdata[2]) clear_buffer      <= 1'b1;
                        end
                        6'h02: sample_reg     <= signed'(s_wdata[15:0]);  // 0x08
                        6'h03: timestamp_reg  <= s_wdata;                  // 0x0C
                        6'h04: timestamp2_reg <= s_wdata;                  // 0x10
                        default: ;  // AUG_DATA / RESULT are read-only
                    endcase
                    wr_resp_ff <= 1'b1;   // assert bvalid next cycle
                end
            end
        end
    end

    // ── AXI4-Lite Read FSM ──────────────────────────────────────────
    //  arready is combinational (accept address immediately when idle).
    //  rvalid is registered and held until rready handshake completes.
    // ──────────────────────────────────────────────────────────────────
    logic rd_resp_ff;  // 1 while rvalid is asserted

    assign s_rresp   = 2'b00;  // OKAY
    assign s_arready = !aresetn ? 1'b0 : !rd_resp_ff;
    assign s_rvalid  = rd_resp_ff;

    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            rd_resp_ff <= 1'b0;
            s_rdata    <= '0;
        end else begin
            if (rd_resp_ff) begin
                // Response phase: hold rvalid until rready
                if (s_rready) begin
                    rd_resp_ff <= 1'b0;
                end
            end else if (s_arvalid) begin
                // Accept address and latch read data
                case (s_araddr[7:2])
                    6'h01: s_rdata <= {24'd0, 1'b0, fill_count, done_sticky, inf_busy};  // STATUS (0x04)
                    6'h02: s_rdata <= {16'd0, sample_reg};
                    6'h03: s_rdata <= timestamp_reg;
                    6'h04: s_rdata <= timestamp2_reg;
                    default: begin
                        // AUG_DATA readback (0x14-0x70, word offsets 5..28)
                        if (s_araddr[7:2] >= 6'h05 && s_araddr[7:2] < 6'h05 + AUG_DIM)
                            s_rdata <= {16'd0, aug_feat_in[s_araddr[7:2] - 6'h05]};
                        // RESULT (0x74-0x8C, word offsets 0x1D..0x23)
                        else if (s_araddr[7:2] >= 6'h1D && s_araddr[7:2] < 6'h1D + D_OUT)
                            s_rdata <= {16'd0, result_regs[s_araddr[7:2] - 6'h1D]};
                        else
                            s_rdata <= 32'hDEADBEEF;
                    end
                endcase
                rd_resp_ff <= 1'b1;   // assert rvalid next cycle
            end
        end
    end

endmodule
