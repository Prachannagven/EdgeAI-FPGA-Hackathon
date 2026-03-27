// fpga_transmitter.v
module fpga_transmitter (
    input  wire         clk,
    input  wire         rst,
    input  wire         start,
    input  wire [2:0]   word_count,
    input  wire [111:0] data_in,
    output reg          clk_out,
    output reg  [3:0]   data_out,
    output reg          change,
    output reg          done,
    output reg          tx
);

    localparam IDLE      = 3'd0,
               LOAD      = 3'd1,
               SEND_SETUP = 3'd2,  // data stable, clk low
               SEND_CLOCK = 3'd3,  // clk high, data held
               CHANGE_ST = 3'd4,
               DONE_ST   = 3'd5;

    reg [2:0]  state;
    reg [2:0]  word_idx;
    reg [1:0]  nibble_idx;
    reg [15:0] shift_reg;
    reg        start_prev;
    wire [2:0] last_word_idx;

    wire [15:0] data_arr [0:6];
    
    assign data_arr[0] = data_in[111:96];
    assign data_arr[1] = data_in[95:80];
    assign data_arr[2] = data_in[79:64];
    assign data_arr[3] = data_in[63:48];
    assign data_arr[4] = data_in[47:32];
    assign data_arr[5] = data_in[31:16];
    assign data_arr[6] = data_in[15:0];
    assign last_word_idx = (word_count == 3'd0) ? 3'd0 : (word_count - 3'd1);

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            state      <= IDLE;
            word_idx   <= 0;
            nibble_idx <= 0;
            shift_reg  <= 0;
            start_prev <= 0;
            data_out   <= 4'b0;
            change     <= 0;
            done       <= 0;
            tx         <= 0;
            clk_out    <= 0;
        end else begin
            change  <= 0;
            clk_out <= 0;
            start_prev <= start;

            case (state)
                IDLE: begin
                    done       <= 0;
                    tx         <= 0;
                    word_idx   <= 0;
                    nibble_idx <= 0;
                    data_out   <= 4'b0;
                    if (start && !start_prev && (word_count != 3'd0))
                        state <= LOAD;
                end

                LOAD: begin
                    shift_reg  <= data_arr[word_idx];
                    nibble_idx <= 0;
                    tx         <= 1;
                    state      <= SEND_SETUP;
                end

                // Cycle 1: put data on bus, clock low
                SEND_SETUP: begin
                    tx       <= 1;
                    clk_out  <= 0;
                    data_out <= shift_reg[15 - nibble_idx*4 -: 4];
                    state    <= SEND_CLOCK;
                end

                // Cycle 2: raise clock, data held stable
                SEND_CLOCK: begin
                    tx      <= 1;
                    clk_out <= 1;
                    // data_out unchanged - Pi samples here on rising edge

                    if (nibble_idx == 2'd3) begin
                        nibble_idx <= 0;
                        if (word_idx == last_word_idx)
                            state <= DONE_ST;
                        else begin
                            word_idx <= word_idx + 1;
                            state    <= CHANGE_ST;
                        end
                    end else begin
                        nibble_idx <= nibble_idx + 1;
                        state      <= SEND_SETUP;
                    end
                end

                CHANGE_ST: begin
                    change   <= 1;
                    tx       <= 1;
                    data_out <= 4'b0;
                    state    <= LOAD;
                end

                DONE_ST: begin
                    done     <= 1;
                    tx       <= 0;
                    data_out <= 4'b0;
                    state    <= IDLE;
                end

                default: state <= IDLE;
            endcase
        end
    end

endmodule