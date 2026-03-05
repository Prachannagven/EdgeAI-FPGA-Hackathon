// ============================================================================
// input_augment.sv — Input Augmentation: [x, Δ¹, Δ²]
// ============================================================================
// Expands a single INT8 power channel into 3 channels:
//   ch0 = x[t]                 (raw value)
//   ch1 = x[t] - x[t-1]       (first difference, clamped INT8)
//   ch2 = Δ¹[t] - Δ¹[t-1]    (second difference, clamped INT8)
//
// First sample pads Δ¹=0, Δ²=0 matching PyTorch F.pad(diff(x), (1,0)).
//
// Interface: streaming, one sample per clock when valid.
// Latency: 1 cycle (registered output).
// ============================================================================

module input_augment (
    input  logic                clk,
    input  logic                rst_n,

    input  logic signed [7:0]  x_in,
    input  logic               x_valid,

    output logic signed [7:0]  ch0_out,    // x[t]
    output logic signed [7:0]  ch1_out,    // Δ¹[t]
    output logic signed [7:0]  ch2_out,    // Δ²[t]
    output logic               out_valid
);

    logic signed [7:0] x_prev;
    logic signed [7:0] d1_prev;
    logic               first_sample;

    // Saturate wide signed value to INT8
    function automatic logic signed [7:0] sat8(input int v);
        if (v > 127)       return 8'sd127;
        else if (v < -128) return -8'sd128;
        else               return 8'(v);
    endfunction

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ch0_out      <= 8'sd0;
            ch1_out      <= 8'sd0;
            ch2_out      <= 8'sd0;
            out_valid    <= 1'b0;
            x_prev       <= 8'sd0;
            d1_prev      <= 8'sd0;
            first_sample <= 1'b1;
        end else begin
            out_valid <= 1'b0;
            if (x_valid) begin
                ch0_out <= x_in;

                if (first_sample) begin
                    ch1_out      <= 8'sd0;
                    ch2_out      <= 8'sd0;
                    d1_prev      <= 8'sd0;
                    first_sample <= 1'b0;
                end else begin
                    int d1, d2;
                    d1 = int'(x_in) - int'(x_prev);
                    d2 = d1 - int'(d1_prev);
                    ch1_out <= sat8(d1);
                    ch2_out <= sat8(d2);
                    d1_prev <= sat8(d1);
                end

                x_prev    <= x_in;
                out_valid <= 1'b1;
            end
        end
    end

endmodule
