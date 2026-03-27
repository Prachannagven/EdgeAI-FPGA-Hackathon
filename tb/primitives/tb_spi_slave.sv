// ============================================================================
// tb_spi_slave.sv — Testbench for spi_slave module
// ============================================================================
// Tests SPI Mode 0 (CPOL=0, CPHA=0) communication:
// - 64-bit word receive (MOSI → rx_shift)
// - 168-bit MISO output (prediction readback)
// - in_valid pulse generation on CS rise
// ============================================================================

module tb_spi_slave;

    localparam int D_OUT = 7;
    localparam int SPI_HALF_PERIOD = 25;
    localparam int DATA_BITS = 64;
    localparam int MISO_BITS = 168;

    logic clk;
    logic rst_n;
    logic spi_sclk;
    logic spi_mosi;
    logic spi_miso;
    logic spi_cs_n;

    logic        in_valid;
    logic [63:0] in_data;
    logic                    pred_valid;
    logic [16*D_OUT-1:0]    pred_stream;
    logic [47:0]            pred_timestamp;

    spi_slave #(
        .D_OUT(D_OUT)
    ) dut (
        .clk            (clk),
        .rst_n          (rst_n),
        .spi_sclk       (spi_sclk),
        .spi_mosi        (spi_mosi),
        .spi_miso        (spi_miso),
        .spi_cs_n        (spi_cs_n),
        .in_valid        (in_valid),
        .in_data         (in_data),
        .pred_valid      (pred_valid),
        .pred_stream     (pred_stream),
        .pred_timestamp  (pred_timestamp)
    );

    always #5 clk = ~clk;

    logic [63:0] captured_data;

    task automatic spi_transfer(input logic [63:0] tx_data, output logic [63:0] rx_data);
        logic [63:0] shift = tx_data;
        
        spi_cs_n <= 1'b1;
        @(posedge clk);
        @(posedge clk);
        
        spi_cs_n <= 1'b0;
        repeat (SPI_HALF_PERIOD) @(posedge clk);

        for (int i = 0; i < DATA_BITS; i++) begin
            spi_mosi <= shift[63];
            shift = {shift[62:0], 1'b0};
            spi_sclk <= 1'b1;
            repeat (SPI_HALF_PERIOD) @(posedge clk);
            spi_sclk <= 1'b0;
            repeat (SPI_HALF_PERIOD) @(posedge clk);
        end

        spi_cs_n <= 1'b1;
        spi_mosi <= 1'b0;
        
        for (int j = 0; j < 5; j++) begin
            @(posedge clk);
            if (in_valid) rx_data = in_data;
        end
    endtask

    task automatic spi_read_miso(output logic [MISO_BITS-1:0] frame);
        logic [MISO_BITS-1:0] shift = '0;
        spi_cs_n <= 1'b0;
        repeat (SPI_HALF_PERIOD) @(posedge clk);

        for (int i = 0; i < MISO_BITS; i++) begin
            spi_mosi <= 1'b0;
            spi_sclk <= 1'b1;
            repeat (SPI_HALF_PERIOD) @(posedge clk);
            shift = {shift[MISO_BITS-2:0], spi_miso};
            spi_sclk <= 1'b0;
            repeat (SPI_HALF_PERIOD) @(posedge clk);
        end

        spi_cs_n <= 1'b1;
        spi_mosi <= 1'b0;
        repeat (SPI_HALF_PERIOD * 2) @(posedge clk);
        frame = shift;
    endtask

    int tests_passed = 0;
    int tests_failed = 0;

    initial begin
        clk = 0;
        rst_n = 0;
        spi_sclk = 0;
        spi_mosi = 0;
        spi_cs_n = 1;
        pred_valid = 0;
        pred_stream = 112'hDEADBEEF0123456789ABCDEF;
        pred_timestamp = 48'h010203040506;

        repeat (20) @(posedge clk);
        rst_n = 1;
        repeat (10) @(posedge clk);

        $display("=== Test 1: Send 64-bit word via SPI ===");
        begin
            logic [63:0] rx;
            spi_transfer(64'h12345678_90ABCDEF, rx);
            if (rx == 64'h12345678_90ABCDEF) begin
                $display("PASS: Received correct data");
                tests_passed++;
            end else begin
                $display("FAIL: Expected %016h, got %016h", 64'h12345678_90ABCDEF, rx);
                tests_failed++;
            end
        end

        repeat (20) @(posedge clk);

        $display("\n=== Test 2: Set prediction, read MISO ===");
        pred_valid <= 1;
        @(posedge clk);
        pred_valid <= 0;
        repeat (10) @(posedge clk);

        begin
            logic [MISO_BITS-1:0] frame;
            spi_read_miso(frame);
            if (frame[167] == 1'b1 && frame[159:48] == 112'hDEADBEEF0123456789ABCDEF && frame[47:0] == 48'h010203040506) begin
                $display("PASS: MISO frame correct");
                tests_passed++;
            end else begin
                $display("FAIL: MISO frame mismatch");
                tests_failed++;
            end
        end

        $display("\n=== Test 3: Send another word ===");
        begin
            logic [63:0] rx;
            spi_transfer(64'hA5A5A5A5_5A5A5A5A, rx);
            if (rx == 64'hA5A5A5A5_5A5A5A5A) begin
                $display("PASS: Second word received correctly");
                tests_passed++;
            end else begin
                $display("FAIL: Expected %016h, got %016h", 64'hA5A5A5A5_5A5A5A5A, rx);
                tests_failed++;
            end
        end

        repeat (20) @(posedge clk);
        
        $display("\n═══════════════════════════════════════════");
        $display("RESULTS: passed=%0d failed=%0d", tests_passed, tests_failed);
        $display("═══════════════════════════════════════════");
        
        if (tests_failed > 0)
            $fatal(1, "Some tests failed");
        
        $display("All tests passed!");
        $finish;
    end

    initial begin
        #100_000_000;
        $display("TIMEOUT");
        $finish;
    end

endmodule