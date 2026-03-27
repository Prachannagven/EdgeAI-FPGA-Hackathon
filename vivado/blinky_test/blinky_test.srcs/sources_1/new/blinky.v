// jc1_blinky.v
// Blinks a single JC1 pin at ~1Hz (100MHz sys clock)

module jc1_blinky (
    input  [7:0] switch,
    output [7:0] led
);

    assign led = switch;


endmodule