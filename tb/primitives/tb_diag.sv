`timescale 1ns / 1ps
module tb_diag;
    reg clk = 0;
    always #5 clk = ~clk;

    reg rst_n, clr, en;
    reg signed [7:0] a, b;
    wire signed [19:0] acc_out;

    mac_int8 #(.ACC_WIDTH(20)) dut (
        .clk(clk), .rst_n(rst_n), .clr(clr), .en(en),
        .a(a), .b(b), .acc_out(acc_out)
    );

    initial begin
        rst_n=0; clr=0; en=0; a=0; b=0;
        repeat(3) @(posedge clk);
        rst_n = 1;

        @(posedge clk);
        $display("T=%0t after-rst posedge: acc=%0d rst_n=%b en=%b", $time, acc_out, rst_n, en);
        #1;
        $display("T=%0t after-rst +1ps: acc=%0d", $time, acc_out);

        // Set inputs at negedge (safe setup time)
        @(negedge clk);
        a = 10; b = 20; en = 1;
        $display("T=%0t negedge set a=10 b=20 en=1", $time);

        @(posedge clk);
        $display("T=%0t posedge (mac should latch): acc=%0d", $time, acc_out);
        #1;
        $display("T=%0t +1ps: acc=%0d", $time, acc_out);

        @(negedge clk);
        en = 0;
        $display("T=%0t negedge set en=0: acc=%0d", $time, acc_out);

        @(posedge clk);
        $display("T=%0t posedge (idle): acc=%0d", $time, acc_out);
        #1;
        $display("T=%0t +1ps: acc=%0d", $time, acc_out);

        if (acc_out == 200)
            $display("PASS: acc = 200");
        else
            $display("FAIL: acc = %0d (expected 200)", acc_out);

        $finish;
    end
endmodule
