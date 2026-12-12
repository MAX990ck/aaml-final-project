`timescale 1ns / 1ps
// IterDivider against the RV32M definition: edge cases, random operands of
// mixed magnitudes, a restart while busy; latency checked.
//   iverilog -g2012 -o tb_iterdiv.vvp tb_iterdiv.v ../srcs/sources_1/imports/IterDivider.v && vvp tb_iterdiv.vvp
module tb_iterdiv;
    reg         clk = 0, rst_n = 0, start = 0;
    reg  [2:0]  ctrl = 0;
    reg  [31:0] a = 0, b = 0;
    wire [31:0] out;
    wire        done;
    integer     errors = 0, n = 0, lat_bad = 0;
    integer     lat;

    always #5 clk = ~clk;

    IterDivider dut (
        .clk(clk), .rst_n(rst_n), .start(start), .MUL_DIV_ctrl(ctrl),
        .remainder(a), .divisor(b), .DIV_out(out), .DIV_done(done)
    );

    localparam integer LAT = 19;

    function [31:0] ref_div;
        input [31:0] x, y;
        input [1:0] op;   // [1] rem, [0] unsigned
        reg signed [31:0] sx, sy, sq, sr;
        begin
            // signed results apart: a ?: with an unsigned arm makes the
            // whole expression unsigned
            sx = x; sy = y;
            sq = 0; sr = 0;
            if (y != 0 && !(x == 32'h80000000 && y == 32'hffffffff)) begin
                sq = sx / sy;
                sr = sx % sy;
            end
            case (op)
                2'b00: ref_div = (y == 0) ? 32'hffffffff :
                                 (x == 32'h80000000 && y == 32'hffffffff) ? 32'h80000000 : sq;
                2'b01: ref_div = (y == 0) ? 32'hffffffff : x / y;
                2'b10: ref_div = (y == 0) ? x :
                                 (x == 32'h80000000 && y == 32'hffffffff) ? 32'd0 : sr;
                default: ref_div = (y == 0) ? x : x % y;
            endcase
        end
    endfunction

    task run;
        input [31:0] x, y;
        input [1:0] op;
        reg [31:0] exp;
        begin
            @(negedge clk);
            a = x; b = y; ctrl = {1'b1, op}; start = 1;
            @(negedge clk);
            start = 0; a = 32'hdeadbeef; b = 32'h12345678; ctrl = 3'b100;
            lat = 1;
            while (!done) begin @(negedge clk); lat = lat + 1; end
            exp = ref_div(x, y, op);
            n = n + 1;
            if (lat != LAT) lat_bad = lat_bad + 1;
            if (out !== exp) begin
                errors = errors + 1;
                if (errors < 10)
                    $display("ERR op %0d a %h b %h: got %h exp %h", op, x, y, out, exp);
            end
            // held after done
            @(negedge clk);
            if (out !== exp) begin errors = errors + 1; $display("ERR not held"); end
        end
    endtask

    function [31:0] rnd;
        input integer kind;
        reg [31:0] r;
        begin
            r = $random;
            case (kind % 4)
                0: rnd = r;
                1: rnd = r >> (r[4:0]);                  // small
                2: rnd = r[31] ? -(r >> (r[9:5])) : (r >> (r[9:5]));
                default: rnd = {32{r[0]}} ^ (r & 32'h0000_00ff);
            endcase
        end
    endfunction

    integer i, op;
    reg [31:0] edges [0:9];
    integer ia, ib;
    initial begin
        edges[0] = 0; edges[1] = 1; edges[2] = 32'hffffffff; edges[3] = 32'h80000000;
        edges[4] = 32'h7fffffff; edges[5] = 2; edges[6] = 32'hfffffffe; edges[7] = 7;
        edges[8] = 32'h80000001; edges[9] = 32'h00010000;
        repeat (3) @(negedge clk);
        rst_n = 1;
        for (op = 0; op < 4; op = op + 1)
            for (ia = 0; ia < 10; ia = ia + 1)
                for (ib = 0; ib < 10; ib = ib + 1)
                    run(edges[ia], edges[ib], op);
        for (i = 0; i < 200000; i = i + 1)
            run(rnd(i), rnd(i / 4), i % 4);
        // restart while busy: the first gives no done, the second is right
        @(negedge clk);
        a = 100; b = 7; ctrl = 3'b100; start = 1;
        @(negedge clk); start = 0;
        repeat (5) begin
            @(negedge clk);
            if (done) begin errors = errors + 1; $display("ERR early done"); end
        end
        a = 32'hfffffff9; b = 3; ctrl = 3'b110; start = 1;   // -7 rem 3 = -1
        @(negedge clk); start = 0; lat = 1;
        while (!done) begin @(negedge clk); lat = lat + 1; end
        if (out !== 32'hffffffff || lat != LAT) begin
            errors = errors + 1; $display("ERR restart: %h lat %0d", out, lat);
        end
        @(negedge clk);
        if (done) begin errors = errors + 1; $display("ERR second done"); end
        $display("tb_iterdiv: %0d divisions, latency %0d, latency mismatches %0d, errors %0d -> %s",
                 n, LAT, lat_bad, errors, (errors == 0 && lat_bad == 0) ? "PASS" : "FAIL");
        $finish;
    end
endmodule
