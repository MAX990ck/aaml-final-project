`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 2026/01/06 15:15:13
// Design Name: 
// Module Name: SDPBRAMD
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////


module SDPBRAMD #(
    parameter ADDR_WIDTH = 9,
    // WR_DELAY = 1: the write (we / waddr / din) is registered and done one
    // cycle later. A read of that word in the cycle of the delayed write
    // gets it through the bypass below (the same path as a same-cycle write
    // without the delay), and later reads find it in the RAM, so reads see
    // the same data as with WR_DELAY = 0; the write enables leave the
    // request's own cycle.
    parameter WR_DELAY = 0
)(
    input wire clk,
    input wire [3:0] we,
    input wire [ADDR_WIDTH-1:0] waddr,
    input wire [31:0] din,
    input wire [ADDR_WIDTH-1:0] raddr,
    output reg [31:0] dout
);

    localparam DEPTH = 1 << ADDR_WIDTH;

    (* ram_style = "block" *)
    reg [31:0] ram [0:DEPTH-1];

    integer i;
    initial begin
        for (i = 0; i < DEPTH; i = i + 1) begin
            ram[i] = 0;
        end
    end

    // write port: the request itself, or the request one cycle later
    wire [3:0]            w_we;
    wire [ADDR_WIDTH-1:0] w_addr;
    wire [31:0]           w_din;
    generate
        if (WR_DELAY) begin : g_wd
            reg [3:0]            we_d = 4'b0000;
            reg [ADDR_WIDTH-1:0] waddr_d = 0;
            reg [31:0]           din_d = 32'd0;
            always @(posedge clk) begin
                we_d    <= we;
                waddr_d <= waddr;
                din_d   <= din;
            end
            assign w_we = we_d;  assign w_addr = waddr_d;  assign w_din = din_d;
        end else begin : g_wn
            assign w_we = we;    assign w_addr = waddr;    assign w_din = din;
        end
    endgenerate

    reg [31:0] ram_dout;
    always @(posedge clk) begin
        if (w_we[0]) ram[w_addr][7:0]   <= w_din[7:0];
        if (w_we[1]) ram[w_addr][15:8]  <= w_din[15:8];
        if (w_we[2]) ram[w_addr][23:16] <= w_din[23:16];
        if (w_we[3]) ram[w_addr][31:24] <= w_din[31:24];

        ram_dout <= ram[raddr]; 
    end

    reg [3:0] bypass_we;
    reg [31:0] bypass_din;

    always @(posedge clk) begin
        if (w_addr == raddr) begin
            bypass_we <= w_we;
            bypass_din <= w_din;
        end else begin
            bypass_we <= 4'b0000;
        end
    end

    always @(*) begin
        dout[7:0]   = bypass_we[0] ? bypass_din[7:0]   : ram_dout[7:0];
        dout[15:8]  = bypass_we[1] ? bypass_din[15:8]  : ram_dout[15:8];
        dout[23:16] = bypass_we[2] ? bypass_din[23:16] : ram_dout[23:16];
        dout[31:24] = bypass_we[3] ? bypass_din[31:24] : ram_dout[31:24];
    end

endmodule