`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 2026/01/06 02:35:23
// Design Name: 
// Module Name: DistributedRAM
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

module DistributedRAM #(
    parameter DATA_WIDTH = 1,
    parameter ADDR_WIDTH = 8,
    // WR_DELAY = 1: the write is registered and lands one cycle later; a read
    // of the pending address in that cycle returns the pending data, so reads
    // see exactly what they would with WR_DELAY = 0. It takes the logic in
    // front of we/a/d off the RAM's write-enable timing.
    parameter WR_DELAY   = 0
)(
    input  wire                    clk,
    input  wire                    we,
    input  wire [ADDR_WIDTH-1:0]   a,
    input  wire [DATA_WIDTH-1:0]   d,
    output wire [DATA_WIDTH-1:0]   spo
);

    localparam DEPTH = 1 << ADDR_WIDTH;

    (* ram_style = "distributed" *)
    reg [DATA_WIDTH-1:0] ram [0:DEPTH-1];

    integer i;
    initial begin
        for (i = 0; i < DEPTH; i = i + 1) begin
            ram[i] = 0;
        end
    end

    generate if (WR_DELAY) begin : g_wd
        reg                  we_d = 1'b0;
        reg [ADDR_WIDTH-1:0] a_d  = {ADDR_WIDTH{1'b0}};
        reg [DATA_WIDTH-1:0] d_d  = {DATA_WIDTH{1'b0}};
        always @(posedge clk) begin
            we_d <= we;
            a_d  <= a;
            d_d  <= d;
            if (we_d) ram[a_d] <= d_d;
        end
        assign spo = (we_d && a_d == a) ? d_d : ram[a];
    end else begin : g_nd
        always @(posedge clk) begin
            if (we) begin
                ram[a] <= d;
            end
        end
        assign spo = ram[a];
    end endgenerate

endmodule
