`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:56:36 PM
// Design Name: 
// Module Name: tag_block18b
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


module tag_block18b(
    input clk,
    input write,
    input [8:0]index,
    input [17:0]tag_i,
        output [17:0]tag_o,
    // both halves (index[8] = 0 / 1) before the index[8] select, so the D-cache
    // can compare each half and pick the match after the compare
    output [17:0]tag_lo_o,
    output [17:0]tag_hi_o
);

    DistributedRAM #(
        .DATA_WIDTH(18),
        .ADDR_WIDTH(8)
    ) tag_arr_lo (
        .a(index[7:0]),
        .d(tag_i),
        .clk(clk),
        .we(write & ~index[8]),
        .spo(tag_lo_o)
    );

    DistributedRAM #(
        .DATA_WIDTH(18),
        .ADDR_WIDTH(8)
    ) tag_arr_hi (
        .a(index[7:0]),
        .d(tag_i),
        .clk(clk),
        .we(write & index[8]),
        .spo(tag_hi_o)
    );

    assign tag_o = index[8] ? tag_hi_o : tag_lo_o;

    
endmodule
