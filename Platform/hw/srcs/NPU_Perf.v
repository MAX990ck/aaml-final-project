`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: NPU_Perf
// Description: The NPU's 16 performance counters (PERF, NPU.v "Performance
// counters"): counter i counts the cycles with inc[i], 32 bits, wraps;
// clear sets all to 0 (it wins over inc); value is counter sel.
//
// Contract
//   1. They only observe; nothing in the NPU reads them but PERF.
//   2. Reset: all 0.
//
// Author: final project NPU
// History: 2026-12-18  from NPU.v
//////////////////////////////////////////////////////////////////////////////////


module NPU_Perf (
  input             clk,
  input             rst_n,
  input      [15:0] inc,
  input             clear,
  input      [3:0]  sel,
  output     [31:0] value
);
  reg  [31:0] pc_r [0:15];

  genvar gi;
  generate
    for (gi = 0; gi < 16; gi = gi + 1) begin : g_pc
      always @(posedge clk or negedge rst_n) begin
        if (!rst_n)       pc_r[gi] <= 32'd0;
        else if (clear)   pc_r[gi] <= 32'd0;
        else if (inc[gi]) pc_r[gi] <= pc_r[gi] + 32'd1;
      end
    end
  endgenerate

  assign value = pc_r[sel];
endmodule
