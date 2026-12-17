`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: NPU_ToAAddr
// Description: The A buffer address of the output rows written to A (an
// EW_RUN's with rs2[3], a RUN's C rows with rs2[10]). A job writes R rows of
// len 4-byte groups, in order; row m starts at group 4 * (base + m * step)
// (base, step in A words). we writes one group, we2 (with we, at an even
// group of a row of even length) two; addr_r is the next group, cnt_r its
// column within the row.
//
// Contract
//   1. start (one cycle) loads base / step / len; a write in the same cycle
//      still moves addr_r / cnt_r (and row_r at a row's end) on from the
//      old values, as before the split.
//   2. A pair (we2) never crosses a row's end.
//   3. Reset: all 0.
//
// Author: final project NPU
// History: 2026-12-18  from NPU.v
//////////////////////////////////////////////////////////////////////////////////


module NPU_ToAAddr (
  input             clk,
  input             rst_n,
  input             start,
  input      [12:0] cfg_base,                   // first A word
  input      [12:0] cfg_step,                   // A words per row
  input      [7:0]  cfg_nb,                     // A words written per row
  input             we,
  input             we2,
  output reg [14:0] addr_r,                     // next 4-byte group
  output reg [9:0]  cnt_r,                      // groups written in the row
  output reg [9:0]  len_r                       // groups per row
);
  reg  [14:0] row_r;                            // first group of the row
  reg  [12:0] step_r;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      addr_r <= 15'd0;
      row_r  <= 15'd0;
      cnt_r  <= 10'd0;
      step_r <= 13'd0;
      len_r  <= 10'd0;
    end
    else begin
      if (start) begin
        addr_r <= {cfg_base, 2'b00};
        row_r  <= {cfg_base, 2'b00};
        cnt_r  <= 10'd0;
        step_r <= cfg_step;
        len_r  <= {cfg_nb, 2'b00};
      end
      if (we2) begin                            // even position, even row length
        if (cnt_r + 10'd2 == len_r) begin
          row_r  <= row_r + {step_r, 2'b00};
          addr_r <= row_r + {step_r, 2'b00};
          cnt_r  <= 10'd0;
        end
        else begin
          addr_r <= addr_r + 15'd2;
          cnt_r  <= cnt_r + 10'd2;
        end
      end
      else if (we) begin
        if (cnt_r + 10'd1 == len_r) begin
          row_r  <= row_r + {step_r, 2'b00};
          addr_r <= row_r + {step_r, 2'b00};
          cnt_r  <= 10'd0;
        end
        else begin
          addr_r <= addr_r + 15'd1;
          cnt_r  <= cnt_r + 10'd1;
        end
      end
    end
  end
endmodule
