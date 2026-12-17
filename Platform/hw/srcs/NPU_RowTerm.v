`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: NPU_RowTerm
// Description: The row terms of an EW_RUN to A (NPU.v EW_RUN rs2[7] / rs2[9]):
// as its output rows are written to the A buffer, each row's sum of its C
// bytes (int8), times ob (the A-side row term, as the loader makes it), to R
// row m (r_*; the caller adds the bank); with rs2[9] the sum itself to the EW
// core's row-sum RAM (rs_*). Three stages: the written bytes and their column
// mask, the masked sum into the row's total, times ob; then the R write,
// which waits while the loader writes R (ld_r_we).
//
// Contract
//   1. start (S_EXEC of the EW_RUN) takes ob and C, and the row counter
//      from 0; the flags rt_en / rs_en / toa stay for the job.
//   2. A row's write is out before the next row ends: rows of >= 64 bytes
//      (the driver's: 125).
//   3. busy while the stages hold a row: the next EW_RUN waits for it.
//   4. Reset: all 0.
//
// Author: final project NPU
// History: 2026-12-18  from NPU.v
//////////////////////////////////////////////////////////////////////////////////


module NPU_RowTerm (
  input                    clk,
  input                    rst_n,
  input                    start,
  input  signed [9:0]      cfg_ob,
  input         [11:0]     cfg_cols,           // C (0: 2048)
  input                    rt_en,              // rs2[7]: row terms to R
  input                    rs_en,              // rs2[9]: row sums to the row-sum RAM
  input                    toa,                // the EW_RUN's output goes to A
  input                    we,                 // A writes (NPU_ToAAddr)
  input                    we2,
  input         [9:0]      cnt,
  input         [9:0]      len,
  input         [31:0]     data,
  input         [31:0]     data2,
  input                    ld_r_we,            // the loader writes R now
  output                   busy,
  output                   r_we,
  output reg    [9:0]      r_row,
  output signed [31:0]     r_wdata,
  output reg               rs_we,
  output reg    [9:0]      rs_addr,
  output reg    [19:0]     rs_data
);
  reg  signed [19:0] acc_r, psum_r;
  reg  signed [31:0] prod_r;
  reg  [9:0]   row_r;
  reg  signed [9:0] ob_r;                      // ob at the job's start (SET_ZP may change meanwhile)
  reg          pend_r, ps_r;                   // a product to write / a sum to multiply
  reg  [63:0]  b1_r;                           // stage 1: the bytes written this cycle
  reg  [7:0]   m1_r;                           //          their mask (column < C)
  reg          v1_r, e1_r;                     //          valid, the row's last write
  reg  [12:0]  cols_r;                         // C at the job's start (a SET_EWSHAPE beside a
                                               //   background EW_RUN changes it)
  wire         on   = (rt_en || rs_en) && toa && we;
  // the stages still at work (the next EW_RUN's flags and row count would
  // change under them)
  assign busy = v1_r || ps_r || rs_we;
  wire [12:0]  pos  = {1'b0, cnt, 2'b00};      // first column of this group
  // columns left from this group (0 past the row's end: its padding words)
  wire [12:0]  rem  = (pos < cols_r) ? cols_r - pos : 13'd0;
  wire         rend = we2 ? (cnt + 10'd2 == len) : (cnt + 10'd1 == len);
  // stage 2: the masked sum of the 8 bytes (a tree)
  wire signed [8:0]  s0 = (m1_r[0] ? $signed(b1_r[ 7: 0]) : 9'sd0) + (m1_r[1] ? $signed(b1_r[15: 8]) : 9'sd0);
  wire signed [8:0]  s1 = (m1_r[2] ? $signed(b1_r[23:16]) : 9'sd0) + (m1_r[3] ? $signed(b1_r[31:24]) : 9'sd0);
  wire signed [8:0]  s2 = (m1_r[4] ? $signed(b1_r[39:32]) : 9'sd0) + (m1_r[5] ? $signed(b1_r[47:40]) : 9'sd0);
  wire signed [8:0]  s3 = (m1_r[6] ? $signed(b1_r[55:48]) : 9'sd0) + (m1_r[7] ? $signed(b1_r[63:56]) : 9'sd0);
  wire signed [10:0] add = (s0 + s1) + (s2 + s3);
  assign r_we    = pend_r && !ld_r_we;         // the loader's R writes go first
  assign r_wdata = prod_r;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      rs_we   <= 1'b0;
      rs_addr <= 10'd0;
      rs_data <= 20'sd0;
      acc_r   <= 20'sd0;
      psum_r  <= 20'sd0;
      row_r   <= 10'd0;
      r_row   <= 10'd0;
      pend_r  <= 1'b0;
      ob_r    <= 10'sd0;
      cols_r  <= 13'd0;
      prod_r  <= 32'sd0;
      ps_r    <= 1'b0;
      b1_r    <= 64'd0;
      m1_r    <= 8'd0;
      v1_r    <= 1'b0;
      e1_r    <= 1'b0;
    end
    else begin
      if (start) begin
        row_r  <= 10'd0;
        acc_r  <= 20'sd0;
        ob_r   <= cfg_ob;
        cols_r <= (cfg_cols == 12'd0) ? 13'd2048 : {1'b0, cfg_cols};
      end
      // stage 1
      v1_r <= on;
      e1_r <= on && rend;
      if (on) begin
        b1_r <= {we2 ? data2 : 32'd0, data};
        m1_r <= {{4{we2}} & {rem > 13'd7, rem > 13'd6, rem > 13'd5, rem > 13'd4},
                 rem > 13'd3, rem > 13'd2, rem > 13'd1, rem > 13'd0};
      end
      // stage 2: into the row's total
      ps_r <= v1_r && e1_r;
      if (v1_r) begin
        if (e1_r) begin
          psum_r <= acc_r + add;
          acc_r  <= 20'sd0;
        end
        else begin
          acc_r  <= acc_r + add;
        end
      end
      // stage 3: times ob, then the R write of row r_row
      rs_we <= ps_r && rs_en;                  // the row's sum, as it is
      if (ps_r) begin
        prod_r  <= ob_r * psum_r;
        r_row   <= row_r;
        row_r   <= row_r + 10'd1;
        pend_r  <= rt_en;                      // R write only for row terms (rs2[7])
        rs_addr <= row_r;
        rs_data <= psum_r;
      end
      else if (r_we) begin
        pend_r <= 1'b0;
      end
    end
  end
endmodule
