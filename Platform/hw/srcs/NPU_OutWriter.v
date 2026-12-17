`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: NPU_OutWriter
// Description: Output path of the final project NPU: the int8 result stream
// of NPU_GemmCore (row m: 4 * NB groups of 4 columns, columns 16 * NB wide)
// goes to memory as C[m][0 .. N - 1] at c_addr + m * c_stride. Each row is
// one NPU_VectorWriter transfer of N bytes (any alignment); the groups past
// column N (padding) are dropped.
//
//   | State     | Work                                 | Event -> next           |
//   |-----------|--------------------------------------|-------------------------|
//   | OW_IDLE   | wait for a job                       | start -> OW_CMD         |
//   | OW_CMD    | writer command for row m             | taken -> OW_DATA        |
//   | OW_DATA   | groups 0 .. W - 1 to the writer      | last -> OW_DROP / OW_END|
//   |           | (W = ceil(N / 4), keep on the last)  |                         |
//   | OW_DROP   | drop groups W .. 4NB - 1             | last -> OW_END          |
//   | OW_END    | next row, or wait for the writes     | rows left -> OW_CMD;    |
//   |           |                                      | all answered -> done    |
//
// An illegal row range (the writer refuses the row without taking its
// data) makes the rest of the job drop its data: every later row goes
// through OW_CMD without a command and its groups are dropped in OW_DATA,
// so the result stream still drains and the job ends with error set.
//
// Rows follow each other without waiting for the write responses (the AXI
// master keeps a few bursts unanswered); the job ends when the last row's
// beats are out and the master has every response (wr_idle).
//
// Contract
//   1. Work: rows 1 .. 1024, N 1 .. 16 * NB.
//   2. Acceptance: start is a pulse while busy is low; it samples cfg_*.
//   3. Stability: valid-ready on the result stream and the writer ports.
//   4. Timing: one group per cycle at most; a row starts after the previous
//      row's last beat.
//   5. Done: done pulses after the last row's transfer and every write
//      response; error (sticky until the next start) reports a write
//      response error or an illegal range.
//   6. Reset: back to OW_IDLE.
//
// Author: final project NPU
// History: 2026-12-10  first version
//          2026-12-11  pipelined rows: end on the master's wr_idle
//          2026-12-18  an illegal range drops the rest of the job (it hung
//                      in OW_DATA)
//////////////////////////////////////////////////////////////////////////////////


module NPU_OutWriter #(
  parameter M_W  = 10,                          // rows width
  parameter NB_W = 8                            // N / 16 width
) (
  // Global
  input                 clk,                    // Rising-edge clock
  input                 rst_n,                  // Active-low reset

  // Job
  input                 start,                  // Pulse: write one result
  input      [31:0]     cfg_addr,               // C[0][0]
  input      [23:0]     cfg_stride,             // bytes between rows
  input      [M_W:0]    cfg_rows,               // M (1 .. 1024)
  input      [11:0]     cfg_n,                  // N bytes per row
  input      [NB_W-1:0] cfg_nb,                 // groups per row / 4
  output                busy,                   // a job runs
  output reg            done,                   // Pulse: last row written
  output reg            error,                  // sticky: a write failed

  // Result stream (NPU_GemmCore)
  input                 in_valid,
  output                in_ready,
  input      [31:0]     in_data,

  // NPU_VectorWriter
  output                wcmd_valid,
  input                 wcmd_ready,
  output     [31:0]     wcmd_addr,
  output     [31:0]     wcmd_count,
  output                wsrc_valid,
  input                 wsrc_ready,
  output     [31:0]     wsrc_data,
  output     [3:0]      wsrc_keep,
  input                 wdone,                  // writer: a transfer's beats are out
  input                 wdone_bad,              // with wdone: illegal range

  // AXI master write responses
  input                 wr_idle,                // every write burst answered
  input                 wr_rsp_valid,           // a burst response
  input                 wr_rsp_error            // with wr_rsp_valid: SLVERR / DECERR
);
  localparam [2:0] OW_IDLE = 3'd0,
                   OW_CMD  = 3'd1,
                   OW_DATA = 3'd2,
                   OW_DROP = 3'd3,
                   OW_END  = 3'd4;

  reg [2:0]            st_cs, st_ns;
  reg [31:0]           row_addr_r;
  reg [23:0]           stride_r;
  reg [M_W:0]          rows_left_r;             // rows after the current one
  reg [11:0]           n_r;
  reg [9:0]            groups_r;                // 4 * NB
  reg [9:0]            grp_r;                   // group of the row
  reg                  wpend_r;                 // writer transfers not yet done
  reg                  skip_r;                  // a row was illegal: drop the rest

  wire [9:0]           wgroups   = n_r[11:2] + {9'd0, (n_r[1:0] != 2'd0)};    // ceil(N / 4)
  wire                 last_wgrp = (grp_r == wgroups - 1'b1);
  wire                 last_grp  = (grp_r == groups_r - 1'b1);
  wire                 in_fire   = in_valid && in_ready;
  wire                 end_ok    = (rows_left_r == 0) && (!wpend_r || wdone) && wr_idle;

  assign busy       = (st_cs != OW_IDLE);
  assign wcmd_valid = (st_cs == OW_CMD) && !skip_r;
  assign wcmd_addr  = row_addr_r;
  assign wcmd_count = {20'd0, n_r};
  assign wsrc_valid = (st_cs == OW_DATA) && in_valid && !skip_r;
  assign wsrc_data  = in_data;
  assign wsrc_keep  = (last_wgrp && n_r[1:0] != 2'd0) ? ((4'd1 << n_r[1:0]) - 4'd1) : 4'hf;
  assign in_ready   = ((st_cs == OW_DATA) && (wsrc_ready || skip_r)) || (st_cs == OW_DROP);

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) st_cs <= OW_IDLE;
    else        st_cs <= st_ns;
  end

  always @(*) begin
    st_ns = st_cs;
    case (st_cs)
      OW_IDLE: if (start)                         st_ns = OW_CMD;
      OW_CMD:  if (wcmd_ready || skip_r)          st_ns = OW_DATA;
      OW_DATA: if (in_fire && last_wgrp)          st_ns = last_grp ? OW_END : OW_DROP;
      OW_DROP: if (in_fire && last_grp)           st_ns = OW_END;
      OW_END:  if (rows_left_r != 0)              st_ns = OW_CMD;
               else if (end_ok)                   st_ns = OW_IDLE;
      default:                                    st_ns = OW_IDLE;
    endcase
  end

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      row_addr_r  <= 32'd0;
      stride_r    <= 24'd0;
      rows_left_r <= {(M_W+1){1'b0}};
      n_r         <= 12'd0;
      groups_r    <= 10'd0;
      grp_r       <= 10'd0;
      wpend_r     <= 1'b0;
      skip_r      <= 1'b0;
      done        <= 1'b0;
      error       <= 1'b0;
    end
    else begin
      done <= 1'b0;
      if (st_cs == OW_IDLE && start) begin
        row_addr_r  <= cfg_addr;
        stride_r    <= cfg_stride;
        rows_left_r <= cfg_rows - 1'b1;
        n_r         <= cfg_n;
        groups_r    <= {cfg_nb, 2'b00};
        grp_r       <= 10'd0;
        error       <= 1'b0;
        skip_r      <= 1'b0;
      end
      if (wcmd_valid && wcmd_ready) wpend_r <= 1'b1;
      else if (wdone)               wpend_r <= 1'b0;
      if (wdone && wdone_bad) begin
        error  <= 1'b1;
        skip_r <= 1'b1;
      end
      if (wr_rsp_valid && wr_rsp_error)     error <= 1'b1;

      if (in_fire) grp_r <= last_grp ? 10'd0 : grp_r + 1'b1;
      if (st_cs == OW_END && rows_left_r != 0) begin
        rows_left_r <= rows_left_r - 1'b1;
        row_addr_r  <= row_addr_r + {8'd0, stride_r};
      end
      if (st_cs == OW_END && end_ok) done <= 1'b1;
    end
  end
endmodule
