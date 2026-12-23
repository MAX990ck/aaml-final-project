`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: NPU_JobDecode
// Description: What the job in c_* (NPU.v) asks for, from the command and
// the settings registers, all combinational: the read DMA's range (rows,
// padded rows, row length, 4-byte groups per row, stride) and the loader
// mode; whether it is refused (prep_bad); the resources it needs and those
// of a drain behind at its hand-over (the resource table, NPU_Scoreboard).
// The job's kind comes one-hot from NPU.v (is_*), which owns the opcodes.
//
// Resources (RS_*): units (exclusive): the reader / loader, GemmCore
// compute, EwCore, OutWriter, the second row writer (u_ow2), the A writer;
// state: the A buffer words (one bit: an async LOAD_A writes them; a job
// with rs2[2] "beside" promises other words), B bank b, CT slot s, C half
// h, Q half h, R bank r (both for M > 512), lane table set t.
//
// Contract
//   1. The outputs follow the inputs within the cycle (no registers).
//   2. At most one is_* is set; none: no resources, the shape checks alone.
//
// Author: final project NPU
// History: 2026-12-18  from NPU.v
//////////////////////////////////////////////////////////////////////////////////


module NPU_JobDecode (
  // the job's kind
  input             is_ld_a,
  input             is_ld_b,
  input             is_ld_q,
  input             is_run,
  input             is_ew,
  input             is_ctl,                     // SYNC or a cache command (no shape)
  input      [31:0] c_rs2,
  // settings
  input      [9:0]  m_r,
  input      [11:0] k_r,
  input      [11:0] n_r,
  input      [7:0]  kb_r,
  input      [7:0]  nb_r,
  input      [23:0] ld_stride_r,
  input      [23:0] c_stride_r,
  input      [9:0]  ew_rows_r,
  input      [11:0] ew_cols_r,
  input      [7:0]  ew_cb_r,
  input      [2:0]  ew_mode_r,
  input             shape_ok_r,
  input             half_ok_r,
  input             q_ok_r,
  input             ew_ok_r,
  // the drain at the hand-over: its C / Q half, CT slot, R bank
  input             hd_half,
  input             hd_cthi,
  input             hd_bank,
  input             hd_rbank,
  // the read DMA's range, the loader mode
  output reg [1:0]  j_mode,
  output reg [11:0] j_rows,
  output reg [11:0] j_rows_pad,
  output reg [11:0] j_len,
  output reg [9:0]  j_groups,
  output reg [23:0] j_stride,
  // EW_RUN output row: bytes, A words
  output     [11:0] ew_n,
  output     [7:0]  ew_nb,
  output            run_db_now,                 // a RUN with drain behind (D2)
  output            prep_bad,
  output reg [20:0] j_ex,                       // the job in S_PREP
  output reg [20:0] j_rd,
  output reg [20:0] j_wr,
  output reg [20:0] bg_ex,                      // the drain behind, at its hand-over
  output reg [20:0] bg_rd
);
  localparam [1:0] LD_A = 2'd0, LD_NXK = 2'd1, LD_KXN = 2'd2, LD_Q = 2'd3;   // NPU_TileLoader modes
  localparam integer RS_LDR = 0, RS_CORE = 1, RS_EWC = 2, RS_WR = 3, RS_A = 4,
                     RS_BB = 5, RS_CT = 7, RS_CH = 11, RS_QH = 13, RS_RB = 15,
                     RS_TS = 17, RS_WR2 = 19, RS_TOA = 20, RS_N = 21;

  // ---------------- the read range ----------------
  // EW_RUN output row: C bytes, or the RSUM / STAT record (4 / 8 bytes)
  assign ew_n  = (ew_mode_r == 3'd2) ? 12'd4 :
                 (ew_mode_r == 3'd3) ? 12'd8 :
                 (ew_cols_r == 12'd0) ? 12'd2048 : ew_cols_r;
  assign ew_nb = (ew_mode_r == 3'd2 || ew_mode_r == 3'd3) ? 8'd1 : ew_cb_r;

  always @(*) begin
    j_mode     = LD_A;
    j_rows     = {2'b0, m_r};
    j_rows_pad = {2'b0, m_r};
    j_len      = k_r;
    j_groups   = {kb_r, 2'b00};
    j_stride   = ld_stride_r;
    if (is_ld_b) begin
      if (c_rs2[1]) begin                       // K rows of N
        j_mode     = LD_KXN;
        j_rows     = k_r;
        j_rows_pad = {kb_r, 4'b0000};
        j_len      = n_r;
        j_groups   = {nb_r, 2'b00};
      end
      else begin                                // N rows of K
        j_mode     = LD_NXK;
        j_rows     = n_r;
        j_rows_pad = {nb_r, 4'b0000};
        j_len      = k_r;
        j_groups   = {kb_r, 2'b00};
      end
    end
    else if (is_ld_q) begin
      j_mode     = LD_Q;
      j_rows     = n_r;
      j_rows_pad = n_r;
      j_len      = 12'd4;                       // one int32 bias per channel
      j_groups   = 10'd1;
      j_stride   = 24'd0;
    end
    else if (is_run) begin                      // the C range: M rows of N
      j_rows   = {2'b0, m_r};
      j_len    = n_r;
      j_stride = (c_stride_r == 24'd0) ? {12'd0, n_r} : c_stride_r;
    end
    else if (is_ew) begin                       // the out range: R rows of ew_n bytes
      j_rows   = {2'b0, ew_rows_r};
      j_len    = ew_n;
      j_stride = (c_stride_r == 24'd0) ? {12'd0, ew_n} : c_stride_r;
    end
  end

  // ---------------- refused jobs ----------------
  // a RUN with drain behind needs the shape to fit half a C (M * NB <= 1024)
  // and half a Q (NB <= 64). Without rs2[1] it is the last K tile of a K
  // split: its C half holds the sums of the tiles before
  assign run_db_now = is_run && c_rs2[4] && c_rs2[2];
  // R bank 1 (LOAD_A rs2[3], RUN rs2[8]) holds rows 512.. of bank 0: M <= 512
  wire rbank_bad = (m_r > 10'd512) &&
                   ((is_ld_a && !c_rs2[1] && c_rs2[3]) || (is_run && c_rs2[8]));
  // the same for an EW_RUN's row terms (to A, rs2[7]; R bank rs2[8]) of its rows
  wire ew_rbank_bad = (ew_rows_r > 10'd512) && c_rs2[3] && c_rs2[7] && c_rs2[8];
  wire run_toa_bad = is_run && c_rs2[10] && (c_rs2[4] || !c_rs2[2]);
  // rs2[11]: one C half (rs2[5]) without drain behind or C to A, the shape
  // fitting half a C
  wire run_hs     = is_run && c_rs2[11];
  wire run_hs_bad = run_hs && (c_rs2[4] || c_rs2[10] || !half_ok_r);
  // per-channel quantization is gone: LOAD_Q records, or a drain after a
  // SET_QUANT without rs2[0]
  wire q_bad = (is_ld_q && !c_rs2[1]) || (is_run && c_rs2[2] && !q_ok_r);
  // Q half h holds channels 1024 h ..: half 1 takes N <= 1024 (LOAD_Q, and a
  // drain that reads it); with N > 1024 half 0 spans both halves
  wire q_big     = (n_r > 12'd1024);
  wire qhalf_bad = q_big && ((is_ld_q && c_rs2[3]) || (is_run && c_rs2[2] && c_rs2[5]));
  assign prep_bad = is_ew ? (!ew_ok_r || ew_rbank_bad) : run_toa_bad || run_hs_bad || q_bad || qhalf_bad ||
                    ((!is_ctl && !shape_ok_r) || (run_db_now && !half_ok_r) || rbank_bad);

  // ---------------- resources ----------------
  wire m_big = (m_r > 10'd512);                 // R rows in both banks

  always @(*) begin
    j_ex = {RS_N{1'b0}};
    j_rd = {RS_N{1'b0}};
    j_wr = {RS_N{1'b0}};
    if (is_ld_a) begin
      j_ex[RS_LDR] = 1'b1;
      if (c_rs2[1]) begin                       // the EW table
        j_wr[RS_TS + c_rs2[4]] = 1'b1;
      end
      else begin
        if (!c_rs2[5]) j_wr[RS_A] = 1'b1;       // rs2[5]: other words than the jobs beside
        j_wr[RS_RB + c_rs2[3]] = 1'b1;
        if (m_big) j_wr[RS_RB + 1] = 1'b1;
      end
    end
    if (is_ld_b) begin
      j_ex[RS_LDR]                       = 1'b1;
      j_wr[RS_BB + c_rs2[3]]             = 1'b1;
      j_wr[RS_CT + {c_rs2[4], c_rs2[3]}] = 1'b1;
    end
    if (is_ld_q) begin
      j_ex[RS_LDR]           = 1'b1;
      j_wr[RS_QH + c_rs2[3]] = 1'b1;
      if (q_big) j_wr[RS_QH + 1] = 1'b1;
    end
    if (is_run) begin
      j_ex[RS_CORE]          = 1'b1;
      j_rd[RS_A]             = 1'b1;
      j_rd[RS_BB + c_rs2[3]] = 1'b1;
      if (run_db_now || run_hs) j_wr[RS_CH + c_rs2[5]] = 1'b1;
      else            j_wr[RS_CH +: 2]       = 2'b11;
      if (c_rs2[10]) begin                      // C rows to A: the A writer
        j_ex[RS_TOA] = 1'b1;
        j_wr[RS_A]   = 1'b1;
      end
      if (c_rs2[2]) begin                       // its drain reads Q, CT, R
        j_rd[RS_QH + c_rs2[5]]             = 1'b1;
        if (q_big) j_rd[RS_QH + 1]         = 1'b1;
        j_rd[RS_CT + {c_rs2[6], c_rs2[3]}] = 1'b1;
        j_rd[RS_RB + c_rs2[8]]             = 1'b1;
        if (m_big) j_rd[RS_RB + 1]         = 1'b1;
        if (!run_db_now && !c_rs2[10]) j_ex[RS_WR] = 1'b1;   // behind: taken at the hand-over
      end
    end
    if (is_ew) begin
      j_ex[RS_EWC] = 1'b1;
      if (!c_rs2[2]) begin                      // not beside: all of A
        j_rd[RS_A] = 1'b1;
        if (c_rs2[3]) j_wr[RS_A] = 1'b1;
      end
      j_rd[RS_TS + c_rs2[5]] = 1'b1;
      if (!c_rs2[3]) j_ex[RS_WR2] = 1'b1;       // its own row writer (u_ow2)
      else           j_ex[RS_TOA] = 1'b1;       // the A writer
      if (c_rs2[3] && c_rs2[7]) begin           // row terms
        j_wr[RS_RB + c_rs2[8]] = 1'b1;
        if (ew_rows_r > 10'd512) j_wr[RS_RB + 1] = 1'b1;
      end
    end
    // the drain behind: the writer; reads its C half, Q half, CT slot and
    // R bank
    bg_ex = {RS_N{1'b0}};
    bg_rd = {RS_N{1'b0}};
    bg_ex[RS_WR]                    = 1'b1;
    bg_rd[RS_CH + hd_half]          = 1'b1;
    bg_rd[RS_QH + hd_half]          = 1'b1;
    bg_rd[RS_CT + {hd_cthi, hd_bank}] = 1'b1;
    bg_rd[RS_RB + hd_rbank]         = 1'b1;
  end
endmodule
