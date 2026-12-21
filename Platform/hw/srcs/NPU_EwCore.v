`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: NPU_EwCore
// Description: Elementwise / row engine of the final project NPU. Works on an
// R x C int8 tile whose operands sit in the A buffer (LOAD_A), read through
// GemmCore's A read port while the GEMM path is idle; results stream to
// NPU_OutWriter like GemmCore's. Modes (cfg_mode; 0 is not a mode, the
// NPU refuses it):
//   COPY  out[m][c] = x (RESHAPE / TRANSPOSE through the operand addressing)
//   RSUM  out[m]    = sum_c x[m][c] as int32 (MEAN; the driver divides);
//         with cfg_thr out[m] = (count of t[j] <= sum) - 128 in byte 0, t the
//         ARITH thresholds (the row sum goes through lane 0's search); with
//         cfg_thr and cfg_frs the sums come from the row-sum RAM (rs_*: the
//         sums of an earlier job's rows, made by the writer of an EW_RUN to
//         A) instead of the A buffer: no A reads, one row per ~10 cycles
//   STAT  out[m]    = {sum_c acc[mx - x], mx}, mx = max_c x[m][c]: the first
//         half of the int8 softmax (acc = table words 256..511); besides, the
//         row's {scale, shift} = GetReciprocal of the sum (NPU_SmRecip) and
//         mx go to the row parameters (row m of the job)
//   OUT   out[m][c] = clamp(RDivByPOT(SRDHM(scale, exp0[mx - x]), shift)
//         - 128), with {scale, shift, mx} = bytes 0..3 / 4 / 5 of the Y word
//         of row m, or row m of the row parameters (cfg_y_prm) (exp0 = table
//         words 0..255): the second half of softmax
//   ARITH (modes 5 ADD, 6 MUL, 7 SQD) out[m][c] = g(v), with
//           v = H0[x] + H1[y]        (5: ADD / SUB)
//           v = H0[x] * H1[y]        (6: MUL; H0, H1 within 18 bits)
//           v = (H0[x] - H1[y])^2    (7: SQUARED_DIFFERENCE; difference
//                                     within 18 bits)
//         and g(v) = (number of thresholds t[j] <= v) - 128, t[0..254]
//         non-decreasing: a monotone requantization as a sorted table. H0,
//         H1 (int32, 256 each) and t come from the table writes of words
//         0..255, 256..511 and 512..766 (LOAD_A to the table, 768 words);
//         the driver derives them from the op's 256 x 256 table and checks
//         every pair (sw/project/elementwise_lut.cc). 8 elements / cycle.
// STAT / OUT are tflite::reference_ops::Softmax (int8) step for step (see
// sw/project/softmax_lut_core.h); the reciprocal of each row sum is done
// here (NPU_SmRecip, 31 cycles, beside the next row) or by the CPU between
// the two jobs (OUT from the Y word). The row parameters hold 2^M_W rows
// and stay until the next STAT job.
//
//   A buffer --(X word, Y word per 16-column group)--> group slot
//     COPY: the X word, 4 bytes / cycle;  RSUM / STAT pass 0: 16 bytes / cycle
//     ARITH: 8 lanes (NPU_EwLane), H0 / H1 (block RAM) --> combine -->
//            8-level threshold search (one level per stage) --> 8 bytes / cycle
//     STAT pass 1 / OUT: lanes 0..3, H1 = acc / H0 = exp0 at mx - x
//            --> STAT: row sum; OUT: SRDHM / RDivByPOT --> 4 bytes / cycle
//     STAT row sum --> NPU_SmRecip --> row parameters (LUTRAM, by row)
//   --> 4 bytes / word --> out FIFO (32 words, 1 or 2 in / out per cycle)
//   --> NPU_OutWriter (1 word / cycle) or the A buffer (EW_RUN to A, 2)
//
// Operand addressing (A words of 16 bytes, as LOAD_A lays out M x K):
//   element (m, c) of an operand is byte (cstep ? c % 16 : 0) of word
//     base + m * rstep + (cstep ? c / 16 : 0)
//   full  [R][C]  rstep = ceil(C / 16), cstep = 1
//   col   [C]     rstep = 0,            cstep = 1   (one row, every m)
//   row   [R][1]  rstep = 1,            cstep = 0   (byte 0, every c)
//   scalar        rstep = 0,            cstep = 0
// out_data:
//   COPY / OUT: out[m][16g + 4w + i] in byte i, in order m, g, w
//     (w = 0..3); columns >= C are padding (the writer drops them)
//   RSUM: 4 words per row, word 0 = the sum (the writer keeps N = 4 bytes)
//   STAT: 4 words per row, word 0 = the sum, word 1 = mx (N = 8 bytes)
// Columns >= C never enter a sum or a max.
//
// A buffer reads are requests (a_rd_en); a refused one (a_rd_gnt low: the
// port is busy with the GEMM stream and a write) is asked again.
// Timing: a group is fetched in 2 cycles. With a Y operand the reads
// overlap: X of the next group is read with the Y data of this one (F_D),
// its data held in fx_r, and the Y read waits until the slot is free; with
// none (COPY, RSUM, STAT, OUT with cfg_y_prm) X read and X data. STAT
// fetches each row twice (pass 0: max, pass 1: sum). Per group: COPY /
// STAT pass 1 / OUT 4 cycles, ARITH 2 (8 elements, 2 words, per issue),
// RSUM / STAT pass 0 1 (+ 1 cycle to reduce). ARITH bytes AR_N = 12; OUT
// bytes SM_N = 5. ARITH runs at 8 bytes / cycle only when the
// consumer takes 2 words a cycle (out_ready2: EW_RUN to the A buffer).
//
//   | Fetch  | Work                                | Event -> next         |
//   |--------|-------------------------------------|-----------------------|
//   | F_IDLE | wait for start                      | start -> F_X          |
//   | F_X    | read the X word of group (m, g)     | Y, or slot free ->    |
//   |        |                                     |   F_Y                 |
//   | F_Y    | Y: X data -> fx_r (first cycle);    | Y: slot free next     |
//   |        | read the Y word when the slot is    |   cycle -> F_D; no Y: |
//   |        | free the next cycle. No Y: X data   |   more -> F_X, else   |
//   |        | -> slot; step g / pass / m          |   F_IDLE              |
//   | F_D    | Y data, fx_r -> slot; step g / pass | more -> F_Y, else     |
//   |        | / m; read the next group's X word   |   F_IDLE (fetch done) |
//
// Contract
//   1. Work: the mode's output for the R x C tile.
//   2. Acceptance: start is a pulse while busy is low (config sampled).
//   3. Stability: A buffer and the lane tables stay while busy.
//   4. Timing: see above; out_valid / out_ready is a valid-ready stream of
//      words; out_valid2 / out_ready2 (with out_ready) takes 2 words at once.
//   5. Done: done pulses once, after the last output left the FIFO.
//   6. Reset: back to idle; the lane tables keep their contents.
//
// Author: final project NPU
// History: 2026-12-11  first version (LUT)
//          2026-12-11  COPY, RSUM, STAT, OUT modes
//          2026-12-12  ARITH modes (ADD / MUL / SQD by tables and thresholds)
//          2026-12-12  softmax: reciprocal in hardware (row parameters,
//                      cfg_y_prm), STAT pass 1 / OUT on the 4 lanes, no Y
//                      fetch for modes without Y
//          2026-12-13  ARITH 8 lanes, 2-cycle fetch with Y, 2-word FIFO
//                      in / out (EW_RUN to the A buffer)
//          2026-12-13  RSUM through the thresholds (cfg_thr)
//          2026-12-17  row-sum RAM (rs_we) and RSUM from it (cfg_frs)
//          2026-12-18  LUT mode (the 64 KiB table) removed: every binary op
//                      the driver runs is ARITH
//////////////////////////////////////////////////////////////////////////////////


module NPU_EwCore #(
  parameter A_AW    = 13,                       // A buffer word address
  parameter M_W     = 10,                       // rows
  parameter CB_W    = 8                         // column groups
) (
  // Global
  input                     clk,                // Rising-edge clock
  input                     rst_n,              // Active-low reset

  // Job
  input                     start,              // Pulse: run one tile
  input      [2:0]          cfg_mode,           // COPY / RSUM / STAT / OUT / ARITH x3 (1 .. 7)
  input      [M_W-1:0]      cfg_rows,           // R (>= 1)
  input      [11:0]         cfg_cols,           // C (1 .. 2048, 0 = 2048)
  input      [CB_W-1:0]     cfg_cb,             // ceil(C / 16) (>= 1)
  input      [A_AW-1:0]     cfg_x_base,         // X operand: first word
  input      [A_AW-1:0]     cfg_x_rstep,        // X: words per row
  input                     cfg_x_cstep,        // X: 1 = one word per group
  input      [A_AW-1:0]     cfg_y_base,         // Y operand
  input      [A_AW-1:0]     cfg_y_rstep,
  input                     cfg_y_cstep,
  input                     cfg_y_prm,          // OUT: row parameters from STAT (not Y)
  input                     cfg_thr,            // RSUM: the row sum through the thresholds
  input                     cfg_frs,            // RSUM with cfg_thr: the sums from the row-sum RAM
  input                     cfg_tset,           // lane table set the job reads (ARITH, STAT, OUT, THR)
  output                    busy,               // a job runs
  output reg                done,               // Pulse: job finished

  // Table write (from the loader, LOAD_A to the table; words >= 1024 are
  // dropped)
  input                     lut_we,             // write one word
  input      [13:0]         lut_waddr,          // word
  input      [31:0]         lut_wdata,
  input                     lut_wset,           // lane table set the writes go to

  // Row-sum RAM write (the writer's row sums of an EW_RUN to A)
  input                     rs_we,              // write row rs_waddr's sum
  input      [M_W-1:0]      rs_waddr,
  input      [19:0]         rs_wdata,           // signed

  // A buffer read port (GemmCore, data the cycle after the address)
  output                    a_rd_en,            // read request
  input                     a_rd_gnt,           // granted this cycle (else asked again)
  output     [A_AW-1:0]     a_rd_addr,          // word
  input      [127:0]        a_rdata,            // word data

  // Result stream
  output                    out_valid,          // out_data is valid
  input                     out_ready,          // consumer takes out_data
  output     [31:0]         out_data,           // 4 bytes
  output                    out_valid2,         // out_data2 (the word after) is valid too
  input                     out_ready2,         // consumer takes both words (with out_ready)
  output     [31:0]         out_data2           // the next 4 bytes
);
  localparam [1:0] F_IDLE = 2'd0,
                   F_X    = 2'd1,
                   F_Y    = 2'd2,
                   F_D    = 2'd3;

  localparam [2:0] MD_COPY = 3'd1,
                   MD_RSUM = 3'd2,
                   MD_STAT = 3'd3,
                   MD_OUT  = 3'd4,
                   MD_AADD = 3'd5,
                   MD_AMUL = 3'd6,
                   MD_ASQD = 3'd7;

  localparam FIFO_AW = 5;                       // 32 words, two banks (even / odd)
  localparam FIFO_D  = 1 << FIFO_AW;
  localparam AR_N    = 12;                      // ARITH pipeline stages
  localparam SM_N    = 5;                       // softmax lane pipeline stages
  localparam PRM_D   = 1 << M_W;                // row parameter entries

  // ---------------- job ----------------
  reg                  job_r;
  reg  [2:0]           mode_r;
  reg  [M_W-1:0]       rows_r;
  reg  [12:0]          cols_r;                  // 1 .. 2048
  reg  [CB_W-1:0]      cb_r;
  reg  [A_AW-1:0]      xr_step_r, yr_step_r;
  reg                  xc_r, yc_r;
  reg                  yprm_r;                  // OUT: Y = row parameters of STAT
  reg                  thr_r;                   // RSUM: word 0 = count of t <= sum - 128
  reg                  frs_r;                   // RSUM: sums from the row-sum RAM (with thr_r)
  reg                  tset_r;                  // lane table set of the job

  wire                 md_copy = (mode_r == MD_COPY);
  wire                 md_rsum = (mode_r == MD_RSUM);
  wire                 md_stat = (mode_r == MD_STAT);
  wire                 md_out  = (mode_r == MD_OUT);
  wire                 md_ar   = (mode_r == MD_AADD) || (mode_r == MD_AMUL) || (mode_r == MD_ASQD);
  wire                 need_y  = md_ar || (md_out && !yprm_r);   // fetch the Y word

  // ---------------- fetch ----------------
  reg  [1:0]           fs_cs, fs_ns;
  reg  [M_W-1:0]       fm_r;                    // row being fetched
  reg  [CB_W-1:0]      fg_r;                    // group being fetched
  reg                  fpass_r;                 // STAT: second pass of the row
  reg  [A_AW-1:0]      xrow_r, yrow_r;          // row start words
  reg  [127:0]         nx_r, ny_r;              // next slot
  reg  [CB_W-1:0]      ng_r;
  reg  [15:0]          nok_r;                   // valid columns of the next group
  reg                  npass_r, nend_r;
  reg                  nvalid_r;

  // fg_r == cb_r - 1, fm_r == rows_r - 1 as registers (flg_r, flm_r): set
  // with fg_r / fm_r (cb_r, rows_r change only at the start); the compares
  // sat in front of the next X address and the A buffer read. Simulation
  // checks them every cycle (EW LAST MISMATCH).
  reg                  flg_r, flm_r;
  wire                 f_last_g = flg_r;
  wire                 f_last_m = flm_r;
  wire [CB_W-1:0]      fg_p1    = fg_r + 1'b1;
  wire [CB_W-1:0]      cb_m1    = cb_r - 1'b1;
  wire [M_W-1:0]       fm_p1    = fm_r + 1'b1;
  wire [M_W-1:0]       rows_m1  = rows_r - 1'b1;
  wire [CB_W-1:0]      cfg_cb_m1   = cfg_cb - 1'b1;
  wire [M_W-1:0]       cfg_rows_m1 = cfg_rows - 1'b1;
`ifndef SYNTHESIS
  always @(posedge clk)
    if (rst_n && (flg_r != (fg_r == cb_m1) || flm_r != (fm_r == rows_m1)))
      $display("EW LAST MISMATCH at %0t: g %0d/%0d m %0d/%0d", $time, flg_r, fg_r == cb_m1, flm_r, fm_r == rows_m1);
`endif
  wire                 f_again  = md_stat && !fpass_r;          // row once more
  // slot filled: F_D (with Y: always, its entry waited for the slot; no Y:
  // X data held in fx_r, when the slot frees), F_Y without Y (X data on
  // a_rdata, when the slot frees; else it waits in fx_r, F_D)
  wire                 slot_nx;                 // slot free next cycle (below)
  wire                 f_step   = (fs_cs == F_D && (need_y || slot_nx)) ||
                                  (fs_cs == F_Y && !need_y && slot_nx);
  wire                 f_end    = f_step && f_last_g && f_last_m && !f_again;
  wire [A_AW-1:0]      x_word   = xrow_r + (xc_r ? {{(A_AW-CB_W){1'b0}}, fg_r} : {A_AW{1'b0}});
  wire [A_AW-1:0]      y_word   = yrow_r + (yc_r ? {{(A_AW-CB_W){1'b0}}, fg_r} : {A_AW{1'b0}});
  // the group after (fg_r, fm_r): its X word, read in F_D with a Y operand
  // The three cases come straight from registers; f_last_g and f_again only
  // pick one (they used to select the adder's input: 100 MHz path
  // fpass_r -> f_again (fanout 76) -> adder -> A buffer address).
  wire [A_AW-1:0]      xnx_g    = xrow_r + (xc_r ? {{(A_AW-CB_W){1'b0}}, fg_p1} : {A_AW{1'b0}});
  wire [A_AW-1:0]      xnx_row  = xrow_r + xr_step_r;
  wire [A_AW-1:0]      x_word_nx = !f_last_g ? xnx_g : f_again ? xrow_r : xnx_row;
`ifndef SYNTHESIS
  wire [A_AW-1:0]      xrow_nx_chk  = (f_last_g && !f_again) ? (xrow_r + xr_step_r) : xrow_r;
  wire [CB_W-1:0]      fg_nx_chk    = f_last_g ? {CB_W{1'b0}} : (fg_r + 1'b1);
  wire [A_AW-1:0]      x_word_nx_chk = xrow_nx_chk + (xc_r ? {{(A_AW-CB_W){1'b0}}, fg_nx_chk} : {A_AW{1'b0}});
  always @(posedge clk)
    if (rst_n && job_r && x_word_nx !== x_word_nx_chk)
      $display("EW XNX MISMATCH at %0t: %0d vs %0d", $time, x_word_nx, x_word_nx_chk);
`endif
  reg  [127:0]         fx_r;                    // X data of the group being fetched (with Y)
  reg                  xv_r;                    // X data on a_rdata this cycle

  // ---------------- current group ----------------
  reg  [127:0]         cx_r, cy_r;
  reg  [CB_W-1:0]      cg_r;
  reg  [15:0]          cok_r;                   // valid columns of the group
  reg                  cpass_r, cend_r;
  reg                  cvalid_r;
  reg  [2:0]           sub_r;                   // issue (ARITH / STAT / OUT) or word (COPY)

  // ---------------- out FIFO ----------------
  reg  [31:0]          fifo0 [0:FIFO_D/2-1];    // words at even positions
  reg  [31:0]          fifo1 [0:FIFO_D/2-1];    // odd positions
  reg  [FIFO_AW:0]     wp_r, rp_r;
  // the count as a register (= wp_r - rp_r; simulation: FIFO CNT MISMATCH):
  // the subtraction sat in front of every issue / push room check
  reg  [FIFO_AW:0]     fcnt_r;
  wire [FIFO_AW:0]     fifo_cnt = fcnt_r;

  // ---------------- row results (RSUM / STAT) ----------------
  reg  signed [31:0]   acc_r;                   // RSUM: running row sum
  reg  signed [31:0]   ssum_r;                  // STAT: running sum of acc[k]
  reg  signed [7:0]    mx_r;                    // STAT: row max (pass 0)
  reg  [31:0]          ew0_r, ew1_r;            // words 0 / 1 of the row record
  reg  [2:0]           emit_r;                  // record words left to push
  reg                  drain_r;                 // STAT: wait for the last lookups

  reg  [M_W-1:0]       srow_r;                  // STAT: row of the next record
  reg  [M_W-1:0]       rc_row_r;                // STAT: row in the reciprocal unit
  reg  [7:0]           rc_mx_r;                 //   and its max
  wire                 rc_start;
  wire                 rc_busy, rc_done;
  wire [31:0]          rc_scale;
  wire [5:0]           rc_shift;

  reg  [AR_N-1:0]      ar_v_r;                  // ARITH pipeline valid
  reg  [4:0]           ar_fly_r;                // ARITH issues (2 words each) not yet pushed
  // the FIFO words plus the words of the ARITH issues in flight, as a
  // register: the ARITH room check was two carry chains (wp - rp, + 2 fly)
  // in front of the issue -> A buffer read address path. An ARITH push
  // moves two words from in flight to the FIFO (no change); a one-word push
  // adds 1, a pop takes 1 or 2, an issue adds 2. Simulation compares it with
  // the sum every cycle (AR OCC MISMATCH).
  reg  [6:0]           ar_occ_r;
  reg  [SM_N-1:0]      sm_v_r;                  // softmax lane pipeline valid
  reg  [3:0]           sm_fly_r;                // OUT words issued, not yet pushed
  wire                 smpush   = md_out && sm_v_r[SM_N-1];   // an OUT word enters the FIFO

  // row parameters {mx, shift, scale} of the last STAT job, by row: written
  // as each reciprocal ends, read by OUT with cfg_y_prm (as its Y word)
  (* ram_style = "distributed" *) reg [45:0] prm [0:PRM_D-1];
  wire [45:0]          prm_q    = prm[fm_r];
  wire [127:0]         prm_word = {80'd0, prm_q[45:38], 2'b00, prm_q[37:32], prm_q[31:0]};

  always @(posedge clk) begin
    if (rc_done)
      prm[rc_row_r] <= {rc_mx_r, rc_shift, rc_scale};
  end
  wire                 epush;                   // a record word enters the FIFO
  reg                  fetch_done_r;

  // ---------------- per-group byte views ----------------
  // byte i of group g is column 16 g + i, valid while < C: computed for the
  // group being fetched (f_ok) and carried with the slot (nok_r -> cok_r)
  wire signed [13:0]   f_left = $signed({1'b0, cols_r}) - $signed({2'b0, fg_r, 4'd0});
  wire [15:0]          f_ok;
  wire [15:0]          col_ok = cok_r;
  genvar gi;
  generate
    for (gi = 0; gi < 16; gi = gi + 1) begin : g_col
      assign f_ok[gi] = (f_left > gi);
    end
  endgenerate

  // RSUM: masked sum of the 16 bytes; STAT pass 0: masked max (trees,
  // registered in red_*_r, used the cycle after the group)
  // The masked bytes are registers, loaded with cx_r / cok_r (from nx_r /
  // nok_r): the mask (cok_r, 42 loads far apart) sat in front of the sum
  // tree. Simulation checks them against cx_r / cok_r (EW MASK MISMATCH).
  reg  [127:0]         mbm_r;                   // masked bytes for the max (-128)
  reg  [127:0]         sbm_r;                   // masked bytes for the sum (0)
  wire signed [7:0]    mb [0:15];               // masked bytes for the max
  wire signed [7:0]    sb [0:15];               // masked bytes for the sum
  generate
    for (gi = 0; gi < 16; gi = gi + 1) begin : g_mask
      assign mb[gi] = $signed(mbm_r[8*gi +: 8]);
      assign sb[gi] = $signed(sbm_r[8*gi +: 8]);
    end
  endgenerate

  function signed [7:0] smax;
    input signed [7:0] a, b;
    smax = (a > b) ? a : b;
  endfunction

  wire signed [7:0]    m1_0 = smax(mb[0], mb[1]),   m1_1 = smax(mb[2], mb[3]);
  wire signed [7:0]    m1_2 = smax(mb[4], mb[5]),   m1_3 = smax(mb[6], mb[7]);
  wire signed [7:0]    m1_4 = smax(mb[8], mb[9]),   m1_5 = smax(mb[10], mb[11]);
  wire signed [7:0]    m1_6 = smax(mb[12], mb[13]), m1_7 = smax(mb[14], mb[15]);
  wire signed [7:0]    m2_0 = smax(m1_0, m1_1),     m2_1 = smax(m1_2, m1_3);
  wire signed [7:0]    m2_2 = smax(m1_4, m1_5),     m2_3 = smax(m1_6, m1_7);
    // (the last two levels of the max run in the next stage, from red_m2_r)

  wire signed [8:0]    s1_0 = sb[0] + sb[1],   s1_1 = sb[2] + sb[3];
  wire signed [8:0]    s1_2 = sb[4] + sb[5],   s1_3 = sb[6] + sb[7];
  wire signed [8:0]    s1_4 = sb[8] + sb[9],   s1_5 = sb[10] + sb[11];
  wire signed [8:0]    s1_6 = sb[12] + sb[13], s1_7 = sb[14] + sb[15];
  wire signed [9:0]    s2_0 = s1_0 + s1_1,     s2_1 = s1_2 + s1_3;
  wire signed [9:0]    s2_2 = s1_4 + s1_5,     s2_3 = s1_6 + s1_7;
  wire signed [11:0]   gsum = (s2_0 + s2_1) + (s2_2 + s2_3);

  // ---------------- row-sum RAM, RSUM from it ----------------
  // rows' sums from the writer (rs_we); RSUM with frs_r reads row fr_m_r,
  // and the sum enters the search the cycle after (fr_v_r). A row goes when
  // no search runs and the FIFO has room for the record being pushed and
  // this one (so a record is out before the next search ends).
  (* ram_style = "block" *) reg [19:0] rsram [0:PRM_D-1];
  reg  [19:0]          fr_q_r;
  reg  [M_W-1:0]       fr_m_r;                  // next row to read
  reg                  fr_rd_r, fr_v_r;         // read issued / its sum on fr_q_r
  wire                 fr_go   = job_r && frs_r && !fetch_done_r && !fr_rd_r && !fr_v_r &&
                                 !thr_busy_r && ({1'b0, fifo_cnt} + {3'b0, emit_r} + 7'd8 <= FIFO_D);
  wire                 fr_last = fr_go && (fr_m_r == rows_r - 1'b1);

  always @(posedge clk) begin
    if (rs_we) rsram[rs_waddr] <= rs_wdata;
    fr_q_r <= rsram[fr_m_r];
  end

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      fr_m_r  <= {M_W{1'b0}};
      fr_rd_r <= 1'b0;
      fr_v_r  <= 1'b0;
    end
    else begin
      if (!job_r && start) fr_m_r <= {M_W{1'b0}};
      else if (fr_rd_r)    fr_m_r <= fr_m_r + 1'b1;   // the read of fr_m_r is done
      fr_rd_r <= fr_go;
      fr_v_r  <= fr_rd_r;
    end
  end

  // RSUM with cfg_thr: the row sum enters lane 0's threshold search
  // (stage v_r, the 8 tree levels after it); its count is word 0
  localparam THR_N = 9;                         // v_r + 8 levels
  reg                  thr_busy_r;              // a row sum is in the search
  reg  [THR_N-1:0]     thr_p_r;                 // its stage
  wire                 thr_go;                  // the row sum enters (lane 0 v_r)
  wire signed [31:0]   thr_val;                 // the row sum
  wire [63:0]          ar_word;                 // ARITH: the 8 output bytes of an issue

  reg                  red_v_r;                 // a reduced group is pending
  reg                  red_first_r, red_end_r;
    reg  signed [7:0]    red_m2_r [0:3];          // the max tree after two levels
  wire signed [7:0]    red_max = smax(smax(red_m2_r[0], red_m2_r[1]), smax(red_m2_r[2], red_m2_r[3]));
  reg  signed [11:0]   red_sum_r;

  // ---------------- group progress per mode ----------------
  // STAT pass 1 / OUT: 4 elements per issue on the lane tables
  wire                 sm_issue = cvalid_r && ((md_stat && cpass_r && !drain_r &&
                                  emit_r == 3'd0 && !red_v_r) ||
                                  (md_out && ({1'b0, fifo_cnt} + sm_fly_r < FIFO_D)));
  wire                 cpush    = cvalid_r && md_copy && (fifo_cnt < FIFO_D - 1);
  // ARITH: 8 elements (2 words) per issue; FIFO room for every word in flight
  // (ar_occ_r = fifo_cnt + 2 ar_fly_r, kept as a register: below)
  wire                 ar_issue = cvalid_r && md_ar && (ar_occ_r + 7'd2 <= FIFO_D);
  // RSUM: a row's groups go on while the row before is in the threshold
  // search or its record is pushed; only its last group waits for them (the
  // record register and the search take one row at a time)
  wire                 rs_take  = cvalid_r && md_rsum &&
                                  (!cend_r || ((emit_r == 3'd0) && !thr_busy_r &&
                                               !(red_v_r && red_end_r)));
  wire                 st0_take = cvalid_r && md_stat && !cpass_r;
  wire                 grp_end  = (cpush && sub_r == 3'd3) ||
                                  (ar_issue && sub_r == 3'd1) || (sm_issue && sub_r == 3'd3) ||
                                  rs_take || st0_take;
  wire                 load_cur = nvalid_r && (!cvalid_r || grp_end);
  wire                 st_last  = sm_issue && md_stat && cend_r && (sub_r == 3'd3);

  assign busy      = job_r;
  // with a Y operand the X read runs ahead (into fx_r) and the Y read waits
  // until the slot is free the next cycle; F_D reads the next group's X
  // without Y the next group's X is read as this one fills the slot (F_Y or
  // F_D): one group a cycle
  assign               slot_nx  = !nvalid_r || load_cur;            // slot free next cycle
  wire                 rd_x     = (fs_cs == F_X && (need_y || !nvalid_r)) ||
                                  (fs_cs == F_D && !f_end && (need_y || slot_nx)) ||
                                  (fs_cs == F_Y && !need_y && slot_nx && !f_end);
  wire                 rd_y     = (fs_cs == F_Y && need_y && slot_nx);
  assign a_rd_en   = rd_x || rd_y;
  assign a_rd_addr = (fs_cs == F_Y && need_y) ? y_word :
                     (fs_cs == F_D || fs_cs == F_Y) ? x_word_nx : x_word;

  // ---------------- job control ----------------
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      job_r        <= 1'b0;
      done         <= 1'b0;
      mode_r       <= MD_COPY;
      rows_r       <= {M_W{1'b0}};
      cols_r       <= 13'd0;
      cb_r         <= {CB_W{1'b0}};
      xr_step_r    <= {A_AW{1'b0}};
      yr_step_r    <= {A_AW{1'b0}};
      xc_r         <= 1'b0;
      yc_r         <= 1'b0;
      yprm_r       <= 1'b0;
      thr_r        <= 1'b0;
      frs_r        <= 1'b0;
      tset_r       <= 1'b0;
      fetch_done_r <= 1'b0;
    end
    else begin
      done <= 1'b0;
      if (!job_r && start) begin
        job_r        <= 1'b1;
        mode_r       <= cfg_mode;
        rows_r       <= cfg_rows;
        cols_r       <= (cfg_cols == 12'd0) ? 13'd2048 : {1'b0, cfg_cols};
        cb_r         <= cfg_cb;
        xr_step_r    <= cfg_x_rstep;
        yr_step_r    <= cfg_y_rstep;
        xc_r         <= cfg_x_cstep;
        yc_r         <= cfg_y_cstep;
        yprm_r       <= cfg_y_prm;
        thr_r        <= cfg_thr;
        frs_r        <= cfg_frs && cfg_thr && (cfg_mode == MD_RSUM);
        tset_r       <= cfg_tset;
        fetch_done_r <= 1'b0;
      end
      if (f_end || fr_last) begin
        fetch_done_r <= 1'b1;
      end
      if (job_r && fetch_done_r && !nvalid_r && !cvalid_r &&
          ar_v_r == {AR_N{1'b0}} && sm_v_r == {SM_N{1'b0}} && !rc_busy &&
          emit_r == 3'd0 && !drain_r && !red_v_r && !thr_busy_r && !fr_rd_r && !fr_v_r &&
          fifo_cnt == 0) begin
        job_r <= 1'b0;
        done  <= 1'b1;
      end
    end
  end

  // ---------------- fetch FSM ----------------
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) fs_cs <= F_IDLE;
    else        fs_cs <= fs_ns;
  end

  always @(*) begin
    fs_ns = fs_cs;
    case (fs_cs)
      F_IDLE: if (!job_r && start && !(cfg_frs && cfg_thr && cfg_mode == MD_RSUM))
                                                fs_ns = F_X;   // RSUM from the row sums: no fetch
      F_X:    if (rd_x && a_rd_gnt)             fs_ns = F_Y;
      F_Y:    if (need_y) begin
                if (rd_y && a_rd_gnt)           fs_ns = F_D;
              end
              else if (!slot_nx)                fs_ns = F_D;     // X data waits in fx_r
              else if (f_end)                   fs_ns = F_IDLE;
              else if (a_rd_gnt)                fs_ns = F_Y;     // next X read now
              else                              fs_ns = F_X;
      F_D:    if (!need_y && !slot_nx)          fs_ns = F_D;     // the slot is still full
              else if (f_end)                   fs_ns = F_IDLE;
              else if (a_rd_gnt)                fs_ns = F_Y;     // next X read now
              else                              fs_ns = F_X;     // read refused: ask again
      default:                                  fs_ns = F_IDLE;
    endcase
  end

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      fm_r     <= {M_W{1'b0}};
      fg_r     <= {CB_W{1'b0}};
      flg_r    <= 1'b0;
      flm_r    <= 1'b0;
      fpass_r  <= 1'b0;
      xrow_r   <= {A_AW{1'b0}};
      yrow_r   <= {A_AW{1'b0}};
      nx_r     <= 128'd0;
      ny_r     <= 128'd0;
      fx_r     <= 128'd0;
      xv_r     <= 1'b0;
      ng_r     <= {CB_W{1'b0}};
      nok_r    <= 16'd0;
      npass_r  <= 1'b0;
      nend_r   <= 1'b0;
      nvalid_r <= 1'b0;
    end
    else begin
      if (!job_r && start) begin
        fm_r    <= {M_W{1'b0}};
        fg_r    <= {CB_W{1'b0}};
        flg_r   <= (cfg_cb_m1 == {CB_W{1'b0}});
        flm_r   <= (cfg_rows_m1 == {M_W{1'b0}});
        fpass_r <= 1'b0;
        xrow_r  <= cfg_x_base;
        yrow_r  <= cfg_y_base;
      end
      xv_r <= rd_x && a_rd_gnt;
      if (xv_r) begin
        fx_r <= a_rdata;
      end
      if (f_step) begin
        nx_r    <= (need_y || fs_cs == F_D) ? fx_r : a_rdata;
        ny_r    <= need_y ? a_rdata : prm_word;
        ng_r    <= fg_r;
        nok_r   <= f_ok;
        npass_r <= fpass_r;
        nend_r  <= f_last_g && !f_again;
        if (!f_last_g) begin
          fg_r  <= fg_r + 1'b1;
          flg_r <= (fg_p1 == cb_m1);
        end
        else if (f_again) begin                 // STAT: the same row, pass 1
          fg_r    <= {CB_W{1'b0}};
          flg_r   <= (cb_m1 == {CB_W{1'b0}});
          fpass_r <= 1'b1;
        end
        else begin
          fg_r    <= {CB_W{1'b0}};
          flg_r   <= (cb_m1 == {CB_W{1'b0}});
          fpass_r <= 1'b0;
          fm_r    <= fm_r + 1'b1;
          flm_r   <= (fm_p1 == rows_m1);
          xrow_r  <= xrow_r + xr_step_r;
          yrow_r  <= yrow_r + yr_step_r;
        end
      end
      if (f_step)
        nvalid_r <= 1'b1;
      else if (load_cur)
        nvalid_r <= 1'b0;
    end
  end

  // ---------------- current group ----------------
  integer mi;
`ifndef SYNTHESIS
  always @(posedge clk)
    for (mi = 0; mi < 16; mi = mi + 1)
      if (rst_n && (mbm_r[8*mi +: 8] != (cok_r[mi] ? cx_r[8*mi +: 8] : 8'h80) ||
                    sbm_r[8*mi +: 8] != (cok_r[mi] ? cx_r[8*mi +: 8] : 8'h00)))
        $display("EW MASK MISMATCH at %0t byte %0d", $time, mi);
`endif
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      cx_r     <= 128'd0;
      mbm_r    <= {16{8'h80}};
      sbm_r    <= 128'd0;
      cy_r     <= 128'd0;
      cg_r     <= {CB_W{1'b0}};
      cok_r    <= 16'd0;
      cpass_r  <= 1'b0;
      cend_r   <= 1'b0;
      cvalid_r <= 1'b0;
      sub_r    <= 3'd0;
    end
    else begin
      if (load_cur) begin
        cx_r     <= nx_r;
        for (mi = 0; mi < 16; mi = mi + 1) begin
          mbm_r[8*mi +: 8] <= nok_r[mi] ? nx_r[8*mi +: 8] : 8'h80;
          sbm_r[8*mi +: 8] <= nok_r[mi] ? nx_r[8*mi +: 8] : 8'h00;
        end
        cy_r     <= ny_r;
        cg_r     <= ng_r;
        cok_r    <= nok_r;
        cpass_r  <= npass_r;
        cend_r   <= nend_r;
        cvalid_r <= 1'b1;
        sub_r    <= 3'd0;
      end
      else if (grp_end) begin
        cvalid_r <= 1'b0;
        sub_r    <= 3'd0;
      end
      else if (cpush || ar_issue || sm_issue) begin
        sub_r <= sub_r + 1'b1;
      end
    end
  end

  // STAT: row sum of acc[k] over valid columns, and the row record
  assign rc_start = md_stat && drain_r && (sm_v_r[1:0] == 2'b00) && !rc_busy;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      acc_r   <= 32'sd0;
      ssum_r  <= 32'sd0;
      mx_r    <= -8'sd128;
      red_v_r     <= 1'b0;
      red_first_r <= 1'b0;
      red_end_r   <= 1'b0;
            red_m2_r[0] <= 8'sd0;
      red_m2_r[1] <= 8'sd0;
      red_m2_r[2] <= 8'sd0;
      red_m2_r[3] <= 8'sd0;
      red_sum_r   <= 12'sd0;
      ew0_r   <= 32'd0;
      ew1_r   <= 32'd0;
      emit_r  <= 3'd0;
      drain_r <= 1'b0;
      srow_r   <= {M_W{1'b0}};
      rc_row_r <= {M_W{1'b0}};
      rc_mx_r  <= 8'd0;
    end
    else begin
      if (!job_r && start) begin
        acc_r   <= 32'sd0;
        ssum_r  <= 32'sd0;
        drain_r <= 1'b0;
        srow_r  <= {M_W{1'b0}};
      end
      // reduction of the group taken last cycle
      red_v_r <= rs_take || st0_take;
      if (rs_take || st0_take) begin
        red_first_r <= (cg_r == {CB_W{1'b0}});
        red_end_r   <= cend_r;
                red_m2_r[0] <= m2_0;
        red_m2_r[1] <= m2_1;
        red_m2_r[2] <= m2_2;
        red_m2_r[3] <= m2_3;
        red_sum_r   <= gsum;
      end
      // RSUM
      if (red_v_r && md_rsum) begin
        if (red_end_r && thr_r) begin            // the count comes THR_N cycles later
          acc_r  <= 32'sd0;
        end
        else if (red_end_r) begin
          ew0_r  <= acc_r + red_sum_r;
          ew1_r  <= 32'd0;
          acc_r  <= 32'sd0;
          emit_r <= 3'd4;
        end
        else begin
          acc_r <= acc_r + red_sum_r;
        end
      end
      // STAT pass 0: the row max
      if (red_v_r && md_stat) begin
                mx_r <= (red_first_r || red_max > mx_r) ? red_max : mx_r;
      end
      // STAT pass 1: sums as the lane lookups return (4 per issue, in
      // lane pairs; int32 adds wrap as the reference's)
      if (md_stat && sm_v_r[1]) begin
        ssum_r <= ssum_r + sp0_r + sp1_r;
      end
      if (st_last) begin
        drain_r <= 1'b1;
        ew1_r   <= {24'd0, mx_r};
      end
      // row done: the record, and the reciprocal of the sum (to the row
      // parameters); waits while the previous reciprocal runs
      if (rc_start) begin
        drain_r  <= 1'b0;
        ew0_r    <= ssum_r;
        ssum_r   <= 32'sd0;
        emit_r   <= 3'd4;
        rc_row_r <= srow_r;
        rc_mx_r  <= ew1_r[7:0];
        srow_r   <= srow_r + 1'b1;
      end
      // RSUM with thresholds: the record once the search is done
      if (thr_p_r[THR_N-1]) begin
        ew0_r  <= {24'd0, ar_word[7:0]};
        ew1_r  <= 32'd0;
        emit_r <= 3'd4;
      end
      // record words
      if (epush) begin
        emit_r <= emit_r - 1'b1;
      end
    end
  end

  NPU_SmRecip u_rc (
    .clk                (clk),
    .rst_n              (rst_n),
    .start              (rc_start),
    .sum                (ssum_r),
    .busy               (rc_busy),
    .done               (rc_done),
    .scale              (rc_scale),
    .shift              (rc_shift)
  );

  // ---------------- ARITH: tables, combine, threshold search ----------------
  // parameter words (table writes): 0..255 H0, 256..511 H1, 512..766 t[0..254]
  // (t as a search tree, one RAM per level and lane: NPU_EwLane)
`ifndef SYNTHESIS
  // simulation: the gap from a table set's last write to a read of that set
  // (the lanes write one cycle after lut_we, so a read needs a gap >= 2; the
  // check asks for 3). Reads: an ARITH / softmax issue, a threshold search.
  reg  [63:0] tg_cyc;
  reg  [63:0] tg_lastw [0:1];
  reg  [63:0] tg_min;
  initial begin tg_cyc = 0; tg_lastw[0] = 0; tg_lastw[1] = 0; tg_min = 64'hffff_ffff; end
  wire        tg_rd = ar_issue || sm_issue || thr_go;
  always @(posedge clk) begin
    tg_cyc <= tg_cyc + 1;
    if (lut_we) tg_lastw[lut_wset] <= tg_cyc;
    if (tg_rd && tg_lastw[tset_r] != 0) begin
      if (tg_cyc - tg_lastw[tset_r] < tg_min) tg_min <= tg_cyc - tg_lastw[tset_r];
      if (tg_cyc - tg_lastw[tset_r] < 3)
        $display("TABLE GAP %0d at cycle %0d (set %0d)", tg_cyc - tg_lastw[tset_r], tg_cyc, tset_r);
    end
  end
  final if (tg_min != 64'hffff_ffff) $display("TABLE GAP min %0d cycles", tg_min);
`endif
  wire        par_we  = lut_we && (lut_waddr[13:10] == 4'd0);
  wire        h0_we   = par_we && (lut_waddr[9:8] == 2'd0);
  wire        h1_we   = par_we && (lut_waddr[9:8] == 2'd1);
  wire        th_we   = par_we && (lut_waddr[9:8] == 2'd2) && (lut_waddr[7:0] != 8'hff);
  wire [7:0]  th_p    = lut_waddr[7:0] + 8'd1;  // p = j + 1, 1 .. 255

  wire        ar_mul  = (mode_r == MD_AMUL);
  wire        ar_sqd  = (mode_r == MD_ASQD);
  wire [3:0]  ar_byte = {sub_r[0], 3'b000};     // ARITH: first element of the issue
  wire [3:0]  sm_byte = {sub_r[1:0], 2'b00};    // softmax: first element of the issue


  // softmax (STAT pass 1 / OUT) on the same lane tables: H0 = exp0 (words
  // 0..255), H1 = acc (256..511), index k = mx - x; OUT: SRDHM(scale, e) =
  // (scale e + 2^30) >> 31 (both >= 0), RoundingDivideByPOT by shift,
  // - 128, clamp. Row parameters ride along the pipeline.
  wire [7:0]   sm_kb = md_out ? cy_r[47:40] : mx_r; // row max: Y byte 5 (OUT) or pass 0 (STAT)
  reg  [31:0]  sm_sc_r;                         // scale, stage 1
  reg  [5:0]   sm_sh_r [0:3];                   // shift, stages 1 .. 4
  wire [127:0] sm_acc;                          // STAT: masked acc per lane, stage 1
  wire [31:0]  sm_word;                         // OUT: 4 output bytes, stage 5
  reg  signed [31:0] sp0_r, sp1_r;              // STAT: lane pair sums, stage 2

  always @(posedge clk) begin
    sm_sc_r    <= cy_r[31:0];
    sm_sh_r[0] <= cy_r[37:32];
    sm_sh_r[1] <= sm_sh_r[0];
    sm_sh_r[2] <= sm_sh_r[1];
    sm_sh_r[3] <= sm_sh_r[2];
    sp0_r      <= $signed(sm_acc[31:0])  + $signed(sm_acc[63:32]);
    sp1_r      <= $signed(sm_acc[95:64]) + $signed(sm_acc[127:96]);
  end

  // the 8 lanes (lanes 0..3: softmax too)
  genvar ln;
  generate
    for (ln = 0; ln < 8; ln = ln + 1) begin : g_ar
      wire [31:0] lane_acc;
      wire [7:0]  lane_sm;
      NPU_EwLane #(.LN (ln)) u_lane (
        .clk       (clk),
        .h0_we     (h0_we),
        .h1_we     (h1_we),
        .th_we     (th_we),
        .th_p      (th_p),
        .lut_waddr (lut_waddr[7:0]),
        .lut_wdata (lut_wdata),
        .lut_wset  (lut_wset),
        .tset      (tset_r),
        .md_ar     (md_ar),
        .ar_mul    (ar_mul),
        .ar_sqd    (ar_sqd),
        .ar_byte   (ar_byte),
        .sm_byte   (sm_byte),
        .cx_r      (cx_r),
        .cy_r      (cy_r),
        .xc_r      (xc_r),
        .yc_r      (yc_r),
        .col_ok    (col_ok),
        .sm_kb     (sm_kb),
        .sm_sc_r   (sm_sc_r),
        .sm_sh     (sm_sh_r[3]),
        .thr_go    (thr_go),
        .thr_val   (thr_val),
        .ar_result (ar_word[8*ln +: 8]),
        .sm_acc    (lane_acc),
        .sm_result (lane_sm)
      );
      if (ln < 4) begin : g_sm
        assign sm_acc[32*ln +: 32] = lane_acc;
        assign sm_word[8*ln +: 8]  = lane_sm;
      end
    end
  endgenerate

  assign thr_go  = (red_v_r && md_rsum && red_end_r && thr_r) || fr_v_r;
  assign thr_val = fr_v_r ? {{12{fr_q_r[19]}}, fr_q_r} : (acc_r + red_sum_r);

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      thr_busy_r <= 1'b0;
      thr_p_r    <= {THR_N{1'b0}};
    end
    else begin
      thr_p_r <= {thr_p_r[THR_N-2:0], thr_go};
      if (thr_go)                    thr_busy_r <= 1'b1;
      else if (thr_p_r[THR_N-1])     thr_busy_r <= 1'b0;
    end
  end

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      ar_v_r   <= {AR_N{1'b0}};
      ar_fly_r <= 5'd0;
      sm_v_r   <= {SM_N{1'b0}};
      sm_fly_r <= 4'd0;
    end
    else begin
      ar_v_r   <= {ar_v_r[AR_N-2:0], ar_issue};
      ar_fly_r <= ar_fly_r + {4'd0, ar_issue} - {4'd0, ar_v_r[AR_N-1]};   // 2 words each
      sm_v_r   <= {sm_v_r[SM_N-2:0], sm_issue};
      sm_fly_r <= sm_fly_r + {3'd0, sm_issue && md_out} - {3'd0, smpush};
    end
  end

  // ---------------- word assembly and out FIFO ----------------
  assign      epush = (emit_r != 3'd0) && (fifo_cnt < FIFO_D);
  wire [31:0] eword = (emit_r == 3'd4) ? ew0_r : (emit_r == 3'd3) ? ew1_r : 32'd0;
  wire        arpush = ar_v_r[AR_N-1];          // two words: ar_word[31:0], then [63:32]
  wire        push  = cpush || epush || smpush;                        // one word
  wire [31:0] pword = cpush  ? cx_r[32*sub_r[1:0] +: 32] :
                      smpush ? sm_word : eword;
  wire        pop2  = out_valid2 && out_ready2 && out_ready;
  wire        pop   = out_valid && out_ready;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) ar_occ_r <= 7'd0;
    else        ar_occ_r <= ar_occ_r + {5'd0, ar_issue, 1'b0} + {6'd0, push && !arpush}
                            - (pop2 ? 7'd2 : pop ? 7'd1 : 7'd0);
  end

  // word at position i: bank i[0], entry i >> 1; two words go to both banks
  wire [FIFO_AW:0]   wp1   = wp_r + 1'b1;
  wire [FIFO_AW:0]   rp1   = rp_r + 1'b1;
  wire [31:0]        wd_e  = arpush ? (wp_r[0] ? ar_word[63:32] : ar_word[31:0]) : pword;
  wire [31:0]        wd_o  = arpush ? (wp_r[0] ? ar_word[31:0] : ar_word[63:32]) : pword;
  wire [FIFO_AW-2:0] wa_e  = wp_r[0] ? wp1[FIFO_AW-1:1] : wp_r[FIFO_AW-1:1];
  wire [FIFO_AW-2:0] wa_o  = wp_r[0] ? wp_r[FIFO_AW-1:1] : wp1[FIFO_AW-1:1];
  wire               we_e  = arpush || (push && !wp_r[0]);
  wire               we_o  = arpush || (push && wp_r[0]);

  always @(posedge clk) begin
    if (we_e) fifo0[wa_e] <= wd_e;
    if (we_o) fifo1[wa_o] <= wd_o;
  end

`ifndef SYNTHESIS
  always @(posedge clk)
    if (rst_n && ar_occ_r != {1'b0, fifo_cnt} + {1'b0, ar_fly_r, 1'b0})
      $display("AR OCC MISMATCH at %0t: %0d, fifo %0d fly %0d", $time, ar_occ_r, fifo_cnt, ar_fly_r);
`endif

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      wp_r   <= {(FIFO_AW+1){1'b0}};
      rp_r   <= {(FIFO_AW+1){1'b0}};
      fcnt_r <= {(FIFO_AW+1){1'b0}};
    end
    else begin
      if (arpush)    wp_r <= wp_r + 2'd2;
      else if (push) wp_r <= wp_r + 1'b1;
      if (pop2)      rp_r <= rp_r + 2'd2;
      else if (pop)  rp_r <= rp_r + 1'b1;
      fcnt_r <= fcnt_r + (arpush ? 2'd2 : push ? 2'd1 : 2'd0)
                       - (pop2 ? 2'd2 : pop ? 2'd1 : 2'd0);
    end
  end
`ifndef SYNTHESIS
  always @(posedge clk)
    if (rst_n && fcnt_r != wp_r - rp_r)
      $display("FIFO CNT MISMATCH at %0t: %0d, %0d", $time, fcnt_r, wp_r - rp_r);
`endif

  wire [31:0] rd_e = fifo0[rp_r[0] ? rp1[FIFO_AW-1:1] : rp_r[FIFO_AW-1:1]];
  wire [31:0] rd_o = fifo1[rp_r[0] ? rp_r[FIFO_AW-1:1] : rp1[FIFO_AW-1:1]];
  assign out_valid  = (fifo_cnt != 0);
  assign out_valid2 = (fifo_cnt > 1);
  assign out_data   = rp_r[0] ? rd_o : rd_e;
  assign out_data2  = rp_r[0] ? rd_e : rd_o;
endmodule
