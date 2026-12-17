`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: NPU
// Description: Final project NPU: an int8 GEMM coprocessor (CUSTOM-0) for the
// FULLY_CONNECTED and BATCH_MATMUL layers of BERT. The CPU drives it with
// custom instructions (blocking, or queued: "Command queue"): it sets the
// shape and the quantization of a tile, loads A, B and the per-channel quant
// params into on-chip buffers (2-D DMA, any alignment, with the hardware
// zero-point sums), then runs the tile; the int8 result goes back to memory
// row by row. While a direct command runs the CPU waits on it, and the
// D-cache is kept coherent through the coherence port (range clean / flush,
// Lab 5).
//
//   NPU
//   +-- NPU_GemmCore            u_core    A / B / C / Q / CT / R buffers,
//   |   |                                 16 x 16 WS array (pack2), 4 PPU
//   |   +-- NPU_GemmSeq, NPU_PEArray (NPU_PE), NPU_PPU
//   +-- NPU_TileReader          u_rd      2-D read DMA -> 4-byte groups
//   +-- NPU_TileLoader          u_ld      groups -> buffers, zero-point sums
//   +-- NPU_OutWriter           u_ow      result rows -> NPU_VectorWriter
//   +-- NPU_VectorWriter        u_vw      write bursts, any alignment
//   +-- NPU_EwCore              u_ew      elementwise table lookup (EW_RUN)
//   +-- NPU_CohMaint            u_coh     D-cache range clean / flush
//   +-- AXI4_Master_Interface   u_axi     the only AXI master
//
// Commands (funct3 = 1; funct7 in hex). Shape: M x K times K x N.
//   Settings (complete at once, return 0 unless noted):
//   00 SET_SHAPE   rs1 = M (1..1023), rs2 = {N[31:16], K[15:0]} (1..2048
//                  each). KB = ceil(K / 16), NB = ceil(N / 16); the buffers
//                  need M * KB <= 8192, NB * KB <= 128, M * NB <= 1024
//                  (a RUN with drain behind: M * NB <= 512 and NB <= 64,
//                  else it returns NPU_ERR).
//                  Returns 0, or NPU_ERR (then LOAD / RUN are refused).
//   01 SET_QUANT   rs1 = {act_max[23:16], act_min[15:8], out_zp[7:0]},
//                  rs2[0] = one mult / shift (SET_MULT; per-tensor),
//                  rs2[1] = add the zero-point terms (SET_ZP, SET_KCONST),
//                  rs2[2] = add the Q bias (LOAD_Q)
//   02 SET_MULT    rs1 = output multiplier, rs2 = shift (-31..30)
//   03 SET_ZP      rs1 = oa (A offset = -A zero point), rs2 = ob (-255..255)
//   04 SET_KCONST  rs1 = K * oa * ob
//   05 SET_STRIDE  rs1 = bytes between source rows of the next loads (0 =
//                  dense), rs2 = bytes between C rows (0 = N)
//   06 SET_EWSHAPE rs1 = R rows (1..1023), rs2[15:0] = C columns (1..2048),
//                  rs2[18:16] = mode
//                  (0 LUT, 1 COPY, 2 RSUM, 3 STAT, 4 OUT, 5 / 6 / 7 ARITH
//                  ADD / MUL / SQD; NPU_EwCore.v) of the next EW_RUN; a bad
//                  shape returns NPU_ERR (and so does EW_RUN)
//   07 SET_EWX     X operand of EW_RUN in the A buffer: rs1 = first word,
//                  rs2 = {cstep[16], rstep[12:0]} (see NPU_EwCore.v)
//   08 SET_EWY     Y operand, like SET_EWX; rs2[17] = 1: OUT takes each
//                  row's {scale, shift, max} from the last STAT job (its
//                  hardware reciprocal of the row sum) instead of Y
//   09 PERF        returns performance counter rs1[3:0] (table below);
//                  rs2[0] = 1: then clear all of them
//   Jobs (the CPU waits; return 0, NPU_ERR for an illegal shape, NPU_BUS
//   for a bus error). rs2[0] = 1: keep the D-cache coherent for the job.
//   10 LOAD_A      rs1 = A[0][0] (M rows of K int8); rs2[28:16] = first
//                  A word (0 for GEMM: an EW operand may sit higher);
//                  rs2[1] = 1: write the EW table instead (M = 256, K = 256),
//                  from table word 4 * rs2[28:16] (128: the ARITH
//                  thresholds alone, words 512..766); rs2[3] = R bank of
//                  its row terms (bank 1 = rows 512.. of R: M <= 512, else
//                  NPU_ERR);
//                  rs2[2] = 1 with rs2[1] = 0: asynchronous, like LOAD_B's
//                  (an EW_RUN with rs2[2] overlaps it; any other job waits);
//                  rs2[5] = 1 (to A): other A words than the jobs beside it
//                  (it does not take the A buffer in the resource table: a
//                  RUN in the background reads its own words; the driver
//                  keeps them apart)
//   11 LOAD_B      rs1 = B; rs2[1] = 0: N rows of K (n-major, like an FC
//                  filter or BATCH_MATMUL adj_y), 1: K rows of N (k-major);
//                  rs2[3] = B bank (0 / 1); rs2[2] = 1 (either layout):
//                  asynchronous, the command completes once the load has
//                  started and the load runs on while the CPU goes on (a RUN
//                  on the other bank overlaps it; any other job waits for
//                  it; its bus error is reported by the next job);
//                  rs2[4] = CT slot bit 1 (slot = {rs2[4], bank}: the
//                  column terms of this load, see RUN)
//   12 LOAD_Q      rs1 = N records {bias, mult, shift, 0} (int32 each), or
//                  with rs2[1] N int32 biases (mult / shift from SET_MULT);
//                  rs2[3] = Q half (N <= 1024 for half 1)
//   13 RUN         rs1 = C[0][0] (M rows of N int8); rs2[1] = first K tile
//                  (C = A * B), rs2[2] = last K tile (requantize and write
//                  C), rs2[3] = B bank, rs2[6] = CT slot bit 1, rs2[5] = Q
//                  half (and C half with rs2[4]), rs2[8] = R bank of the
//                  drain's row terms (bank 1: M <= 512). The zero-point
//                  terms need a job whose K is not split. rs2[7] with
//                  rs2[4]: the drain is handed over as below, but the
//                  command completes only when it is out (the last tile:
//                  its compute overlaps the previous drain).
//                  rs2[4] = 1 with rs2[2:1] = 3: drain behind (D2): the
//                  command completes once the rows are streamed and the
//                  drain is handed over (after the previous one is out);
//                  the drain writes C on its own while the next jobs run.
//                  Needs M * NB <= 512, NB <= 64 (C half rs2[5]). While a
//                  drain runs behind, only these jobs go on: RUN with
//                  rs2[4] on the other half, LOAD_B into another CT
//                  slot, LOAD_Q into the other Q half, LOAD_A (not async,
//                  not the table) into the other R bank; any other job waits
//                  for it (so a plain RUN at the end of a layer returns
//                  with every C byte written); its bus error is reported by
//                  the next job.
//                  rs2[9] = 1 with drain behind (not rs2[7]), or with no
//                  drain at all (not rs2[2]: a middle K tile of a K-split
//                  GEMM): the compute
//                  runs in the background too: the command completes once
//                  it has started (STATUS bit 3 until its drain is handed
//                  over); jobs that share none of its resources go on
//                  meanwhile (an EW_RUN beside, a LOAD_A with rs2[5] into
//                  the other R bank, a LOAD_B into the other bank)
//   14 CACHE_CLEAN rs1 = address, rs2 = bytes (no rs2[0] flag)
//   15 CACHE_FLUSH rs1 = address, rs2 = bytes
//   16 EW_RUN      rs1 = out[0][0], row stride from SET_STRIDE rs2 (0 =
//                  the row's bytes): R rows of C int8 (LUT / COPY / OUT),
//                  of one int32 (RSUM), of two int32 (STAT); rs2[2] = 1:
//                  run beside an async LOAD_A (the driver keeps the A words
//                  of the two apart), else wait for it; rs2[3] = 1: write
//                  the output rows to the A buffer instead (rs1[12:0] =
//                  first A word, rs1[28:16] = A words per row; rows of 16-
//                  byte words as LOAD_A lays them out, columns >= C padded;
//                  no coherence; beside an async LOAD_A the loader's writes
//                  go first): an operand of the next EW_RUN, even in place
//                  of one of this job's own operands (each word is read
//                  before its output is written);
//                  up to 2 output words (8 bytes) a cycle (ARITH, 8 lanes);
//                  rs2[4] = 1 with RSUM: word 0 of each row's record is
//                  (count of the ARITH thresholds <= row sum) - 128 instead
//                  of the sum (LayerNorm's MEAN on chip, to a row operand);
//                  rs2[9] = 1 with rs2[3]: also each row's sum of its C
//                  output bytes to the EW core's row-sum RAM (rows >= 64
//                  bytes); rs2[10] = 1 with RSUM and rs2[4]: the row sums
//                  from that RAM (an earlier EW_RUN with rs2[9]), no A reads
//                  (LayerNorm: MEAN of the ADD / SQD just written to A);
//                  rs2[5] = lane table set (ARITH, softmax, thresholds): an
//                  async LOAD_A to the table (rs2[1] | rs2[2], set rs2[4])
//                  may run beside an EW_RUN of the other set (not LUT mode)
//                  rs2[6] = 1: in the background: the command completes once
//                  the job has started; jobs that share none of its resources
//                  (a GEMM, loads into other A words: rs2[2] promises them)
//                  run meanwhile; its output goes through its own row writer
//                  (u_ow2); its bus error is reported by the next job or SYNC
//   17 SYNC        waits until no background work runs (async load, RUN, drain
//                  behind, EW_RUN in the background); returns NPU_BUS if
//                  one of them had a bus error not yet reported, else 0
//   18 STATUS      returns at once {RUN computing in the background, EW in
//                  the background, drain behind, async load} in bits 3..0
//   19 QDRAIN      waits for every queued command; returns the first error
//                  of one (NPU_ERR / NPU_BUS) and clears it, else 0
//   funct3 = 0: COMP, returns rs1 + rs2 + funct7 (bring-up check).
//   funct3 = 3: the same commands, queued ("Command queue"): a settings
//   command, LOAD_A / B / Q or RUN without rs2[0], or an EW_RUN without
//   D-cache work completes for the CPU the next cycle (returns 0) and runs
//   in order after the queued commands before it (8 deep; the CPU waits
//   when it is full). Any other command waits for the queued ones, then runs
//   as with funct3 = 1. SYNC also returns a queued command's error (it
//   stays for QDRAIN); after an error the queued commands are dropped.
//   Any other command completes at once and returns 0.
//
// Top FSM
//   | State    | Work                                  | Event -> next          |
//   |----------|---------------------------------------|------------------------|
//   | S_IDLE   | accept a command; settings complete   | job -> S_PREP          |
//   | S_PREP   | job parameters; wait for an async     | illegal -> S_IDLE      |
//   |          | load (but a RUN on the other bank /   | else -> S_SPAN         |
//   |          | an EW_RUN with rs2[2])                |                        |
//   | S_SPAN   | coherence range: multiply             | -> S_SPN2              |
//   | S_SPN2   | coherence range: add                  | -> S_COH               |
//   | S_COH    | range clean (loads) / flush (RUN)     | done or no flag ->     |
//   |          |                                       |   S_EXEC               |
//   | S_EXEC   | start the reader / loader or the core | async load -> S_IDLE   |
//   |          | and the writer                        | else -> S_WAIT         |
//   | S_WAIT   | wait for every unit of the job        | all done -> S_IDLE     |
//
// Performance counters (PERF; 32 bits, wrap; count from reset or the last
// clear; they never change how a command runs)
//   0 commands accepted       8 EwCore busy cycles
//   1 jobs accepted           9 OutWriter busy cycles
//   2 job cycles (not IDLE:   10 reader busy while GemmCore or EwCore busy
//     the CPU waits)          11 AXI read outstanding cycles
//   3 S_PREP held by an       12 AXI R beats
//     async load              13 AXI write outstanding cycles
//   4 coherence cycles        14 AXI W beats
//     (S_SPAN .. S_COH)       15 AXI AR bursts
//   5 reader busy cycles
//   6 async load busy cycles
//   7 GemmCore busy cycles
//
// Completion is an event: NPU_done and NPU_out are registered on the same
// edge, once per CPU command (a queued one: when it is queued); the CPU keeps
// rs1 / rs2 / funct3 / funct7 until then. A command runs from the command
// register c_*, one cycle after NPU_start (or after the queued commands).
//
// Author: final project NPU
// History: 2026-12-10  first version (replaces the Lab 5 GEMV NPU)
//          2026-12-11  elementwise engine (SET_EW*, EW_RUN, LOAD_A table / base)
//          2026-12-12  two B banks, async LOAD_B, pipelined writes
//          2026-12-12  softmax row reciprocal in hardware (SET_EWY rs2[17])
//          2026-12-12  async LOAD_A beside EW_RUN (rs2[2] of both)
//          2026-12-12  performance counters (PERF)
//          2026-12-12  EW_RUN output to the A buffer (rs2[3])
//          2026-12-12  RUN drain behind the next tile (D2: rs2[4..6], LOAD_B
//                      rs2[4], LOAD_Q rs2[3])
//          2026-12-13  EW core 8 ARITH lanes; EW_RUN to A writes 2 words /
//                      cycle (GemmCore a_we2)
//          2026-12-13  resource table for the S_PREP holds; EW_RUN in the
//                      background (rs2[6]) with its own row writer and A
//                      reads on port A beside a GEMM; SYNC, STATUS
//          2026-12-13  async table loads into lane table set rs2[4] beside
//                      EW_RUN (rs2[5] set); async LOAD_A beside EW_RUN to A
//                      (loader writes first); LOAD_B k-major async / beside
//                      a drain (column sums in the loader)
//          2026-12-13  RUN rs2[7] (behind, complete when its drain is out),
//                      rs2[8] / LOAD_A rs2[3] R bank: LOAD_A beside a drain
//          2026-12-13  RUN with drain behind checks the half capacity;
//                      background bus error reported once; EW_RUN RSUM
//                      through the thresholds (rs2[4]); table load base
//          2026-12-17  EW_RUN to A rs2[9]: row sums to the EW core; RSUM
//                      rs2[10] from them (LayerNorm MEAN without an A pass)
//          2026-12-17  command queue (funct3 = 3, 16 deep, 8 since 2026-12-18) and QDRAIN: the CPU
//                      issues the next commands while a job runs
//////////////////////////////////////////////////////////////////////////////////


module NPU (
    // Global
    input clk,                                  // Rising-edge clock
    input rst_n,                                // Active-low reset

    // CPU interface: NPU_start pulses once per command (the ports hold until
    // NPU_done); NPU_done pulses once per command with NPU_out
    input      [31:0] rs1_i,
    input      [31:0] rs2_i,
    output reg [31:0] NPU_out,
    input             NPU_start,
    output reg        NPU_done,

    input [ 3:0] funct3_i,
    input [31:0] funct7_i,

    // Coherence port to the CPU's D-cache: one line per request, held
    // until coh_req_ack
    output        coh_req_valid,
    output        coh_req_flush,                 // 1: flush, 0: clean
    output [31:0] coh_req_addr,                  // line-aligned byte address
    input         coh_req_ack,

    // AXI4 master (M_AXI)
    // AW channel
    output wire [31:0] M_AXI_AWADDR,
    output [7:0] M_AXI_AWLEN,
    output [2:0] M_AXI_AWSIZE,
    output [1:0] M_AXI_AWBURST,
    output M_AXI_AWLOCK,
    output [3:0] M_AXI_AWCACHE,
    output [2:0] M_AXI_AWPROT,
    output [3:0] M_AXI_AWQOS,
    output [15:0] M_AXI_AWUSER,
    output wire M_AXI_AWVALID,
    input M_AXI_AWREADY,
    // W channel
    output wire [31:0] M_AXI_WDATA,
    output [3:0] M_AXI_WSTRB,
    output wire M_AXI_WLAST,
    output wire M_AXI_WVALID,
    input M_AXI_WREADY,

    // B channel
    input [1:0] M_AXI_BRESP,
    input M_AXI_BVALID,
    output M_AXI_BREADY,

    // AR channel
    output wire [31:0] M_AXI_ARADDR,
    output [7:0] M_AXI_ARLEN,
    output [2:0] M_AXI_ARSIZE,
    output [1:0] M_AXI_ARBURST,
    output M_AXI_ARLOCK,
    output [3:0] M_AXI_ARCACHE,
    output [2:0] M_AXI_ARPROT,
    output [3:0] M_AXI_ARQOS,
    output [15:0] M_AXI_ARUSER,
    output wire M_AXI_ARVALID,
    input M_AXI_ARREADY,

    // R channel
    input [3:0] M_AXI_RID,
    input [31:0] M_AXI_RDATA,
    input [1:0] M_AXI_RRESP,
    input M_AXI_RLAST,
    input M_AXI_RVALID,
    output M_AXI_RREADY
);
    // Fixed AXI attributes.
    assign M_AXI_AWLOCK  = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT  = 3'b000;
    assign M_AXI_AWQOS   = 4'b0000;
    assign M_AXI_AWUSER  = 16'h0000;

    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT  = 3'b000;
    assign M_AXI_ARQOS   = 4'b0000;
    assign M_AXI_ARUSER  = 16'h0000;

    // ==================================================================
    // Constants
    // ==================================================================
    localparam [2:0] S_IDLE = 3'd0,
                     S_PREP = 3'd1,
                     S_SPAN = 3'd5,
                     S_SPN2 = 3'd6,
                     S_COH  = 3'd2,
                     S_EXEC = 3'd3,
                     S_WAIT = 3'd4;

    localparam [2:0] F3_COMP = 3'd0,
                     F3_NPU  = 3'd1;

    localparam [6:0] C_SET_SHAPE  = 7'h00,
                     C_SET_QUANT  = 7'h01,
                     C_SET_MULT   = 7'h02,
                     C_SET_ZP     = 7'h03,
                     C_SET_KCONST = 7'h04,
                     C_SET_STRIDE = 7'h05,
                     C_SET_EWSHAPE = 7'h06,
                     C_SET_EWX    = 7'h07,
                     C_SET_EWY    = 7'h08,
                     C_PERF       = 7'h09,
                     C_LOAD_A     = 7'h10,
                     C_LOAD_B     = 7'h11,
                     C_LOAD_Q     = 7'h12,
                     C_RUN        = 7'h13,
                     C_CLEAN      = 7'h14,
                     C_FLUSH      = 7'h15,
                     C_EW_RUN     = 7'h16,
                     C_SYNC       = 7'h17,
                     C_STATUS     = 7'h18,
                     C_TCOPY      = 7'h1A;

    localparam [1:0] LD_A = 2'd0, LD_NXK = 2'd1, LD_KXN = 2'd2, LD_Q = 2'd3;

    localparam [31:0] NPU_ERR = 32'hffff_fffd,
                      NPU_BUS = 32'hffff_fffe;

    // ==================================================================
    // Settings
    // ==================================================================
    reg  [9:0]         m_r;                     // M
    reg  [11:0]        k_r, n_r;                // K, N
    reg  [7:0]         kb_r, nb_r;              // ceil(K / 16), ceil(N / 16)
    reg                shape_ok_r;
    reg                half_ok_r;               // the shape fits half a C / Q (drain behind)
    reg  signed [7:0]  out_zp_r, act_min_r, act_max_r;
    reg                q_uni_r, zp_en_r, q_bias_r;
    reg  signed [31:0] mult_r;
    reg  signed [5:0]  shift_r;
    reg  signed [9:0]  oa_r, ob_r;
    reg  signed [31:0] kconst_r;
    reg  [23:0]        ld_stride_r, c_stride_r;
    reg  [9:0]         ew_rows_r;               // EW_RUN: R
    reg  [11:0]        ew_cols_r;               // C
    reg  [7:0]         ew_cb_r;                 // ceil(C / 16)
    reg  [2:0]         ew_mode_r;               // NPU_EwCore mode
    reg                ew_ok_r;
    reg  [12:0]        ew_xb_r, ew_xr_r, ew_yb_r, ew_yr_r;   // operand base / row step
    reg                ew_xc_r, ew_yc_r;        // operand column step
    reg                ew_yp_r;                 // OUT: row parameters from STAT

    // ==================================================================
    // Command queue (funct3 = 3)
    // ==================================================================
    // The CPU's command (NPU_start; the ports hold until NPU_done) either
    // goes into the queue or runs directly:
    //   queued   funct3 3 and a settings command, LOAD_A / B / Q or RUN
    //            without rs2[0], or EW_RUN without D-cache work: done the
    //            next cycle (returns 0) unless the queue is full, then the
    //            CPU goes on while the NPU runs it
    //   direct   anything else (funct3 3 included; funct3 2 still completes
    //            at once: cfu.cc's AXI write): it waits for every queued
    //            command, then runs as before and returns its result. The
    //            D-cache work (CLEAN, FLUSH, a job's rs2[0]) is always direct:
    //            the coherence port runs only while the CPU waits in EX
    //            (dcache_coh_port)
    // The command the FSM below takes is in c_* (the queue's head or the
    // CPU's direct command) until it is done. The first error of a queued
    // command (NPU_ERR / NPU_BUS) is kept; the queued commands after it are
    // dropped; SYNC returns it (it stays), QDRAIN (19, direct) returns it and
    // clears it.
    localparam integer  QB = 3;                 // depth 2^QB
    localparam integer  QD = 1 << QB;
    localparam [2:0]    F3_QUE   = 3'd3;
    localparam [6:0]    C_QDRAIN = 7'h19;

    wire [6:0]  cpu_f7    = funct7_i[6:0];
    wire        cpu_qable = (funct3_i[2:0] == F3_QUE) &&
                            ((cpu_f7 <= 7'h08) ||
                             ((cpu_f7 == 7'h10 || cpu_f7 == 7'h11 || cpu_f7 == 7'h12 ||
                               cpu_f7 == 7'h13) && !rs2_i[0]) ||
                             (cpu_f7 == 7'h16 && (!rs2_i[0] || rs2_i[3])) ||
                             (cpu_f7 == 7'h1A));

    reg  [70:0] q_mem [0:QD-1];                 // {funct7, rs1, rs2}
    reg  [QB-1:0] q_wp_r, q_rp_r;
    reg  [QB:0]   q_n_r;
    wire        q_empty = (q_n_r == 0);
    wire        q_full  = (q_n_r == QD);
    wire [70:0] q_head  = q_mem[q_rp_r];

    reg         cpu_pend_r;                     // the CPU's command waits
    reg         c_busy_r, c_q_r, c_start_r;     // c_* holds a command (from the queue)
    reg  [6:0]  c_f7_r;
    reg  [2:0]  c_f3_r;
    reg  [31:0] c_rs1_r, c_rs2_r;
    reg  [1:0]  q_err_r;                        // first error of a queued command: 1 NPU_ERR, 2 NPU_BUS
    wire        command_done;                   // the FSM's completion (below)

    wire        cpu_req  = NPU_start || cpu_pend_r;
    wire        q_push   = cpu_req && cpu_qable && !q_full;
    wire        c_ld_q   = !c_busy_r && !q_empty;
    wire        q_drop   = c_ld_q && (q_err_r != 2'd0);
    wire        c_ld_cpu = !c_busy_r && q_empty && cpu_req && !cpu_qable;

    always @(posedge clk) begin
        if (q_push) q_mem[q_wp_r] <= {cpu_f7, rs1_i, rs2_i};
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            q_wp_r     <= 0;
            q_rp_r     <= 0;
            q_n_r      <= 0;
            cpu_pend_r <= 1'b0;
            c_busy_r   <= 1'b0;
            c_q_r      <= 1'b0;
            c_start_r  <= 1'b0;
            c_f7_r     <= 7'd0;
            c_f3_r     <= 3'd0;
            c_rs1_r    <= 32'd0;
            c_rs2_r    <= 32'd0;
        end
        else begin
            c_start_r  <= 1'b0;
            cpu_pend_r <= cpu_req && !q_push && !c_ld_cpu;
            if (q_push) q_wp_r <= q_wp_r + 1'b1;
            if (c_ld_q) q_rp_r <= q_rp_r + 1'b1;
            q_n_r <= q_n_r + {{QB{1'b0}}, q_push} - {{QB{1'b0}}, c_ld_q};
            if (c_ld_q && !q_drop) begin
                c_f7_r    <= q_head[70:64];
                c_rs1_r   <= q_head[63:32];
                c_rs2_r   <= q_head[31:0];
                c_f3_r    <= 3'd1;
                c_q_r     <= 1'b1;
                c_busy_r  <= 1'b1;
                c_start_r <= 1'b1;
            end
            else if (c_ld_cpu) begin
                c_f7_r    <= cpu_f7;
                c_rs1_r   <= rs1_i;
                c_rs2_r   <= rs2_i;
                c_f3_r    <= (funct3_i[2:0] == F3_QUE) ? 3'd1 : funct3_i[2:0];
                c_q_r     <= 1'b0;
                c_busy_r  <= 1'b1;
                c_start_r <= 1'b1;
            end
            else if (command_done) begin
                c_busy_r  <= 1'b0;
            end
        end
    end

    // the FSM's view of the command
    wire [31:0] c_rs1    = c_rs1_r;
    wire [31:0] c_rs2    = c_rs2_r;
    wire [3:0]  c_f3     = {1'b0, c_f3_r};
    wire [31:0] c_f7w    = {25'd0, c_f7_r};
    wire        c_start  = c_start_r;

    // ==================================================================
    // Command decode
    // ==================================================================
    reg  [2:0]  state_cs, state_ns;

    wire [6:0]  f7         = c_f7w[6:0];
    wire        cmd_accept = (state_cs == S_IDLE) && c_start;
    wire        cmd_comp   = cmd_accept && (c_f3[2:0] == F3_COMP);
    wire        cmd_npu    = cmd_accept && (c_f3[2:0] == F3_NPU);
    wire        cmd_shape  = cmd_npu && (f7 == C_SET_SHAPE);
    wire        cmd_ewshape = cmd_npu && (f7 == C_SET_EWSHAPE);
    wire        cmd_perf   = cmd_npu && (f7 == C_PERF);
    wire        cmd_status = cmd_npu && (f7 == C_STATUS);
    wire        cmd_job    = cmd_npu && (f7 == C_LOAD_A || f7 == C_LOAD_B || f7 == C_LOAD_Q ||
                                         f7 == C_RUN || f7 == C_CLEAN || f7 == C_FLUSH ||
                                         f7 == C_EW_RUN || f7 == C_SYNC || f7 == C_TCOPY);

    // SET_SHAPE check (from rs1 / rs2 directly)
    wire [15:0] sh_k   = c_rs2[15:0];
    wire [15:0] sh_n   = c_rs2[31:16];
    wire [12:0] sh_kb  = (sh_k[12:0] + 13'd15) >> 4;
    wire [12:0] sh_nb  = (sh_n[12:0] + 13'd15) >> 4;
    wire        sh_ok  = (c_rs1 >= 32'd1) && (c_rs1 <= 32'd1023) &&
                         (sh_k >= 16'd1) && (sh_k <= 16'd2048) &&
                         (sh_n >= 16'd1) && (sh_n <= 16'd2048) &&
                         (c_rs1[9:0] * sh_kb <= 23'd8192) &&
                         (sh_nb * sh_kb <= 26'd128) &&
                         (c_rs1[9:0] * sh_nb <= 23'd1024);
    // drain behind: C half of 512 words, Q half of 1024 channels
    wire        sh_half = (c_rs1[9:0] * sh_nb <= 23'd512) && (sh_nb <= 13'd64);

    // SET_EWSHAPE check
    wire        ew_sh_ok = (c_rs1 >= 32'd1) && (c_rs1 <= 32'd1023) &&
                           (c_rs2[15:0] >= 16'd1) && (c_rs2[15:0] <= 16'd2048) &&
                           (c_rs2[31:19] == 13'd0);                  // modes 0..7

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m_r         <= 10'd0;
            k_r         <= 12'd0;
            n_r         <= 12'd0;
            kb_r        <= 8'd0;
            nb_r        <= 8'd0;
            shape_ok_r  <= 1'b0;
            half_ok_r   <= 1'b0;
            out_zp_r    <= 8'sd0;
            act_min_r   <= -8'sd128;
            act_max_r   <= 8'sd127;
            q_uni_r     <= 1'b0;
            zp_en_r     <= 1'b0;
            q_bias_r    <= 1'b0;
            mult_r      <= 32'sd0;
            shift_r     <= 6'sd0;
            oa_r        <= 10'sd0;
            ob_r        <= 10'sd0;
            kconst_r    <= 32'sd0;
            ld_stride_r <= 24'd0;
            c_stride_r  <= 24'd0;
            ew_rows_r   <= 10'd0;
            ew_cols_r   <= 12'd0;
            ew_cb_r     <= 8'd0;
            ew_mode_r   <= 3'd0;
            ew_ok_r     <= 1'b0;
            ew_xb_r     <= 13'd0;
            ew_xr_r     <= 13'd0;
            ew_xc_r     <= 1'b0;
            ew_yb_r     <= 13'd0;
            ew_yr_r     <= 13'd0;
            ew_yc_r     <= 1'b0;
            ew_yp_r     <= 1'b0;
        end
        else if (cmd_npu) begin
            case (f7)
                C_SET_SHAPE: begin
                    m_r        <= c_rs1[9:0];
                    k_r        <= sh_k[11:0];
                    n_r        <= sh_n[11:0];
                    kb_r       <= sh_kb[7:0];
                    nb_r       <= sh_nb[7:0];
                    shape_ok_r <= sh_ok;
                    half_ok_r  <= sh_ok && sh_half;
                end
                C_SET_QUANT: begin
                    out_zp_r  <= c_rs1[7:0];
                    act_min_r <= c_rs1[15:8];
                    act_max_r <= c_rs1[23:16];
                    q_uni_r   <= c_rs2[0];
                    zp_en_r   <= c_rs2[1];
                    q_bias_r  <= c_rs2[2];
                end
                C_SET_MULT: begin
                    mult_r  <= c_rs1;
                    shift_r <= c_rs2[5:0];
                end
                C_SET_ZP: begin
                    oa_r <= c_rs1[9:0];
                    ob_r <= c_rs2[9:0];
                end
                C_SET_KCONST: begin
                    kconst_r <= c_rs1;
                end
                C_SET_STRIDE: begin
                    ld_stride_r <= c_rs1[23:0];
                    c_stride_r  <= c_rs2[23:0];
                end
                C_SET_EWSHAPE: begin
                    ew_rows_r <= c_rs1[9:0];
                    ew_cols_r <= c_rs2[11:0];
                    ew_cb_r   <= (c_rs2[12:0] + 13'd15) >> 4;
                    ew_mode_r <= c_rs2[18:16];
                    ew_ok_r   <= ew_sh_ok;
                end
                C_SET_EWX: begin
                    ew_xb_r <= c_rs1[12:0];
                    ew_xr_r <= c_rs2[12:0];
                    ew_xc_r <= c_rs2[16];
                end
                C_SET_EWY: begin
                    ew_yb_r <= c_rs1[12:0];
                    ew_yr_r <= c_rs2[12:0];
                    ew_yc_r <= c_rs2[16];
                    ew_yp_r <= c_rs2[17];
                end
                default: begin
                end
            endcase
        end
    end

    // ==================================================================
    // Job parameters (S_PREP)
    // ==================================================================
    reg  [6:0]   job_r;                         // funct7 of the job
    reg          job_coh_r;                     // keep the D-cache coherent
    reg  [1:0]   ld_mode_r;
    reg  [11:0]  rd_rows_r, rd_rows_pad_r, rd_len_r;
    reg  [9:0]   rd_groups_r;
    reg  [23:0]  rd_stride_r;
    reg  [31:0]  coh_bytes_r;
    reg  [12:0]  a_base_r;                      // LOAD_A: first A word
    reg          ld_tab_r;                      // LOAD_A: write the EW table
    reg          ld_lane_r;                     //   rs2[6]: the lane tables too (a LUT slot load)
    reg          async_job_r;                   // LOAD_A / LOAD_B: asynchronous
    reg          ld_tset_r;                     // lane table set of the last table load
    reg          ew_tset_r;                     // EW_RUN: lane table set it reads
    reg          run_bank_r;                    // RUN: B / CT bank
    reg          ld_bank_r;                     // B / CT bank of the last LOAD_B
    reg          async_busy_r;                  // an async LOAD_B runs
    reg          async_rd_r;                    // its reader has finished
    reg          async_err_r;                   // its bus error, not yet reported
    reg          ew_toa_r;                      // EW_RUN: output to the A buffer (the job)
    reg          ew_thr_r;                      // EW_RUN: RSUM through the thresholds
    reg          run_db_r, run_half_r, run_cthi_r;   // RUN: drain behind, half, CT slot bit 1
    reg          run_wait_r;                    // RUN behind: complete when its drain is out
    reg          run_rbank_r;                   // RUN: R bank its drain reads
    reg          rbg_r;                         // a RUN computes in the background (rs2[9])
    reg          run_toa_r;                     // RUN rs2[10]: C rows to the A buffer
    reg  [12:0]  run_abase_r;                   // RUN rs2[28:16]: A word of A[0][0]
    reg          ctoa_r;                        // the core's output goes to A now
    reg          ew_rt_r, ew_rtb_r;             // EW_RUN to A rs2[7]: row terms to R bank rs2[8]
    reg          ew_rs_r;                       // EW_RUN to A rs2[9]: row sums to the EW row-sum RAM
    reg          ew_frs_r;                      // EW_RUN RSUM rs2[10]: sums from the row-sum RAM
    reg          rbg_half_r, rbg_cthi_r, rbg_bank_r, rbg_rbank_r;   // its drain: half, CT slot, R bank
    reg  [31:0]  rc_addr_r;                     // the last RUN's writer: C, stride, rows, N, NB
    reg  [23:0]  rc_stride_r;                   //   (taken at its S_EXEC: the writer may
    reg  [9:0]   rc_m_r;                        //   start at a hand-over while later jobs
    reg  [11:0]  rc_n_r;                        //   have set other values)
    reg  [7:0]   rc_nb_r;
    reg          run_hand_r;                    // the RUN behind handed its drain over
    reg          ld_rbank_r;                    // R bank the last LOAD_A writes
    reg          bg_rbank_r;                    // R bank of the drain behind
    reg          ld_cthi_r;                     // CT slot bit 1 of the last LOAD_B
    reg          ld_qhalf_r;                    // Q half of the LOAD_Q
    reg          bg_r;                          // a drain runs behind
    reg          bg_half_r;                     //   its C / Q half
    reg  [1:0]   bg_cts_r;                      //   its CT slot
    reg          bg_err_r;                      // its bus error, not yet reported
    reg  [14:0]  toa_addr_r;                    // its next 4-byte group
    reg  [14:0]  toa_row_r;                     // first group of its row
    reg  [9:0]   toa_cnt_r;                     // groups written in the row
    reg  [12:0]  toa_step_r;                    // its row step (A words), from the job
    reg  [9:0]   toa_len_r;                     // groups per row, from the job

    // rows / row length / stride of the job (combinational, from the command)
    reg  [11:0]  j_rows, j_rows_pad, j_len;

    // EW_RUN output row: C bytes, or the RSUM / STAT record (4 / 8 bytes)
    wire [11:0]  ew_n  = (ew_mode_r == 3'd2) ? 12'd4 :
                         (ew_mode_r == 3'd3) ? 12'd8 :
                         (ew_cols_r == 12'd0) ? 12'd2048 : ew_cols_r;
    wire [7:0]   ew_nb = (ew_mode_r == 3'd2 || ew_mode_r == 3'd3) ? 8'd1 : ew_cb_r;
    reg  [9:0]   j_groups;
    reg  [23:0]  j_stride;
    reg  [1:0]   j_mode;

    always @(*) begin
        j_mode     = LD_A;
        j_rows     = {2'b0, m_r};
        j_rows_pad = {2'b0, m_r};
        j_len      = k_r;
        j_groups   = {kb_r, 2'b00};
        j_stride   = ld_stride_r;
        case (job_r)
            C_LOAD_B: begin
                if (c_rs2[1]) begin             // K rows of N
                    j_mode     = LD_KXN;
                    j_rows     = k_r;
                    j_rows_pad = {kb_r, 4'b0000};
                    j_len      = n_r;
                    j_groups   = {nb_r, 2'b00};
                end
                else begin                      // N rows of K
                    j_mode     = LD_NXK;
                    j_rows     = n_r;
                    j_rows_pad = {nb_r, 4'b0000};
                    j_len      = k_r;
                    j_groups   = {kb_r, 2'b00};
                end
            end
            C_LOAD_Q: begin
                j_mode     = LD_Q;
                j_rows     = n_r;
                j_rows_pad = n_r;
                j_len      = c_rs2[1] ? 12'd4 : 12'd16;   // bias only / record
                j_groups   = c_rs2[1] ? 10'd1 : 10'd4;
                j_stride   = 24'd0;
            end
            C_RUN: begin                        // the C range: M rows of N
                j_rows   = {2'b0, m_r};
                j_len    = n_r;
                j_stride = (c_stride_r == 24'd0) ? {12'd0, n_r} : c_stride_r;
            end
            C_EW_RUN: begin                     // the out range: R rows of ew_n bytes
                j_rows   = {2'b0, ew_rows_r};
                j_len    = ew_n;
                j_stride = (c_stride_r == 24'd0) ? {12'd0, ew_n} : c_stride_r;
            end
            default: begin
            end
        endcase
    end

    // bytes of the range: (rows - 1) * stride + len, or rows * len if dense
    // (from the registered job parameters: product in S_SPAN, sum in S_SPN2)
    reg  [35:0] span_mul_r;
    wire        span_dense = (rd_stride_r == 24'd0);
    wire [35:0] span_mul   = span_dense ? rd_rows_r * rd_len_r : (rd_rows_r - 1'b1) * rd_stride_r;
    wire [35:0] j_span     = span_mul_r + (span_dense ? 36'd0 : {24'd0, rd_len_r});

    // ==================================================================
    // Units
    // ==================================================================
    // control pulses
    reg          coh_start_r, rd_start_r, core_start_r, ow_start_r, ow2_start_r;
    reg          core_init_r, core_drain_r;
    reg  [31:0]  job_addr_r;
    reg          rd_seen_r, core_seen_r, ow_seen_r, ow2_seen_r, bus_err_r;
    // EW_RUN in the background (rs2[6]): runs on after the command
    reg          ewbg_r;                        // it runs
    reg          ewbg_ewd_r, ewbg_owd_r;        // its core / writer finished
    reg          ewbg_err_r;                    // its bus error, not yet reported
    reg          ew_toa_job_r;                  // the EW_RUN job writes to A (wait)

    wire         coh_busy, coh_done;
    wire         rd_busy, rd_done, rd_error;
    wire [1:0]   rd_resp;
    wire         ld_idle;
    wire         core_busy, core_done, core_hand;
    wire         ow_busy, ow_done, ow_error;     // u_ow: GemmCore results
    wire         ow2_busy, ow2_done, ow2_error;  // u_ow2: EwCore results

    // reader <-> loader
    wire         g_valid, g_row_last, g_pad_row;
    wire [31:0]  g_data;
    wire [11:0]  g_row;
    wire [9:0]   g_idx;

    // loader -> core buffers
    wire         a_we, q_we, r_we, ct_rd_en;
    wire [14:0]  a_waddr;
    wire [31:0]  a_wdata, r_wdata;
    wire [3:0]   b_we, ct_we;
    wire [8:0]   b_waddr;
    wire [15:0]  b_wbe;
    wire [511:0] b_wdata;
    wire [10:0]  q_waddr;
    wire [69:0]  q_wdata;
    wire [6:0]   ct_waddr, ct_raddr;
    wire [127:0] ct_wdata, ct_rdata;
    wire [9:0]   r_waddr;

    // core -> u_ow, EW core -> u_ow2
    wire         out_ready, ow2_in_ready;
    wire         core_out_valid, ew_out_valid;
    wire [31:0]  core_out_data, ew_out_data;
    wire         ew_out_valid2;
    wire [31:0]  ew_out_data2;

    // EW core
    reg          ew_start_r, ew_seen_r;
    wire         ew_busy, ew_done;
    wire         ew_rd_en, ew_rd_gnt;
    wire [12:0]  ew_rd_addr;
    wire [127:0] ew_rdata;
    wire         ew_job = (job_r == C_EW_RUN);

    // A writes: the loader's (A buffer at a_base_r; the EW table goes to the
    // LUT), or an EW_RUN's output (ew_toa_r) or a RUN's C rows (ctoa_r).
    // The output goes first (GemmCore port a_*, one or two banks); the
    // loader's writes wait in a skid (SK_D words) and go in the same cycle
    // when their bank is free (port l_*). The reader stops its groups
    // (g_hold) while the skid holds SK_HOLD or more (room for the groups
    // already on their way). Before, the loader went first and alone: an
    // async LOAD_A beside an EW_RUN to A halved the EW_RUN.
    localparam   SK_D    = 8,
                 SK_HOLD = 4;
    reg  [14:0]  sk_addr [0:SK_D-1];
    reg  [31:0]  sk_data [0:SK_D-1];
    reg  [2:0]   sk_wp_r, sk_rp_r;
    reg  [3:0]   sk_cnt_r;
    wire         ld_a_in     = a_we && !ld_tab_r;                  // a loader A write
    wire         toa_we      = (ew_toa_r && ew_out_valid) || (ctoa_r && core_out_valid);
    // two words at an even position (rows start at bank 0 and are 4 ew_nb
    // words: a pair stays in one A row and never crosses the row's end)
    wire         toa_we2     = toa_we && !ctoa_r && ew_out_valid2 && !toa_cnt_r[0];
    // the skid's head beside the output's write when its bank is free (the
    // output takes one bank, or two: toa_we2)
    wire [1:0]   sk_bank     = sk_addr[sk_rp_r][1:0];
    wire [1:0]   toa_bank1   = toa_addr_r[1:0] + 2'd1;
    wire         sk_clash    = toa_we && ((sk_bank == toa_addr_r[1:0]) || (toa_we2 && (sk_bank == toa_bank1)));
    wire         ld_a_we     = (sk_cnt_r != 4'd0) && !sk_clash;
    wire         sk_hold     = (sk_cnt_r >= SK_HOLD);
    wire         sk_empty    = (sk_cnt_r == 4'd0);

    always @(posedge clk) begin
        if (ld_a_in) begin
            sk_addr[sk_wp_r] <= a_waddr + {a_base_r, 2'b00};
            sk_data[sk_wp_r] <= a_wdata;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sk_wp_r  <= 3'd0;
            sk_rp_r  <= 3'd0;
            sk_cnt_r <= 4'd0;
        end
        else begin
            if (ld_a_in) sk_wp_r <= sk_wp_r + 3'd1;
            if (ld_a_we) sk_rp_r <= sk_rp_r + 3'd1;
            sk_cnt_r <= sk_cnt_r + {3'd0, ld_a_in} - {3'd0, ld_a_we};
        end
    end
    wire [31:0]  core_a_data = ctoa_r ? core_out_data : ew_out_data;

    // EW_RUN to A with rs2[7]: each row's sum of its C bytes, times ob (the
    // A-side row term, as the loader makes it), to R row m of bank rs2[8]:
    // the rows become a GEMM A operand without a LOAD_A. Three stages: the
    // written bytes and their column mask (rt_*1), the masked sum into the
    // row's total (rt_acc_r; rt_psum_r at the row's end), times ob (rt_prod_r)
    // then the R write (the loader's go first). Rows of >= 64 bytes (the
    // driver's use: 125): a row's write is out before the next row ends.
    reg  signed [19:0] rt_acc_r, rt_psum_r;
    reg  signed [31:0] rt_prod_r;
    reg  [9:0]   rt_row_r, rt_prow_r;
    reg  signed [9:0] rt_ob_r;                  // ob at the job's start (SET_ZP may change meanwhile)
    reg          rt_pend_r, rt_ps_r;            // a product to write / a sum to multiply
    reg  [63:0]  rt_b1_r;                       // stage 1: the bytes written this cycle
    reg  [7:0]   rt_m1_r;                       //          their mask (column < C)
    reg          rt_v1_r, rt_e1_r;              //          valid, the row's last write
    wire [12:0]  rt_cols = (ew_cols_r == 12'd0) ? 13'd2048 : {1'b0, ew_cols_r};
    wire         rt_on   = (ew_rt_r || ew_rs_r) && ew_toa_r && toa_we;
    reg          rsw_we_r;                      // row sum to the EW row-sum RAM (rs2[9])
    reg  [9:0]   rsw_addr_r;
    reg  [19:0]  rsw_data_r;
    // the row-sum stages still at work: the next EW_RUN waits in S_PREP (its
    // flags and row count would change under them)
    wire         rt_busy = rt_v1_r || rt_ps_r || rsw_we_r;
    wire [12:0]  rt_rem  = rt_cols - {1'b0, toa_cnt_r, 2'b00};   // columns left from this group
    wire         rt_end  = toa_we2 ? (toa_cnt_r + 10'd2 == toa_len_r) : (toa_cnt_r + 10'd1 == toa_len_r);
    // stage 2: the masked sum of the 8 bytes (a tree)
    wire signed [8:0]  rt_s0 = (rt_m1_r[0] ? $signed(rt_b1_r[ 7: 0]) : 9'sd0) + (rt_m1_r[1] ? $signed(rt_b1_r[15: 8]) : 9'sd0);
    wire signed [8:0]  rt_s1 = (rt_m1_r[2] ? $signed(rt_b1_r[23:16]) : 9'sd0) + (rt_m1_r[3] ? $signed(rt_b1_r[31:24]) : 9'sd0);
    wire signed [8:0]  rt_s2 = (rt_m1_r[4] ? $signed(rt_b1_r[39:32]) : 9'sd0) + (rt_m1_r[5] ? $signed(rt_b1_r[47:40]) : 9'sd0);
    wire signed [8:0]  rt_s3 = (rt_m1_r[6] ? $signed(rt_b1_r[55:48]) : 9'sd0) + (rt_m1_r[7] ? $signed(rt_b1_r[63:56]) : 9'sd0);
    wire signed [10:0] rt_add = (rt_s0 + rt_s1) + (rt_s2 + rt_s3);
    wire         rt_we   = rt_pend_r && !r_we;                 // the loader's R writes go first
    wire signed [31:0] rt_wdata = rt_prod_r;
    wire         lut_we      = a_we && ld_tab_r;
    // TCOPY (table copy): a LUT slot (words 1024 s ..) to a lane table set,
    // in the background (after the loads before it). Port B of the LUT reads word i
    // (cp_i_r), its data comes a cycle later (lutb_q) and goes out as a
    // table write at lane word i (no LUT write). Holds the LUT and the set
    // (resource table), so no loader table write meets it.
    reg          cp_on_r, cp_v1_r, cp_t2_r, cp_set_r, cp_busy_r;
    reg  [3:0]   cp_src_r;
    reg  [9:0]   cp_i_r, cp_end_r, cp_a1_r;
    wire [31:0]  lutb_q;
    // the table writes one cycle later (a register: they fan out to every
    // lane's tables); a job reads the table several cycles after its load
    reg          lut_we_r, lut_wset_r, lut_lane_r, lut_ram_r;
    reg  [13:0]  lut_waddr_r;
    reg  [31:0]  lut_wdata_r;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lut_we_r    <= 1'b0;
            lut_wset_r  <= 1'b0;
            lut_lane_r  <= 1'b0;
            lut_ram_r   <= 1'b0;
            lut_waddr_r <= 14'd0;
            lut_wdata_r <= 32'd0;
        end
        else if (cp_v1_r) begin                 // the copy (holds the LUT: no loader table write)
            lut_we_r    <= 1'b1;
            lut_wset_r  <= cp_set_r;
            lut_lane_r  <= 1'b0;
            lut_ram_r   <= 1'b0;
            lut_waddr_r <= {4'd0, cp_a1_r};
            lut_wdata_r <= lutb_q;
        end
        else begin
            lut_we_r    <= lut_we;
            lut_wset_r  <= ld_tset_r;
            lut_lane_r  <= ld_lane_r;
            lut_ram_r   <= 1'b1;
            lut_waddr_r <= a_waddr[13:0] + {a_base_r[11:0], 2'b00};   // from word 4 rs2[28:16]
            lut_wdata_r <= a_wdata;
        end
    end


    // writer <-> vector writer
    wire         wcmd_valid, wcmd_ready, wsrc_valid, wsrc_ready;
    wire [31:0]  wcmd_addr, wcmd_count, wsrc_data;
    wire [3:0]   wsrc_keep;
    wire         vw_done, vw_illegal;
    // the two row writers on the one vector writer
    wire         o1_wcmd_valid, o1_wcmd_ready, o1_wsrc_valid, o1_wsrc_ready;
    wire [31:0]  o1_wcmd_addr, o1_wcmd_count, o1_wsrc_data;
    wire [3:0]   o1_wsrc_keep;
    wire         o2_wcmd_valid, o2_wcmd_ready, o2_wsrc_valid, o2_wsrc_ready;
    wire [31:0]  o2_wcmd_addr, o2_wcmd_count, o2_wsrc_data;
    wire [3:0]   o2_wsrc_keep;
    wire         o1_wdone, o2_wdone, o1_idle, o2_idle, o1_rsp_valid, o2_rsp_valid;

    // vector writer / reader <-> AXI master
    wire         rd_req_valid, rd_req_ready, rd_idle;
    wire [31:0]  rd_req_byte_addr;
    wire [7:0]   rd_req_beat_count;
    wire         rd_payload_valid, rd_burst_done, rd_burst_error;
    wire [31:0]  rd_payload_data;
    wire [1:0]   rd_burst_resp_code;
    wire         wr_cmd_valid, wr_cmd_ready;
    wire [31:0]  wr_cmd_byte_addr;
    wire [7:0]   wr_cmd_beat_count;
    wire         wr_data_valid, wr_data_ready, wr_last;
    wire [31:0]  wr_data;
    wire [3:0]   wr_strb;
    wire         wr_rsp_valid, wr_rsp_error, wr_idle;
    wire [1:0]   wr_rsp_code;

    NPU_CohMaint u_coh (
        // Global
        .clk                (clk),
        .rst_n              (rst_n),

        // Job
        .start              (coh_start_r),
        .addr               (job_addr_r),
        .byte_count         (coh_bytes_r),
        .flush              (job_r == C_RUN || job_r == C_FLUSH),  // RUN / FLUSH: write back + invalidate
        .busy               (coh_busy),
        .done               (coh_done),

        // Coherence port to the CPU's D-cache
        .coh_req_valid      (coh_req_valid),
        .coh_req_flush      (coh_req_flush),
        .coh_req_addr       (coh_req_addr),
        .coh_req_ack        (coh_req_ack)
    );

    NPU_TileReader u_rd (
        // Global
        .clk                (clk),
        .rst_n              (rst_n),

        // Job
        .start              (rd_start_r),
        .cfg_addr           (job_addr_r),
        .cfg_rows           (rd_rows_r),
        .cfg_rows_pad       (rd_rows_pad_r),
        .cfg_len            (rd_len_r),
        .cfg_groups         (rd_groups_r),
        .cfg_stride         (rd_stride_r),
        .busy               (rd_busy),
        .done               (rd_done),
        .error              (rd_error),
        .resp               (rd_resp),

        // Group stream to the loader
        .g_hold             (sk_hold),                    // the A write skid is full
        .g_valid            (g_valid),
        .g_data             (g_data),
        .g_row              (g_row),
        .g_idx              (g_idx),
        .g_row_last         (g_row_last),
        .g_pad_row          (g_pad_row),

        // AXI master: read requests
        .rd_req_valid       (rd_req_valid),
        .rd_req_ready       (rd_req_ready),
        .rd_req_byte_addr   (rd_req_byte_addr),
        .rd_req_beat_count  (rd_req_beat_count),

        // AXI master: read responses
        .rd_payload_valid   (rd_payload_valid),
        .rd_payload_data    (rd_payload_data),
        .rd_burst_done      (rd_burst_done),
        .rd_burst_error     (rd_burst_error),
        .rd_burst_resp_code (rd_burst_resp_code),
        .rd_idle            (rd_idle)
    );

    NPU_TileLoader u_ld (
        // Global
        .clk                (clk),
        .rst_n              (rst_n),

        // Job
        .start              (rd_start_r),                 // with the reader
        .cfg_mode           (ld_mode_r),
        .cfg_kb             (kb_r),
        .cfg_rows           (rd_rows_r),
        .cfg_oa             (oa_r),
        .cfg_ob             (ob_r),
        .cfg_kconst         (kconst_r),
        .idle               (ld_idle),

        // Group stream from the reader
        .g_valid            (g_valid),
        .g_data             (g_data),
        .g_row              (g_row),
        .g_idx              (g_idx),
        .g_row_last         (g_row_last),
        .g_pad_row          (g_pad_row),

        // A buffer
        .a_we               (a_we),
        .a_waddr            (a_waddr),
        .a_wdata            (a_wdata),

        // B buffer
        .b_we               (b_we),
        .b_waddr            (b_waddr),
        .b_wbe              (b_wbe),
        .b_wdata            (b_wdata),

        // Q buffer (bias, mult, shift)
        .q_we               (q_we),
        .q_waddr            (q_waddr),
        .q_wdata            (q_wdata),

        // CT buffer (column zero-point term)
        .ct_we              (ct_we),
        .ct_waddr           (ct_waddr),
        .ct_wdata           (ct_wdata),
        .ct_rd_en           (ct_rd_en),
        .ct_raddr           (ct_raddr),
        .ct_rdata           (ct_rdata),

        // R buffer (row zero-point term)
        .r_we               (r_we),
        .r_waddr            (r_waddr),
        .r_wdata            (r_wdata)
    );

    NPU_GemmCore u_core (
        // Global
        .clk                (clk),
        .rst_n              (rst_n),

        // Job
        .start              (core_start_r),
        .cfg_m              (m_r),
        .cfg_kb             (kb_r),
        .cfg_nb             (nb_r),
        .cfg_init           (core_init_r),
        .cfg_drain          (core_drain_r),
        .cfg_abase          (run_abase_r),
        .cfg_bbank          (run_bank_r),
        .cfg_ctslot         ({run_cthi_r, run_bank_r}),
        .cfg_db             (run_db_r),
        .cfg_half           (run_half_r),
        .cfg_rbank          (run_rbank_r),
        .dr_free            (!bg_r),
        .hand               (core_hand),
        .d_active           (),
        .busy               (core_busy),
        .done               (core_done),

        // Requantization
        .cfg_out_zp         (out_zp_r),
        .cfg_act_min        (act_min_r),
        .cfg_act_max        (act_max_r),
        .cfg_q_uni          (q_uni_r),
        .cfg_q_bias         (q_bias_r),
        .cfg_mult           (mult_r),
        .cfg_shift          (shift_r),
        .cfg_zp             (zp_en_r),

        // A buffer
        .a_we               (toa_we),
        .a_waddr            (toa_addr_r),
        .a_wdata            (core_a_data),
        .a_we2              (toa_we2),
        .a_wdata2           (ew_out_data2),
        .l_we               (ld_a_we),                    // the loader's (skid head), beside
        .l_waddr            (sk_addr[sk_rp_r]),
        .l_wdata            (sk_data[sk_rp_r]),

        // B buffer (bank of the load)
        .b_we               (b_we),
        .b_waddr            ({ld_bank_r, b_waddr}),
        .b_wbe              (b_wbe),
        .b_wdata            (b_wdata),

        // Q buffer (bias, mult, shift)
        .q_we               (q_we),
        .q_waddr            (q_waddr | {ld_qhalf_r, 10'd0}),   // Q half: channel + 1024
        .q_wdata            (q_wdata),

        // CT buffer (column zero-point term, bank of the load)
        .ct_we              (ct_we),
        .ct_waddr           ({ld_cthi_r, ld_bank_r, ct_waddr}),
        .ct_wdata           (ct_wdata),
        .ct_rd_en           (ct_rd_en),
        .ct_raddr           ({ld_cthi_r, ld_bank_r, ct_raddr}),
        .ct_rdata           (ct_rdata),

        // R buffer (row zero-point term)
        .r_we               (r_we || rt_we),
        .r_waddr            (r_we ? (r_waddr | {ld_rbank_r, 9'd0})       // R bank: rows 512..
                                  : (rt_prow_r | {ew_rtb_r, 9'd0})),
        .r_wdata            (r_we ? r_wdata : rt_wdata),

        // A buffer read by the EW core
        .ew_rd_en           (ew_rd_en),
        .ew_rd_gnt          (ew_rd_gnt),
        .ew_rd_addr         (ew_rd_addr),
        .ew_rdata           (ew_rdata),

        // Result stream to the writer
        .out_valid          (core_out_valid),
        .out_ready          (ctoa_r ? 1'b1 : out_ready),
        .out_data           (core_out_data)
    );

    NPU_EwCore u_ew (
        // Global
        .clk                (clk),
        .rst_n              (rst_n),

        // Job
        .start              (ew_start_r),
        .cfg_mode           (ew_mode_r),
        .cfg_rows           (ew_rows_r),
        .cfg_cols           (ew_cols_r),
        .cfg_cb             (ew_cb_r),
        .cfg_x_base         (ew_xb_r),
        .cfg_x_rstep        (ew_xr_r),
        .cfg_x_cstep        (ew_xc_r),
        .cfg_y_base         (ew_yb_r),
        .cfg_y_rstep        (ew_yr_r),
        .cfg_y_cstep        (ew_yc_r),
        .cfg_y_prm          (ew_yp_r),
        .cfg_thr            (ew_thr_r),
        .cfg_frs            (ew_frs_r),
        .cfg_tset           (ew_tset_r),
        .busy               (ew_busy),
        .done               (ew_done),

        // LUT write (LOAD_A to the table, or TCOPY)
        .lut_we             (lut_we_r),
        .lut_waddr          (lut_waddr_r),
        .lut_wdata          (lut_wdata_r),
        .lut_wset           (lut_wset_r),
        .lut_lane           (lut_lane_r),
        .lut_ram            (lut_ram_r),
        // TCOPY: LUT port B reads the slot
        .lutb_ren           (cp_on_r),
        .lutb_raddr         ({cp_src_r, cp_i_r}),
        .lutb_q             (lutb_q),

        // Row-sum RAM (EW_RUN to A rs2[9])
        .rs_we              (rsw_we_r),
        .rs_waddr           (rsw_addr_r),
        .rs_wdata           (rsw_data_r),

        // A buffer read port
        .a_rd_en            (ew_rd_en),
        .a_rd_gnt           (ew_rd_gnt),
        .a_rd_addr          (ew_rd_addr),
        .a_rdata            (ew_rdata),

        // Result stream to the writer
        .out_valid          (ew_out_valid),
        .out_ready          (ew_toa_r ? 1'b1 : ow2_in_ready),
        .out_data           (ew_out_data),
        .out_valid2         (ew_out_valid2),
        .out_ready2         (ew_toa_r && !toa_cnt_r[0]),
        .out_data2          (ew_out_data2)
    );

    // GemmCore results
    NPU_OutWriter u_ow (
        // Global
        .clk                (clk),
        .rst_n              (rst_n),

        // Job
        .start              (ow_start_r),
        .cfg_addr           (rc_addr_r),                  // the RUN's (taken at its S_EXEC)
        .cfg_stride         (rc_stride_r),                // C row stride
        .cfg_rows           ({1'b0, rc_m_r}),
        .cfg_n              (rc_n_r),
        .cfg_nb             (rc_nb_r),
        .busy               (ow_busy),
        .done               (ow_done),
        .error              (ow_error),

        // Result stream from the core
        .in_valid           (core_out_valid && !ctoa_r),
        .in_ready           (out_ready),
        .in_data            (core_out_data),

        // Vector writer (through the row arbiter below)
        .wcmd_valid         (o1_wcmd_valid),
        .wcmd_ready         (o1_wcmd_ready),
        .wcmd_addr          (o1_wcmd_addr),
        .wcmd_count         (o1_wcmd_count),
        .wsrc_valid         (o1_wsrc_valid),
        .wsrc_ready         (o1_wsrc_ready),
        .wsrc_data          (o1_wsrc_data),
        .wsrc_keep          (o1_wsrc_keep),
        .wdone              (o1_wdone),
        .wdone_bad          (vw_illegal),

        // its own write responses
        .wr_idle            (o1_idle),
        .wr_rsp_valid       (o1_rsp_valid),
        .wr_rsp_error       (wr_rsp_error)
    );

    // EwCore results (to memory; EW_RUN to A writes the A buffer instead)
    NPU_OutWriter u_ow2 (
        // Global
        .clk                (clk),
        .rst_n              (rst_n),

        // Job
        .start              (ow2_start_r),
        .cfg_addr           (job_addr_r),
        .cfg_stride         (rd_stride_r),                // row stride
        .cfg_rows           ({1'b0, ew_rows_r}),
        .cfg_n              (ew_n),
        .cfg_nb             (ew_nb),
        .busy               (ow2_busy),
        .done               (ow2_done),
        .error              (ow2_error),

        // Result stream from the EW core
        .in_valid           (ew_out_valid && !ew_toa_r),
        .in_ready           (ow2_in_ready),
        .in_data            (ew_out_data),

        // Vector writer (through the row arbiter below)
        .wcmd_valid         (o2_wcmd_valid),
        .wcmd_ready         (o2_wcmd_ready),
        .wcmd_addr          (o2_wcmd_addr),
        .wcmd_count         (o2_wcmd_count),
        .wsrc_valid         (o2_wsrc_valid),
        .wsrc_ready         (o2_wsrc_ready),
        .wsrc_data          (o2_wsrc_data),
        .wsrc_keep          (o2_wsrc_keep),
        .wdone              (o2_wdone),
        .wdone_bad          (vw_illegal),

        // its own write responses
        .wr_idle            (o2_idle),
        .wr_rsp_valid       (o2_rsp_valid),
        .wr_rsp_error       (wr_rsp_error)
    );

    // ---- row arbiter: one row (vector writer command) at a time, from the
    // writer that asked (alternating when both ask); a row is its owner's
    // from the command to the writer's done
    reg          vw_act_r, vw_own_r, vw_last_r;
    wire         vw_pick = (o1_wcmd_valid && o2_wcmd_valid) ? !vw_last_r : o2_wcmd_valid;
    wire         vw_sel  = vw_act_r ? vw_own_r : vw_pick;
    assign wcmd_valid    = !vw_act_r && (vw_sel ? o2_wcmd_valid : o1_wcmd_valid);
    assign wcmd_addr     = vw_sel ? o2_wcmd_addr  : o1_wcmd_addr;
    assign wcmd_count    = vw_sel ? o2_wcmd_count : o1_wcmd_count;
    assign o1_wcmd_ready = !vw_act_r && !vw_sel && wcmd_ready;
    assign o2_wcmd_ready = !vw_act_r &&  vw_sel && wcmd_ready;
    assign wsrc_valid    = vw_act_r && (vw_own_r ? o2_wsrc_valid : o1_wsrc_valid);
    assign wsrc_data     = vw_own_r ? o2_wsrc_data : o1_wsrc_data;
    assign wsrc_keep     = vw_own_r ? o2_wsrc_keep : o1_wsrc_keep;
    assign o1_wsrc_ready = vw_act_r && !vw_own_r && wsrc_ready;
    assign o2_wsrc_ready = vw_act_r &&  vw_own_r && wsrc_ready;
    assign o1_wdone      = vw_done && !vw_own_r;
    assign o2_wdone      = vw_done &&  vw_own_r;

    // ---- write responses come in burst order: the owner of each burst goes
    // into a FIFO at its command and comes out with its response
    reg          wo_q [0:7];
    reg  [3:0]   wo_wp_r, wo_rp_r;
    reg  [3:0]   wo_n1_r, wo_n2_r;                 // bursts not yet answered, per writer
    wire         wo_push = wr_cmd_valid && wr_cmd_ready;
    wire         wo_own  = wo_q[wo_rp_r[2:0]];
    assign o1_rsp_valid  = wr_rsp_valid && !wo_own;
    assign o2_rsp_valid  = wr_rsp_valid &&  wo_own;
    assign o1_idle       = (wo_n1_r == 4'd0);
    assign o2_idle       = (wo_n2_r == 4'd0);

    always @(posedge clk) begin
        if (wo_push) wo_q[wo_wp_r[2:0]] <= vw_own_r;
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            vw_act_r  <= 1'b0;
            vw_own_r  <= 1'b0;
            vw_last_r <= 1'b0;
            wo_wp_r   <= 4'd0;
            wo_rp_r   <= 4'd0;
            wo_n1_r   <= 4'd0;
            wo_n2_r   <= 4'd0;
        end
        else begin
            if (wcmd_valid && wcmd_ready) begin
                vw_act_r  <= 1'b1;
                vw_own_r  <= vw_sel;
                vw_last_r <= vw_sel;
            end
            else if (vw_done) begin
                vw_act_r  <= 1'b0;
            end
            if (wo_push)      wo_wp_r <= wo_wp_r + 1'b1;
            if (wr_rsp_valid) wo_rp_r <= wo_rp_r + 1'b1;
            wo_n1_r <= wo_n1_r + {3'd0, wo_push && !vw_own_r} - {3'd0, o1_rsp_valid};
            wo_n2_r <= wo_n2_r + {3'd0, wo_push &&  vw_own_r} - {3'd0, o2_rsp_valid};
        end
    end

    NPU_VectorWriter u_vw (
        // Global
        .clk                (clk),
        .rst_n              (rst_n),

        // Command
        .cmd_valid          (wcmd_valid),
        .cmd_ready          (wcmd_ready),
        .cmd_dst_byte_addr  (wcmd_addr),
        .cmd_byte_count     (wcmd_count),

        // Source stream
        .src_valid          (wsrc_valid),
        .src_ready          (wsrc_ready),
        .src_data           (wsrc_data),
        .src_keep           (wsrc_keep),

        // Write bursts
        .wr_cmd_valid       (wr_cmd_valid),
        .wr_cmd_ready       (wr_cmd_ready),
        .wr_cmd_byte_addr   (wr_cmd_byte_addr),
        .wr_cmd_beat_count  (wr_cmd_beat_count),
        .wr_data_valid      (wr_data_valid),
        .wr_data_ready      (wr_data_ready),
        .wr_data            (wr_data),
        .wr_strb            (wr_strb),
        .wr_last            (wr_last),

        // Completion (data out; the responses go to NPU_OutWriter)
        .done               (vw_done),
        .done_illegal       (vw_illegal)
    );

    AXI4_Master_Interface u_axi (
        // Global
        .clk                (clk),
        .rst_n              (rst_n),

        // AXI AW
        .AWID               (),                           // fixed 0, port not used
        .AWADDR             (M_AXI_AWADDR),
        .AWLEN              (M_AXI_AWLEN),
        .AWSIZE             (M_AXI_AWSIZE),
        .AWBURST            (M_AXI_AWBURST),
        .AWVALID            (M_AXI_AWVALID),
        .AWREADY            (M_AXI_AWREADY),

        // AXI W
        .WDATA              (M_AXI_WDATA),
        .WSTRB              (M_AXI_WSTRB),
        .WLAST              (M_AXI_WLAST),
        .WVALID             (M_AXI_WVALID),
        .WREADY             (M_AXI_WREADY),

        // AXI B
        .BID                (4'd0),                       // no BID port on the NPU
        .BRESP              (M_AXI_BRESP),
        .BVALID             (M_AXI_BVALID),
        .BREADY             (M_AXI_BREADY),

        // AXI AR
        .ARID               (),                           // fixed 0, port not used
        .ARADDR             (M_AXI_ARADDR),
        .ARLEN              (M_AXI_ARLEN),
        .ARSIZE             (M_AXI_ARSIZE),
        .ARBURST            (M_AXI_ARBURST),
        .ARVALID            (M_AXI_ARVALID),
        .ARREADY            (M_AXI_ARREADY),

        // AXI R
        .RID                (M_AXI_RID),
        .RDATA              (M_AXI_RDATA),
        .RRESP              (M_AXI_RRESP),
        .RLAST              (M_AXI_RLAST),
        .RVALID             (M_AXI_RVALID),
        .RREADY             (M_AXI_RREADY),

        // Read requests (CEB is active low)
        .CEB                (~rd_req_valid),
        .rd_req_byte_addr   (rd_req_byte_addr),
        .rd_req_beat_count  (rd_req_beat_count),
        .rd_req_ready       (rd_req_ready),
        .rd_idle            (rd_idle),

        // Read responses
        .rd_payload_valid   (rd_payload_valid),
        .rd_payload_data    (rd_payload_data),
        .rd_burst_done      (rd_burst_done),
        .rd_burst_error     (rd_burst_error),
        .rd_burst_resp_code (rd_burst_resp_code),

        // Sticky status, not used: the units report their own
        .BusStall           (),
        .ResponseError      (),
        .ResponseCode       (),

        // Write bursts
        .wr_cmd_valid       (wr_cmd_valid),
        .wr_cmd_ready       (wr_cmd_ready),
        .wr_cmd_byte_addr   (wr_cmd_byte_addr),
        .wr_cmd_beat_count  (wr_cmd_beat_count),
        .wr_data_valid      (wr_data_valid),
        .wr_data_ready      (wr_data_ready),
        .wr_data            (wr_data),
        .wr_strb            (wr_strb),
        .wr_last            (wr_last),
        .wr_rsp_valid       (wr_rsp_valid),
        .wr_rsp_error       (wr_rsp_error),
        .wr_rsp_code        (wr_rsp_code),
        .wr_idle            (wr_idle)
    );

    // ==================================================================
    // Top FSM
    // ==================================================================
    wire is_load  = (job_r == C_LOAD_A) || (job_r == C_LOAD_B) || (job_r == C_LOAD_Q);
    wire is_cache = (job_r == C_CLEAN) || (job_r == C_FLUSH);
    wire is_sync  = (job_r == C_SYNC);
    wire is_tcp   = (job_r == C_TCOPY);
    wire coh_need = job_coh_r && (coh_bytes_r != 32'd0);
    // in S_PREP: refuse the job; a RUN with drain behind needs the shape to
    // fit half a C (M * NB <= 512) and half a Q (NB <= 64). From rs2 (stable
    // for the command): run_db_r is only latched in S_PREP.
    wire run_db_now = (job_r == C_RUN) && c_rs2[4] && (c_rs2[2:1] == 2'b11);
    // R bank 1 (LOAD_A rs2[3], RUN rs2[8]) holds rows 512.. of bank 0: M <= 512
    wire rbank_bad = (m_r > 10'd512) &&
                     (((job_r == C_LOAD_A) && !c_rs2[1] && c_rs2[3]) || ((job_r == C_RUN) && c_rs2[8]));
    wire run_toa_bad = (job_r == C_RUN) && c_rs2[10] && (c_rs2[4] || !c_rs2[2]);
    wire prep_bad = ew_job ? !ew_ok_r : is_tcp ? 1'b0 : run_toa_bad ||
                    ((!is_cache && !is_sync && !shape_ok_r) || (run_db_now && !half_ok_r) || rbank_bad);
    // ---------------- resource table (S_PREP hold) ----------------
    // A job may start while background work runs (an async load, a drain
    // behind) unless they collide on a resource: the job writes what the
    // background reads or writes, reads what it writes, or both need the
    // same unit. Units (exclusive): the reader / loader, GemmCore compute,
    // EwCore, OutWriter. State: the A buffer words (one bit: an async LOAD_A
    // writes them; a job with rs2[2] "beside" promises other words), B bank
    // b, CT slot s, C half h, Q half h, R bank r (both for M > 512), lane
    // table set t, the 64 KiB LUT. Cache commands wait for all background
    // work.
    localparam integer RS_LDR = 0, RS_CORE = 1, RS_EWC = 2, RS_WR = 3, RS_A = 4,
                       RS_BB = 5, RS_CT = 7, RS_CH = 11, RS_QH = 13, RS_RB = 15,
                       RS_TS = 17, RS_LUT = 19, RS_WR2 = 20, RS_TOA = 21, RS_N = 22;
    reg  [RS_N-1:0] j_ex, j_rd, j_wr;                // the job in S_PREP
    reg  [RS_N-1:0] as_ex_r, as_rd_r, as_wr_r;       // the async load
    reg  [RS_N-1:0] bg_ex, bg_rd;                    // the drain behind
    reg  [RS_N-1:0] ew_ex_r, ew_rd_r, ew_wr_r;       // the EW_RUN in the background
    reg  [RS_N-1:0] rb_ex_r, rb_rd_r, rb_wr_r;       // the RUN in the background
    wire            m_big = (m_r > 10'd512);         // R rows in both banks

    always @(*) begin
        j_ex = {RS_N{1'b0}};
        j_rd = {RS_N{1'b0}};
        j_wr = {RS_N{1'b0}};
        case (job_r)
            C_LOAD_A: begin
                j_ex[RS_LDR] = 1'b1;
                if (c_rs2[1]) begin                  // the EW table
                    j_wr[RS_TS + c_rs2[4]] = 1'b1;
                    j_wr[RS_LUT]           = 1'b1;
                end
                else begin
                    if (!c_rs2[5]) j_wr[RS_A] = 1'b1;   // rs2[5]: other words than the jobs beside
                    j_wr[RS_RB + c_rs2[3]] = 1'b1;
                    if (m_big) j_wr[RS_RB + 1] = 1'b1;
                end
            end
            C_LOAD_B: begin
                j_ex[RS_LDR]                     = 1'b1;
                j_wr[RS_BB + c_rs2[3]]           = 1'b1;
                j_wr[RS_CT + {c_rs2[4], c_rs2[3]}] = 1'b1;
            end
            C_LOAD_Q: begin
                j_ex[RS_LDR]           = 1'b1;
                j_wr[RS_QH + c_rs2[3]] = 1'b1;
            end
            C_RUN: begin
                j_ex[RS_CORE]          = 1'b1;
                j_rd[RS_A]             = 1'b1;
                j_rd[RS_BB + c_rs2[3]] = 1'b1;
                if (run_db_now) j_wr[RS_CH + c_rs2[5]] = 1'b1;
                else            j_wr[RS_CH +: 2]       = 2'b11;
                if (c_rs2[10]) begin                 // C rows to A: the A writer
                    j_ex[RS_TOA] = 1'b1;
                    j_wr[RS_A]   = 1'b1;
                end
                if (c_rs2[2]) begin                  // its drain reads Q, CT, R
                    j_rd[RS_QH + c_rs2[5]]             = 1'b1;
                    j_rd[RS_CT + {c_rs2[6], c_rs2[3]}] = 1'b1;
                    j_rd[RS_RB + c_rs2[8]]             = 1'b1;
                    if (m_big) j_rd[RS_RB + 1]         = 1'b1;
                    if (!run_db_now && !c_rs2[10]) j_ex[RS_WR] = 1'b1;   // behind: taken at the hand-over
                end
            end
            C_EW_RUN: begin
                j_ex[RS_EWC] = 1'b1;
                if (!c_rs2[2]) begin                 // not beside: all of A
                    j_rd[RS_A] = 1'b1;
                    if (c_rs2[3]) j_wr[RS_A] = 1'b1;
                end
                if (ew_mode_r == 3'd0) j_rd[RS_LUT] = 1'b1;
                else                   j_rd[RS_TS + c_rs2[5]] = 1'b1;
                if (!c_rs2[3]) j_ex[RS_WR2] = 1'b1;   // its own row writer (u_ow2)
                else           j_ex[RS_TOA] = 1'b1;   // the A writer
                if (c_rs2[3] && c_rs2[7]) j_wr[RS_RB + c_rs2[8]] = 1'b1;   // row terms
            end
            C_TCOPY: begin                           // writes its set; holds the LUT (port B, table writes)
                // after the loads before it, like the table LOAD_A it
                // stands for: the next jobs on its set (an EW_RUN beside,
                // without RS_A) then come after those loads too. Only this
                // job waits (cp_hold leaves out the loader)
                j_ex[RS_LDR]           = 1'b1;
                j_wr[RS_LUT]           = 1'b1;
                j_wr[RS_TS + c_rs2[4]] = 1'b1;
            end
            default: ;
        endcase
        // the drain behind: reads its C half, Q half, CT slot, R bank; writes C
        bg_ex = {RS_N{1'b0}};
        bg_rd = {RS_N{1'b0}};
        bg_ex[RS_WR]               = 1'b1;
        bg_rd[RS_CH + bg_half_r]   = 1'b1;
        bg_rd[RS_QH + bg_half_r]   = 1'b1;
        bg_rd[RS_CT + bg_cts_r]    = 1'b1;
        bg_rd[RS_RB + bg_rbank_r]  = 1'b1;
    end

    wire async_hold = async_busy_r &&
                      (|(j_ex & as_ex_r) || |(j_wr & (as_rd_r | as_wr_r)) || |(j_rd & as_wr_r));
    wire bg_hold    = bg_r && (|(j_ex & bg_ex) || |(j_wr & bg_rd));
    wire ewbg_hold  = ewbg_r &&
                      (|(j_ex & ew_ex_r) || |(j_wr & (ew_rd_r | ew_wr_r)) || |(j_rd & ew_wr_r));
    wire rbg_hold   = rbg_r &&
                      (|(j_ex & rb_ex_r) || |(j_wr & (rb_rd_r | rb_wr_r)) || |(j_rd & rb_wr_r));
    // TCOPY in the background: it writes the LUT resource and its set
    wire cp_hold    = cp_busy_r && (j_wr[RS_LUT] || j_rd[RS_LUT] ||
                                    j_wr[RS_TS + cp_set_r] || j_rd[RS_TS + cp_set_r]);
    wire any_bg     = async_busy_r || bg_r || ewbg_r || rbg_r || cp_busy_r;
    // SYNC waits for all background work, cache commands for the loads and
    // the drain behind (not for an EW_RUN in the background: the driver
    // keeps its output apart from the ranges it maintains)
    wire prep_hold  = async_hold || bg_hold || ewbg_hold || rbg_hold || cp_hold || (is_sync && any_bg) ||
                      (is_cache && (async_busy_r || bg_r || rbg_r)) || (ew_job && rt_busy);
    wire wait_ok  = is_load  ? (rd_seen_r && ld_idle && sk_empty) :
                    is_cache ? 1'b1 :
                    ew_job   ? (ew_seen_r && (ew_toa_job_r || ow2_seen_r)) :
                    (core_seen_r && (run_db_r ? (!run_wait_r || (run_hand_r && !bg_r)) :
                                                (!core_drain_r || ow_seen_r || run_toa_r)));

    // completion events (also used by the job block below)
    wire finish_quick = cmd_accept && !cmd_job;
    wire finish_bad   = (state_cs == S_PREP) && !prep_hold && prep_bad;
    wire finish_cache = (state_cs == S_COH) && is_cache && (!coh_need || coh_done);
    wire finish_job   = (state_cs == S_WAIT) && wait_ok;
    wire finish_async = (state_cs == S_EXEC) && async_job_r;
    wire finish_sync  = (state_cs == S_PREP) && !prep_hold && !prep_bad && is_sync;
    assign command_done = finish_quick || finish_bad || finish_cache || finish_job || finish_async ||
                        finish_sync;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) state_cs <= S_IDLE;
        else        state_cs <= state_ns;
    end

    always @(*) begin
        state_ns = state_cs;
        case (state_cs)
            S_IDLE: if (cmd_job)                              state_ns = S_PREP;
            S_PREP: if (!prep_hold)                           state_ns = (prep_bad || is_sync) ? S_IDLE : S_SPAN;
            S_SPAN:                                           state_ns = S_SPN2;
            S_SPN2:                                           state_ns = S_COH;
            S_COH:  if (!coh_need || coh_done)                state_ns = is_cache ? S_IDLE : S_EXEC;
            S_EXEC:                                           state_ns = async_job_r ? S_IDLE : S_WAIT;
            S_WAIT: if (wait_ok)                              state_ns = S_IDLE;
            default:                                          state_ns = S_IDLE;
        endcase
    end

    // job set-up and unit starts
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            job_r         <= 7'd0;
            job_coh_r     <= 1'b0;
            job_addr_r    <= 32'd0;
            ld_mode_r     <= LD_A;
            rd_rows_r     <= 12'd0;
            rd_rows_pad_r <= 12'd0;
            rd_len_r      <= 12'd0;
            rd_groups_r   <= 10'd0;
            rd_stride_r   <= 24'd0;
            coh_bytes_r   <= 32'd0;
            a_base_r      <= 13'd0;
            ld_tab_r      <= 1'b0;
            ld_lane_r     <= 1'b0;
            cp_on_r       <= 1'b0;
            cp_v1_r       <= 1'b0;
            cp_t2_r       <= 1'b0;
            cp_busy_r     <= 1'b0;
            cp_set_r      <= 1'b0;
            cp_src_r      <= 4'd0;
            cp_i_r        <= 10'd0;
            cp_end_r      <= 10'd0;
            cp_a1_r       <= 10'd0;
            async_job_r   <= 1'b0;
            as_ex_r       <= {RS_N{1'b0}};
            as_rd_r       <= {RS_N{1'b0}};
            as_wr_r       <= {RS_N{1'b0}};
            ld_tset_r     <= 1'b0;
            ew_tset_r     <= 1'b0;
            run_bank_r    <= 1'b0;
            ld_bank_r     <= 1'b0;
            async_busy_r  <= 1'b0;
            async_rd_r    <= 1'b0;
            async_err_r   <= 1'b0;
            ew_toa_r      <= 1'b0;
            ew_thr_r      <= 1'b0;
            run_db_r      <= 1'b0;
            run_wait_r    <= 1'b0;
            run_rbank_r   <= 1'b0;
            run_hand_r    <= 1'b0;
            ld_rbank_r    <= 1'b0;
            bg_rbank_r    <= 1'b0;
            run_half_r    <= 1'b0;
            run_cthi_r    <= 1'b0;
            ld_cthi_r     <= 1'b0;
            ld_qhalf_r    <= 1'b0;
            bg_r          <= 1'b0;
            bg_half_r     <= 1'b0;
            bg_cts_r      <= 2'd0;
            bg_err_r      <= 1'b0;
            toa_addr_r    <= 15'd0;
            toa_row_r     <= 15'd0;
            toa_cnt_r     <= 10'd0;
            toa_step_r    <= 13'd0;
            toa_len_r     <= 10'd0;
            ew_start_r    <= 1'b0;
            ew_seen_r     <= 1'b0;
            ew_toa_job_r  <= 1'b0;
            ewbg_r        <= 1'b0;
            rbg_r         <= 1'b0;
            run_toa_r     <= 1'b0;
            run_abase_r   <= 13'd0;
            ctoa_r        <= 1'b0;
            ew_rt_r       <= 1'b0;
            ew_rtb_r      <= 1'b0;
            ew_rs_r       <= 1'b0;
            ew_frs_r      <= 1'b0;
            rsw_we_r      <= 1'b0;
            rsw_addr_r    <= 10'd0;
            rsw_data_r    <= 20'sd0;
            rt_acc_r      <= 20'sd0;
            rt_psum_r     <= 20'sd0;
            rt_row_r      <= 10'd0;
            rt_prow_r     <= 10'd0;
            rt_pend_r     <= 1'b0;
            rt_ob_r       <= 10'sd0;
            rt_prod_r     <= 32'sd0;
            rt_ps_r       <= 1'b0;
            rt_b1_r       <= 64'd0;
            rt_m1_r       <= 8'd0;
            rt_v1_r       <= 1'b0;
            rt_e1_r       <= 1'b0;
            rbg_half_r    <= 1'b0;
            rbg_cthi_r    <= 1'b0;
            rbg_bank_r    <= 1'b0;
            rbg_rbank_r   <= 1'b0;
            rb_ex_r       <= {RS_N{1'b0}};
            rb_rd_r       <= {RS_N{1'b0}};
            rb_wr_r       <= {RS_N{1'b0}};
            rc_addr_r     <= 32'd0;
            rc_stride_r   <= 24'd0;
            rc_m_r        <= 10'd0;
            rc_n_r        <= 12'd0;
            rc_nb_r       <= 8'd0;
            ewbg_ewd_r    <= 1'b0;
            ewbg_owd_r    <= 1'b0;
            ewbg_err_r    <= 1'b0;
            ow2_start_r   <= 1'b0;
            ow2_seen_r    <= 1'b0;
            ew_ex_r       <= {RS_N{1'b0}};
            ew_rd_r       <= {RS_N{1'b0}};
            ew_wr_r       <= {RS_N{1'b0}};
            span_mul_r    <= 36'd0;
            coh_start_r   <= 1'b0;
            rd_start_r    <= 1'b0;
            core_start_r  <= 1'b0;
            ow_start_r    <= 1'b0;
            core_init_r   <= 1'b0;
            core_drain_r  <= 1'b0;
            rd_seen_r     <= 1'b0;
            core_seen_r   <= 1'b0;
            ow_seen_r     <= 1'b0;
            bus_err_r     <= 1'b0;
        end
        else begin
            coh_start_r  <= 1'b0;
            rd_start_r   <= 1'b0;
            core_start_r <= 1'b0;
            ow_start_r   <= 1'b0;
            ow2_start_r  <= 1'b0;
            ew_start_r   <= 1'b0;

            if (cmd_job) begin
                job_r      <= f7;
                job_addr_r <= c_rs1;
                rd_seen_r   <= 1'b0;
                core_seen_r <= 1'b0;
                ow_seen_r   <= 1'b0;
                ow2_seen_r  <= 1'b0;
                ew_seen_r   <= 1'b0;
                run_hand_r  <= 1'b0;
                bus_err_r   <= 1'b0;
            end

            if (state_cs == S_PREP) begin
                job_coh_r     <= ((job_r == C_CLEAN) || (job_r == C_FLUSH)) ? 1'b1 :
                                 (job_r == C_EW_RUN && c_rs2[3]) ? 1'b0 : c_rs2[0];
                ld_mode_r     <= j_mode;
                rd_rows_r     <= j_rows;
                rd_rows_pad_r <= j_rows_pad;
                rd_len_r      <= j_len;
                rd_groups_r   <= j_groups;
                rd_stride_r   <= j_stride;
                coh_bytes_r   <= c_rs2;               // CACHE_*: the byte count
                core_init_r   <= c_rs2[1];
                core_drain_r  <= c_rs2[2];
                // async: LOAD_B (either layout: the loader only writes CT);
                // LOAD_A to A or to the table (a lane table set, rs2[4])
                async_job_r   <= ((job_r == C_LOAD_B) && c_rs2[2]) ||
                                 ((job_r == C_LOAD_A) && c_rs2[2]) ||
                                 (job_r == C_TCOPY) ||                  // in the background
                                 ((job_r == C_EW_RUN) && c_rs2[6]) ||  // EW in the background
                                 ((job_r == C_RUN) && c_rs2[9] && run_db_now && !c_rs2[7]) ||
                                 ((job_r == C_RUN) && c_rs2[9] && !c_rs2[2]);   // a K tile without a drain
                run_bank_r    <= c_rs2[3];
                run_db_r      <= run_db_now;
                run_wait_r    <= c_rs2[7];
                run_rbank_r   <= c_rs2[8];
                run_toa_r     <= c_rs2[10];
                run_abase_r   <= c_rs2[28:16];
                run_half_r    <= c_rs2[5];
                run_cthi_r    <= c_rs2[6];
            end

            // the A write target: only a LOAD_A that goes on sets it (an async
            // LOAD_A writes with it while the next jobs pass S_PREP)
            if (state_cs == S_PREP && !prep_hold && job_r == C_LOAD_A) begin
                a_base_r  <= c_rs2[28:16];
                ld_tab_r  <= c_rs2[1];
                ld_lane_r <= c_rs2[1] && c_rs2[6];
            end
            // EW output to A: from the EW_RUN that goes on to its end (an
            // async load may still write A while a job is held in S_PREP)
            if (state_cs == S_PREP && !prep_hold && !prep_bad && job_r == C_EW_RUN) begin
                ew_toa_r     <= c_rs2[3];
                ew_toa_job_r <= c_rs2[3];
                ew_rt_r      <= c_rs2[3] && c_rs2[7];
                ew_rtb_r     <= c_rs2[8];
                ew_rs_r      <= c_rs2[3] && c_rs2[9];
                ew_frs_r     <= c_rs2[10];
                ew_thr_r     <= c_rs2[4];
                ew_tset_r    <= c_rs2[5];
            end
            if (ew_done) begin                  // its output is all written (FIFO empty)
                ew_toa_r <= 1'b0;
            end

            span_mul_r <= span_mul;
            if (state_cs == S_SPN2 && !is_cache) begin
                coh_bytes_r <= j_span[31:0];
            end

            if (state_cs == S_COH && coh_need && !coh_busy && !coh_done && !coh_start_r) begin
                coh_start_r <= 1'b1;
            end

            // TCOPY: word i read at cp_on, its data written two cycles later;
            // busy until the last write (a job of the set waits for it)
            cp_v1_r <= cp_on_r;
            cp_a1_r <= cp_i_r;
            cp_t2_r <= cp_v1_r;
            if (cp_on_r) begin
                if (cp_i_r == cp_end_r) cp_on_r <= 1'b0;
                else                    cp_i_r  <= cp_i_r + 10'd1;
            end
            if (cp_busy_r && !cp_on_r && !cp_v1_r && !cp_t2_r) cp_busy_r <= 1'b0;

            if (state_cs == S_EXEC) begin
                if (is_load) begin
                    rd_start_r <= 1'b1;
                    if (job_r == C_LOAD_B) begin
                        ld_bank_r <= c_rs2[3];
                        ld_cthi_r <= c_rs2[4];
                    end
                    if (job_r == C_LOAD_Q) ld_qhalf_r <= c_rs2[3];
                    if (job_r == C_LOAD_A && !c_rs2[1]) ld_rbank_r <= c_rs2[3];
                    if (job_r == C_LOAD_A && c_rs2[1])  ld_tset_r  <= c_rs2[4];
                    if (async_job_r) begin
                        async_busy_r <= 1'b1;
                        async_rd_r   <= 1'b0;
                        as_ex_r      <= j_ex;               // what it holds (resource table)
                        as_rd_r      <= j_rd;
                        as_wr_r      <= j_wr;
                    end
                end
                else if (is_tcp) begin           // TCOPY: rs1[3:0] slot, rs2[4] set, rs2[7] thresholds only
                    cp_on_r   <= 1'b1;
                    cp_busy_r <= 1'b1;
                    cp_src_r  <= job_addr_r[3:0];
                    cp_set_r  <= c_rs2[4];
                    cp_i_r    <= c_rs2[7] ? 10'd512 : 10'd0;
                    cp_end_r  <= c_rs2[7] ? 10'd766 : 10'd767;
                end
                else if (ew_job) begin
                    ew_start_r  <= 1'b1;
                    ow2_start_r <= !ew_toa_r;
                    toa_addr_r  <= {job_addr_r[12:0], 2'b00};
                    toa_row_r   <= {job_addr_r[12:0], 2'b00};
                    toa_cnt_r   <= 10'd0;
                    toa_step_r  <= job_addr_r[28:16];
                    toa_len_r   <= {ew_nb, 2'b00};
                    rt_row_r    <= 10'd0;
                    rt_acc_r    <= 20'sd0;
                    rt_ob_r     <= ob_r;
                    if (async_job_r) begin       // in the background (rs2[6])
                        ewbg_r     <= 1'b1;
                        ewbg_ewd_r <= 1'b0;
                        ewbg_owd_r <= ew_toa_r;
                        ew_ex_r    <= j_ex;
                        ew_rd_r    <= j_rd;
                        ew_wr_r    <= j_wr;
                    end
                end
                else begin
                    core_start_r <= 1'b1;
                    ow_start_r   <= core_drain_r && !run_db_r && !run_toa_r;   // behind: at the hand-over
                    if (run_toa_r) begin         // C rows to A (rs1 as EW_RUN's to A)
                        ctoa_r     <= 1'b1;
                        toa_addr_r <= {job_addr_r[12:0], 2'b00};
                        toa_row_r  <= {job_addr_r[12:0], 2'b00};
                        toa_cnt_r  <= 10'd0;
                        toa_step_r <= job_addr_r[28:16];
                        toa_len_r  <= {nb_r, 2'b00};
                    end
                    rc_addr_r    <= job_addr_r;
                    rc_stride_r  <= rd_stride_r;
                    rc_m_r       <= m_r;
                    rc_n_r       <= n_r;
                    rc_nb_r      <= nb_r;
                    if (async_job_r) begin       // compute in the background (rs2[9])
                        rbg_r       <= 1'b1;
                        rbg_half_r  <= run_half_r;
                        rbg_cthi_r  <= run_cthi_r;
                        rbg_bank_r  <= run_bank_r;
                        rbg_rbank_r <= run_rbank_r;
                        rb_ex_r     <= j_ex;
                        rb_rd_r     <= j_rd;
                        rb_wr_r     <= j_wr;
                    end
                end
            end

            // an async load's reader / loader belong to it, not to the job
            if (rd_done && async_busy_r) begin
                async_rd_r <= 1'b1;
                if (rd_error) async_err_r <= 1'b1;
            end
            else if (rd_done) begin
                rd_seen_r <= 1'b1;
                if (rd_error) bus_err_r <= 1'b1;
            end
            if (async_busy_r && async_rd_r && ld_idle && sk_empty) begin
                async_busy_r <= 1'b0;
            end
            if (finish_job || finish_sync) begin
                async_err_r <= 1'b0;            // reported now
                bg_err_r    <= 1'b0;
                ewbg_err_r  <= 1'b0;
            end
            // EW output to A: groups in order m, g, w; ew_nb words per row
            if (toa_we2) begin                  // even position, even row length: a pair never crosses
                if (toa_cnt_r + 10'd2 == toa_len_r) begin
                    toa_row_r  <= toa_row_r + {toa_step_r, 2'b00};
                    toa_addr_r <= toa_row_r + {toa_step_r, 2'b00};
                    toa_cnt_r  <= 10'd0;
                end
                else begin
                    toa_addr_r <= toa_addr_r + 15'd2;
                    toa_cnt_r  <= toa_cnt_r + 10'd2;
                end
            end
            else if (toa_we) begin
                if (toa_cnt_r + 10'd1 == toa_len_r) begin
                    toa_row_r  <= toa_row_r + {toa_step_r, 2'b00};
                    toa_addr_r <= toa_row_r + {toa_step_r, 2'b00};
                    toa_cnt_r  <= 10'd0;
                end
                else begin
                    toa_addr_r <= toa_addr_r + 15'd1;
                    toa_cnt_r  <= toa_cnt_r + 10'd1;
                end
            end
            // drain behind: the writer starts at the hand-over, the drain is
            // the background's from then on
            // (a RUN in the background first: a RUN held in S_PREP meanwhile
            // has not started)
            if (core_hand && rbg_r) begin
                ow_start_r <= 1'b1;
                bg_r       <= 1'b1;
                bg_half_r  <= rbg_half_r;
                bg_cts_r   <= {rbg_cthi_r, rbg_bank_r};
                bg_rbank_r <= rbg_rbank_r;
            end
            else if (core_hand && run_db_r && job_r == C_RUN) begin
                ow_start_r <= 1'b1;
                bg_r       <= 1'b1;
                bg_half_r  <= run_half_r;
                bg_cts_r   <= {run_cthi_r, run_bank_r};
                bg_rbank_r <= run_rbank_r;
                run_hand_r <= 1'b1;
            end
            // the RUN in the background ends at its done (two cycles after
            // the hand-over); it is no job's completion
            if (core_done && rbg_r)  rbg_r       <= 1'b0;
            else if (core_done)      core_seen_r <= 1'b1;
            if (core_done)           ctoa_r      <= 1'b0;   // its rows are all in A
            // row terms of an EW_RUN to A (rs2[7]): stage 1
            rt_v1_r <= rt_on;
            rt_e1_r <= rt_on && rt_end;
            if (rt_on) begin
                rt_b1_r <= {toa_we2 ? ew_out_data2 : 32'd0, ew_out_data};
                rt_m1_r <= {{4{toa_we2}} & {rt_rem > 13'd7, rt_rem > 13'd6, rt_rem > 13'd5, rt_rem > 13'd4},
                            rt_rem > 13'd3, rt_rem > 13'd2, rt_rem > 13'd1, rt_rem > 13'd0};
            end
            // stage 2: into the row's total
            rt_ps_r <= rt_v1_r && rt_e1_r;
            if (rt_v1_r) begin
                if (rt_e1_r) begin
                    rt_psum_r <= rt_acc_r + rt_add;
                    rt_acc_r  <= 20'sd0;
                end
                else begin
                    rt_acc_r  <= rt_acc_r + rt_add;
                end
            end
            // stage 3: times ob, then the R write of row rt_prow_r
            rsw_we_r <= rt_ps_r && ew_rs_r;            // the row's sum, as it is
            if (rt_ps_r) begin
                rt_prod_r  <= rt_ob_r * rt_psum_r;
                rt_prow_r  <= rt_row_r;
                rt_row_r   <= rt_row_r + 10'd1;
                rt_pend_r  <= ew_rt_r;                  // R write only for row terms (rs2[7])
                rsw_addr_r <= rt_row_r;
                rsw_data_r <= rt_psum_r;
            end
            else if (rt_we) begin
                rt_pend_r <= 1'b0;
            end
            if (ew_done)   ew_seen_r   <= 1'b1;
            // the EW_RUN in the background: core and writer, then it is over
            if (ewbg_r && ew_done) ewbg_ewd_r <= 1'b1;
            if (ow2_done) begin
                if (ewbg_r) begin
                    ewbg_owd_r <= 1'b1;
                    if (ow2_error) ewbg_err_r <= 1'b1;
                end
                else begin
                    ow2_seen_r <= 1'b1;
                    if (ow2_error) bus_err_r <= 1'b1;
                end
            end
            if (ewbg_r && ewbg_ewd_r && ewbg_owd_r) ewbg_r <= 1'b0;
            if (ow_done && bg_r) begin          // the drain behind is out
                bg_r <= 1'b0;
                // a job finishing now reports it already (result: ow_done && ow_error)
                if (ow_error && !finish_job) bg_err_r <= 1'b1;
            end
            else if (ow_done) begin
                ow_seen_r <= 1'b1;
                if (ow_error) bus_err_r <= 1'b1;
            end
        end
    end

    // ==================================================================
    // Performance counters (PERF)
    // ==================================================================
    wire [15:0] pc_inc;
    assign pc_inc[0]  = cmd_accept;
    assign pc_inc[1]  = cmd_job;
    assign pc_inc[2]  = (state_cs != S_IDLE);
    assign pc_inc[3]  = (state_cs == S_PREP) && prep_hold;
    assign pc_inc[4]  = (state_cs == S_SPAN) || (state_cs == S_SPN2) || (state_cs == S_COH);
    assign pc_inc[5]  = rd_busy;
    assign pc_inc[6]  = async_busy_r;
    assign pc_inc[7]  = core_busy;
    assign pc_inc[8]  = ew_busy;
    assign pc_inc[9]  = ow_busy;
    assign pc_inc[10] = rd_busy && (core_busy || ew_busy);
    assign pc_inc[11] = !rd_idle;
    assign pc_inc[12] = M_AXI_RVALID && M_AXI_RREADY;
    assign pc_inc[13] = !wr_idle;
    assign pc_inc[14] = M_AXI_WVALID && M_AXI_WREADY;
    assign pc_inc[15] = M_AXI_ARVALID && M_AXI_ARREADY;

    wire        pc_clear = cmd_perf && c_rs2[0];
    reg  [31:0] pc_r [0:15];

    genvar gi;
    generate
        for (gi = 0; gi < 16; gi = gi + 1) begin : g_pc
            always @(posedge clk or negedge rst_n) begin
                if (!rst_n)          pc_r[gi] <= 32'd0;
                else if (pc_clear)   pc_r[gi] <= 32'd0;
                else if (pc_inc[gi]) pc_r[gi] <= pc_r[gi] + 32'd1;
            end
        end
    endgenerate

    // ==================================================================
    // Completion and the CPU response
    // ==================================================================
    // finish_* / command_done: declared with the top FSM

    wire job_bus = bus_err_r || async_err_r || bg_err_r || ewbg_err_r || (rd_done && rd_error) ||
                   (ow_done && ow_error) || (ow2_done && ow2_error && !ewbg_r);

    reg [31:0] result;
    always @(*) begin
        if (finish_bad)
            result = NPU_ERR;
        else if (finish_job)
            result = job_bus ? NPU_BUS : 32'd0;
        else if (finish_sync)
            result = (async_err_r || bg_err_r || ewbg_err_r) ? NPU_BUS : 32'd0;
        else if (cmd_comp)
            result = c_rs1 + c_rs2 + c_f7w;
        else if (cmd_shape)
            result = sh_ok ? 32'd0 : NPU_ERR;
        else if (cmd_ewshape)
            result = ew_sh_ok ? 32'd0 : NPU_ERR;
        else if (cmd_perf)
            result = pc_r[c_rs1[3:0]];
        else if (cmd_status)                    // background work, at once
            result = {28'd0, rbg_r, ewbg_r, bg_r, async_busy_r};
        else
            result = 32'd0;
    end

    // the CPU's command is done: pushed into the queue, or its direct run;
    // SYNC / QDRAIN return the kept error of a queued command first (QDRAIN
    // clears it). The error of a queued job: refused in S_PREP (NPU_ERR) or
    // a bus error. A queued SET_SHAPE / SET_EWSHAPE with a bad shape is not
    // kept here (off the shape check's long path): it clears shape_ok_r /
    // ew_ok_r, so the next job is refused and that error is kept.
    wire c_drain = (c_f3_r == 3'd1) && (c_f7_r == C_SYNC || c_f7_r == C_QDRAIN);
    wire cpu_done = q_push || (command_done && !c_q_r);
    wire [31:0] q_err_word = q_err_r[0] ? NPU_ERR : NPU_BUS;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            q_err_r <= 2'd0;
        else if (c_q_r && q_err_r == 2'd0 && finish_bad)
            q_err_r <= 2'd1;
        else if (c_q_r && q_err_r == 2'd0 && finish_job && job_bus)
            q_err_r <= 2'd2;
        else if (command_done && !c_q_r && c_drain && c_f7_r == C_QDRAIN)
            q_err_r <= 2'd0;
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            NPU_done <= 1'b0;
        else
            NPU_done <= cpu_done;
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            NPU_out <= 32'd0;
        else if (q_push)
            NPU_out <= 32'd0;
        else if (command_done && !c_q_r)
            NPU_out <= (c_drain && q_err_r != 2'd0) ? q_err_word : result;
    end
endmodule
