`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: NPU_GemmCore
// Description: GEMM engine of the final project NPU, without the DMA: the
// loaders (or a testbench) fill the buffers, start runs one tile set, and
// the requantized int8 result streams out four bytes per cycle.
//
//   a_we -> A buf (4 banks x 32b)  --ROWS bytes/row-->  skew (row k: k cycles)
//          (ROWS != 16: each bank split by word parity, and a gearbox takes
//          the row's ROWS bytes from words W and W + 1)
//   b_we -> B buf (4 banks x 128b) --128b/wrow-->  w_in / w_shift
//                                   NPU_PEArray 16 x 16 (WS, pack2)
//                                          | psum, column pair c late by c
//                                       deskew
//                                          | 16 x 21b, cycle t + ALIGN
//   C buf (int32, 16 per word) <-- C = init ? psum : C + psum   (tag pipeline)
//   q_we -> Q buf (bias, mult, shift; 4 lanes)
//   ct_* -> CT buf (column zero-point term; 4 lanes), r_we -> R buf (row term)
//   drain: C word + Q + CT + R -> bias sum -> 4 x NPU_PPU -> out FIFO
//          -> out_data (4 x int8)
//
// B has two banks (bank = the top address bit): a loader may fill one while
// a job runs on the other (cfg_bbank, sampled at start). CT has four slots
// ({slot, word}; a job reads slot cfg_ctslot).
//
// Drain behind (cfg_db): the job ends when its rows are streamed and its
// drain is handed over (hand); the drain then runs on its own, with the
// requant params, C half, Q half and CT slot copied at the hand-over, while
// the next job streams into the other C half (C is two 512-word memories:
// a job with cfg_db uses half cfg_half only, M * NB <= 512, NB <= 64; Q
// half cfg_half: Q word + 256 * cfg_half). A hand-over waits until dr_free
// (the consumer took the previous drain) and the output path is empty.
//
// Buffer layouts (filled by the loader):
//   A  word m * KB + kb holds A[m][16kb + 4j + i] in bank j, byte i
//   B  weight row t = b * 16 + r, b = nb * KB + kb, holds B[16kb + r][16nb + i]
//      in byte i; row t is word t / 4 of bank t % 4 (128-bit banks with byte
//      enables, so a loader writes 4 bytes per cycle in either source
//      layout: 4 n of one k into one bank, or 4 k of one n into all banks)
//   Q  channel n (0 .. 16 NB - 1) in lane n % 4, word n / 4: bias (int32)
//   CT channel n in lane n % 4, word n / 4 (n < 512): column term
//   R  word m: row term
// Requantization input: acc + bias, where bias = Q bias (with cfg_q_bias)
// + CT[n] + R[m] (the last two only with cfg_zp: the loaders' zero-point
// terms of a job whose K is not split); one mult / shift for the job,
// cfg_mult / cfg_shift (per-tensor quantization).
//   out_data: C[m][16nb + 4g + i] in byte i, in order m, nb, g.
// K and N are padded to 16 by the loader (zeros in A / B, any params).
//
// A row of block k0 (k0 = 0, ROWS, ..) is bytes k0 .. k0 + ROWS - 1 of
// row m: word m * KB + k0 / 16 from lane a_phase = k0 % 16 / 4 on; bytes
// past K padded to 16 meet zero weights (b_zero), whatever A holds there.
//
// Timing: an A row read in cycle t is sampled by the array at edge t + 2;
// its aligned sums are in cycle t + ALIGN, ALIGN = ROWS + PAIRS + 3. The C
// word is read in cycle t + ALIGN - 1 and written at the end of t + ALIGN.
// The same C word comes back only in the next block, at least 2 * ROWS +
// PAIRS cycles later, so the read-add-write needs no forwarding.
//
// Contract
//   1. Work: out = requant(A * B + bias) for the tile set when cfg_drain
//      (mult / shift = cfg_mult / cfg_shift);
//      without cfg_drain, only C is updated (later k tiles follow).
//   2. Acceptance: start is a pulse while busy is low (config sampled).
//   3. Stability: buffers and quant params stay while busy.
//   4. Timing: see above; out_valid / out_ready is a valid-ready stream.
//   5. Done: done pulses once, after the last output left the FIFO (or the
//      last C write when not draining); with cfg_db, at the hand-over
//      (d_active: the handed-over drain still has outputs to give).
//   6. Reset: back to idle; buffers keep their contents.
//
// Author: final project NPU
// History: 2026-12-10  first version
//          2026-12-10  B banks by weight row, CT / R zero-point terms,
//                      uniform requant, w_shift per pair
//          2026-12-11  A read port shared with NPU_EwCore
//          2026-12-11  two B / CT banks (load the next tile during a run)
//          2026-12-12  drain behind the next job (cfg_db): C halves, Q
//                      halves, four CT slots, drain params copied at the
//                      hand-over
//          2026-12-18  Q holds biases only (32-bit): mult / shift per job
//          2026-12-18  ROWS other than 16: A gearbox (parity-split banks),
//                      zero weights past K padded to 16
//////////////////////////////////////////////////////////////////////////////////


module NPU_GemmCore #(
  parameter ROWS    = 16,                       // array rows
  parameter PAIRS   = 8,                        // array pair columns
  parameter PSUM_W  = 21,                       // array partial sum width
  parameter A_AW    = 13,                       // A: 8192 x 128b = 128 KiB
  parameter B_AW    = 11,                       // B: 2048 x 128b = 32 KiB per bank
  parameter C_AW    = 10,                       // C: 1024 x 16 x int32 = 64 KiB
  parameter Q_AW    = 9,                        // Q: 512 x 4 channels
  parameter CT_AW   = 7,                        // CT: 128 x 4 channels per bank
  parameter M_W     = 10,
  parameter KB_W    = 8,
  parameter NB_W    = 8
) (
  // Global
  input                     clk,                // Rising-edge clock
  input                     rst_n,              // Active-low reset

  // Job
  input                     start,              // Pulse: run one tile set
  input      [M_W-1:0]      cfg_m,              // M
  input      [KB_W-1:0]     cfg_kb,             // K / 16
  input      [NB_W-1:0]     cfg_nb,             // N / 16
  input                     cfg_init,           // first k tile
  input                     cfg_drain,          // last k tile: requantize
  input      [A_AW-1:0]     cfg_abase,          // A word of A[0][0] (sampled at start)
  input                     cfg_bbank,          // B bank of the job
  input      [1:0]          cfg_ctslot,         // CT slot of the job
  input                     cfg_db,             // drain behind: end at the hand-over
  input                     cfg_half,           // C / Q half (C only with cfg_db)
  input                     cfg_rbank,          // R bank: the drain reads R[m + 512 * cfg_rbank]
  input                     dr_free,            // the consumer took the previous drain
  output                    hand,               // Pulse: drain handed over
  output                    d_active,           // a handed-over drain still outputs
  input      signed [7:0]   cfg_out_zp,         // output zero point
  input      signed [7:0]   cfg_act_min,        // clamp low
  input      signed [7:0]   cfg_act_max,        // clamp high
  input                     cfg_q_bias,         // add the Q bias
  input      signed [31:0]  cfg_mult,           // requant multiplier of every channel
  input      signed [5:0]   cfg_shift,          //   and its shift
  input                     cfg_zp,             // add CT[n] + R[m]
  output                    busy,               // a job runs
  output reg                done,               // Pulse: job finished

  // Buffer writes (32-bit, from the loaders)
  input                     a_we,               // A write
  input      [A_AW+1:0]     a_waddr,            // {word, bank}
  input      [31:0]         a_wdata,            // 4 int8, byte 0 = lowest k
  input                     a_we2,              // with a_we: a_wdata2 to bank a_waddr + 1 (a_waddr even)
  input      [31:0]         a_wdata2,
  input                     l_we,               // a second A write in the same cycle, at a bank a_we / a_we2 leave free
  input      [A_AW+1:0]     l_waddr,            // {word, bank}
  input      [31:0]         l_wdata,
  input      [3:0]          b_we,               // B write, one bit per bank
  input      [B_AW-2:0]     b_waddr,            // {bank, word in the 4 row banks}
  input      [15:0]         b_wbe,              // byte enables (same for all banks)
  input      [4*128-1:0]    b_wdata,            // bank j data at [128j +: 128]
  input                     q_we,               // quant param write
  input      [Q_AW+1:0]     q_waddr,            // channel
  input      [31:0]         q_wdata,            // bias
  input      [3:0]          ct_we,              // CT write, one bit per lane
  input      [CT_AW+1:0]    ct_waddr,           // {slot, CT word}
  input      [4*32-1:0]     ct_wdata,           // lane j at [32j +: 32]
  input                     r_we,               // R write
  input      [M_W-1:0]      r_waddr,            // row m
  input      [31:0]         r_wdata,            // row term

  // A buffer read by NPU_EwCore (while no GEMM runs)
  input                     ew_rd_en,           // read request
  output                    ew_rd_gnt,          // granted (data the cycle after)
  input      [A_AW-1:0]     ew_rd_addr,         // word
  output     [127:0]        ew_rdata,           // the cycle after ew_rd_en

  // Result stream
  output                    out_valid,          // out_data is valid
  input                     out_ready,          // consumer takes out_data
  output     [31:0]         out_data            // 4 int8
);
  localparam COLS      = 2 * PAIRS;
  localparam ALIGN     = ROWS + PAIRS + 3;
  localparam PPU_LAT   = 7;
  localparam BW_AW     = B_AW - 2;              // word address in one B bank
  localparam FIFO_AW   = 4;
  localparam FIFO_D    = 1 << FIFO_AW;

  // ---------------- sequencer ----------------
  wire                 seq_busy, seq_finished, seq_d_busy;
  wire                 seq_dr_free;               // the output path is empty and taken
  wire                 a_rd_en, a_first, b_rd_en, b_zero;
  wire [1:0]           a_phase;                 // 0 with ROWS = 16 (K20: the A gearbox)
  wire [A_AW-1:0]      a_rd_addr;
  wire [B_AW-1:0]      b_rd_addr;
  wire                 tag_valid, tag_init;
  wire [C_AW-1:0]      tag_caddr;
  wire                 dr_valid;
  wire [C_AW-1:0]      dr_caddr;
  wire [M_W-1:0]       dr_m;
  wire [1:0]           dr_group;
  wire [Q_AW-1:0]      dr_qaddr;
  wire                 dr_ready;

  NPU_GemmSeq #(
    .ROWS      (ROWS),
    .PAIRS     (PAIRS),
    .M_W       (M_W),
    .KB_W      (KB_W),
    .NB_W      (NB_W),
    .A_AW      (A_AW),
    .B_AW      (B_AW),
    .C_AW      (C_AW),
    .Q_AW      (Q_AW)
  ) u_seq (
    .clk       (clk),
    .rst_n     (rst_n),
    .start     (start && !busy),
    .cfg_m     (cfg_m),
    .cfg_kb    (cfg_kb),
    .cfg_nb    (cfg_nb),
    .cfg_init  (cfg_init),
    .cfg_drain (cfg_drain),
    .cfg_abase (cfg_abase),
    .busy      (seq_busy),
    .finished  (seq_finished),
    .a_rd_en   (a_rd_en),
    .a_rd_addr (a_rd_addr),
    .a_first   (a_first),
    .a_phase   (a_phase),
    .b_rd_en   (b_rd_en),
    .b_rd_addr (b_rd_addr),
    .b_zero    (b_zero),
    .tag_valid (tag_valid),
    .tag_init  (tag_init),
    .tag_caddr (tag_caddr),
    .dr_free   (seq_dr_free),
    .hand      (hand),
    .d_busy    (seq_d_busy),
    .d_end     (),
    .dr_ready  (dr_ready),
    .dr_valid  (dr_valid),
    .dr_caddr  (dr_caddr),
    .dr_m      (dr_m),
    .dr_group  (dr_group),
    .dr_qaddr  (dr_qaddr)
  );

  // job: per-layer requant params and the end of the job
  reg                  job_r;
  reg                  wait_out_r;                // sequencer done, outputs pending
  reg signed [7:0]     out_zp_r, act_min_r, act_max_r;
  reg                  q_bias_r, zp_r;
  reg                  bbank_r;                   // B bank of the job
  reg [1:0]            ctslot_r;                  // CT slot of the job
  reg                  db_r, half_r;              // drain behind, C / Q half
  reg signed [31:0]    mult_r;
  reg signed [5:0]     shift_r;
  reg [FIFO_AW:0]      inflight_r;                // groups issued, not yet in the FIFO
  wire [FIFO_AW:0]     fifo_cnt;

  // the drain's own copy (taken at the hand-over)
  reg signed [7:0]     d_out_zp_r, d_act_min_r, d_act_max_r;
  reg                  d_q_bias_r, d_zp_r;
  reg [1:0]            d_ctslot_r;
  reg                  d_db_r, d_half_r;
  reg                  rbank_r, d_rbank_r;
  reg signed [31:0]    d_mult_r;
  reg signed [5:0]     d_shift_r;

  assign busy        = job_r;
  assign seq_dr_free = dr_free && inflight_r == 0 && fifo_cnt == 0;
  assign d_active = seq_d_busy || inflight_r != 0 || fifo_cnt != 0;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      job_r      <= 1'b0;
      wait_out_r <= 1'b0;
      done       <= 1'b0;
      out_zp_r   <= 8'sd0;
      act_min_r  <= -8'sd128;
      act_max_r  <= 8'sd127;
      q_bias_r   <= 1'b0;
      zp_r       <= 1'b0;
      bbank_r    <= 1'b0;
      ctslot_r   <= 2'd0;
      db_r       <= 1'b0;
      half_r     <= 1'b0;
      rbank_r    <= 1'b0;
      mult_r     <= 32'sd0;
      shift_r    <= 6'sd0;
      d_out_zp_r  <= 8'sd0;
      d_act_min_r <= -8'sd128;
      d_act_max_r <= 8'sd127;
      d_q_bias_r  <= 1'b0;
      d_zp_r      <= 1'b0;
      d_ctslot_r  <= 2'd0;
      d_db_r      <= 1'b0;
      d_half_r    <= 1'b0;
      d_rbank_r   <= 1'b0;
      d_mult_r    <= 32'sd0;
      d_shift_r   <= 6'sd0;
    end
    else begin
      done <= 1'b0;
      if (!job_r && start) begin
        job_r     <= 1'b1;
        out_zp_r  <= cfg_out_zp;
        act_min_r <= cfg_act_min;
        act_max_r <= cfg_act_max;
        q_bias_r  <= cfg_q_bias;
        zp_r      <= cfg_zp;
        bbank_r   <= cfg_bbank;
        ctslot_r  <= cfg_ctslot;
        db_r      <= cfg_db;
        half_r    <= cfg_half;
        rbank_r   <= cfg_rbank;
        mult_r    <= cfg_mult;
        shift_r   <= cfg_shift;
      end
      if (hand) begin
        d_out_zp_r  <= out_zp_r;
        d_act_min_r <= act_min_r;
        d_act_max_r <= act_max_r;
        d_q_bias_r  <= q_bias_r;
        d_zp_r      <= zp_r;
        d_ctslot_r  <= ctslot_r;
        d_db_r      <= db_r;
        d_half_r    <= half_r;
        d_rbank_r   <= rbank_r;
        d_mult_r    <= mult_r;
        d_shift_r   <= shift_r;
      end
      if (seq_finished && db_r) begin            // drain behind: done at the hand-over
        job_r <= 1'b0;
        done  <= 1'b1;
      end
      else if (seq_finished) begin
        wait_out_r <= 1'b1;
      end
      if (wait_out_r && !seq_d_busy && inflight_r == 0 && fifo_cnt == 0) begin
        wait_out_r <= 1'b0;
        job_r      <= 1'b0;
        done       <= 1'b1;
      end
    end
  end

  // ---------------- A buffer: 4 banks, 128-bit rows ----------------
  // two ports per bank: B reads for the GEMM stream (or the EW core while
  // no compute job runs); A writes (loader, EW output) or, while a compute
  // job streams, the EW core's reads in cycles without a write (one address
  // per port, so each bank stays a true dual-port BRAM)
  reg [127:0]          ew_qa;                     // port A data (EW)
  reg                  ew_from_a_r;               // the EW read of last cycle went to port A
  reg                  a_first_d;
  wire [127:0]         a_rdata;                   // port B: the word read last cycle (EW)
  wire [ROWS*8-1:0]    a_row;                     // port B: the array row read last cycle
  wire                 ew_gnt_b = ew_rd_en && !job_r;
  wire                 ew_gnt_a = ew_rd_en && job_r && !a_we && !a_we2 && !l_we;
  wire [A_AW-1:0]      a_rd_mux = ew_gnt_b ? ew_rd_addr : a_rd_addr;
  wire                 a_rd_any = a_rd_en || ew_gnt_b;
  assign ew_rd_gnt = ew_gnt_a || ew_gnt_b;

  always @(posedge clk) ew_from_a_r <= ew_gnt_a;

  genvar ab;
  generate
    if (ROWS == 16) begin : g_a16
      // one word per row: lane ab of the row is bank ab of word a_rd_addr
      reg [127:0] q_b;
      assign a_rdata = q_b;
      assign a_row   = q_b;
      for (ab = 0; ab < 4; ab = ab + 1) begin : g_abank
        reg  [31:0]     mem [0:(1<<A_AW)-1];
        // bank ab: a_we at bank ab, a_we2 at the odd bank after an even
        // a_waddr, or l_we (never the same bank)
        wire            we1   = a_we && (a_waddr[1:0] == ab);
        wire            we2   = (ab % 2 == 1) && a_we2 && (a_waddr[1:0] == ab - 1);
        wire            wel   = l_we && (l_waddr[1:0] == ab);
        wire            wa    = we1 || we2 || wel;
        wire [31:0]     wd    = we1 ? a_wdata : we2 ? a_wdata2 : l_wdata;
        wire [A_AW-1:0] wrow  = (we1 || we2) ? a_waddr[A_AW+1:2] : l_waddr[A_AW+1:2];
        wire [A_AW-1:0] addra = wa ? wrow : ew_rd_addr;
        always @(posedge clk) begin               // port A
          if (wa)            mem[addra] <= wd;
          else if (ew_gnt_a) ew_qa[32*ab +: 32] <= mem[addra];
        end
        always @(posedge clk) begin               // port B
          if (a_rd_any) q_b[32*ab +: 32] <= mem[a_rd_mux];
        end
      end
    end
    else begin : g_agear
      // A row of ROWS (20) bytes: it starts at lane a_phase of word W =
      // a_rd_addr and may run into word W + 1. Each lane is split by word
      // parity (word w at address w / 2 of half w % 2), so port B reads
      // words W and W + 1 of every lane in one cycle; the gearbox takes
      // lanes a_phase .. a_phase + ROWS / 4 - 1 of the 8 (bytes past the
      // row's KPAD meet zero weights: b_zero)
      wire [A_AW-2:0] rd_hi  = a_rd_mux[A_AW-1:1];
      wire [A_AW-2:0] rd_ev  = rd_hi + a_rd_mux[0];     // even half: W or W + 1
      reg  [255:0]    q_b;                              // {lane, half}: q_b[64 * lane + 32 * half]
      reg  [255:0]    q_a;
      reg             w0_b, w0_a;                       // W odd
      reg  [1:0]      ph_b;
      for (ab = 0; ab < 8; ab = ab + 1) begin : g_abank
        localparam integer LN = ab / 2;                 // lane
        localparam integer HF = ab % 2;                 // word parity
        reg  [31:0]     mem [0:(1<<(A_AW-1))-1];
        wire            we1   = a_we && (a_waddr[1:0] == LN) && (a_waddr[2] == HF);
        wire            we2   = (LN % 2 == 1) && a_we2 && (a_waddr[1:0] == LN - 1) && (a_waddr[2] == HF);
        wire            wel   = l_we && (l_waddr[1:0] == LN) && (l_waddr[2] == HF);
        wire            wa    = we1 || we2 || wel;
        wire [31:0]     wd    = we1 ? a_wdata : we2 ? a_wdata2 : l_wdata;
        wire [A_AW-2:0] wrow  = (we1 || we2) ? a_waddr[A_AW+1:3] : l_waddr[A_AW+1:3];
        wire [A_AW-2:0] addra = wa ? wrow : ew_rd_addr[A_AW-1:1];
        wire [A_AW-2:0] addrb = (HF == 0) ? rd_ev : rd_hi;
        always @(posedge clk) begin               // port A
          if (wa)            mem[addra] <= wd;
          else if (ew_gnt_a) q_a[32*ab +: 32] <= mem[addra];
        end
        always @(posedge clk) begin               // port B
          if (a_rd_any) q_b[32*ab +: 32] <= mem[addrb];
        end
      end
      always @(posedge clk) begin
        if (ew_gnt_a) w0_a <= ew_rd_addr[0];
        if (a_rd_any) begin
          w0_b <= a_rd_mux[0];
          ph_b <= ew_gnt_b ? 2'd0 : a_phase;
        end
      end
      genvar gl;
      for (gl = 0; gl < 4; gl = gl + 1) begin : g_ew
        always @(*) ew_qa[32*gl +: 32] = q_a[64*gl + 32*w0_a +: 32];
        assign a_rdata[32*gl +: 32] = q_b[64*gl + 32*w0_b +: 32];
      end
      // row lane i: lane (ph + i) % 4 of word W + (ph + i) / 4
      for (gl = 0; gl < ROWS / 4; gl = gl + 1) begin : g_row
        wire [2:0] pos = {1'b0, ph_b} + gl;
        wire       hf  = w0_b ^ pos[2];
        assign a_row[32*gl +: 32] = q_b[64*pos[1:0] + 32*hf +: 32];
      end
    end
  endgenerate

  assign ew_rdata = ew_from_a_r ? ew_qa : a_rdata;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) a_first_d <= 1'b0;
    else        a_first_d <= a_rd_en && a_first;
  end

  // ---------------- B buffer: 4 banks by weight row, 128-bit, byte enables ----------------
  // (each holds both job banks: address {bank, word})
  reg [127:0]          b_mem0 [0:(2<<BW_AW)-1];
  reg [127:0]          b_mem1 [0:(2<<BW_AW)-1];
  reg [127:0]          b_mem2 [0:(2<<BW_AW)-1];
  reg [127:0]          b_mem3 [0:(2<<BW_AW)-1];
  reg [127:0]          b_q0, b_q1, b_q2, b_q3;
  reg [1:0]            b_bank_d;
  reg                  b_zero_d;                  // the row read is past KPAD: zero weights
  reg [127:0]          b_rdata;
  // one w_shift copy per pair: keeps the clock-enable fanout of each at
  // 25 shadow bits (dont_touch: synthesis would merge the equal registers)
  (* dont_touch = "true" *) reg [ROWS*PAIRS-1:0] w_shift;
  wire [BW_AW:0]       b_rd_word = {bbank_r, b_rd_addr[B_AW-1:2]};
  integer              bi;

  always @(posedge clk) begin
    for (bi = 0; bi < 16; bi = bi + 1) begin
      if (b_we[0] && b_wbe[bi]) b_mem0[b_waddr][8*bi +: 8] <= b_wdata[0*128 + 8*bi +: 8];
      if (b_we[1] && b_wbe[bi]) b_mem1[b_waddr][8*bi +: 8] <= b_wdata[1*128 + 8*bi +: 8];
      if (b_we[2] && b_wbe[bi]) b_mem2[b_waddr][8*bi +: 8] <= b_wdata[2*128 + 8*bi +: 8];
      if (b_we[3] && b_wbe[bi]) b_mem3[b_waddr][8*bi +: 8] <= b_wdata[3*128 + 8*bi +: 8];
    end
    if (b_rd_en) begin
      b_q0     <= b_mem0[b_rd_word];
      b_q1     <= b_mem1[b_rd_word];
      b_q2     <= b_mem2[b_rd_word];
      b_q3     <= b_mem3[b_rd_word];
      b_bank_d <= b_rd_addr[1:0];
      b_zero_d <= b_zero;
    end
  end

  always @(*) begin
    if (ROWS % 16 != 0 && b_zero_d) b_rdata = 128'd0;
    else begin
      case (b_bank_d)
        2'd0:    b_rdata = b_q0;
        2'd1:    b_rdata = b_q1;
        2'd2:    b_rdata = b_q2;
        default: b_rdata = b_q3;
      endcase
    end
  end

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) w_shift <= {(ROWS*PAIRS){1'b0}};
    else        w_shift <= {(ROWS*PAIRS){b_rd_en}};
  end

  // ---------------- input skew: row k delayed by k cycles ----------------
  wire [ROWS*8-1:0]    a_skew;
  wire [ROWS-1:0]      first_skew;

  genvar k, c, j;
  generate
    for (k = 0; k < ROWS; k = k + 1) begin : g_skew
      if (k == 0) begin : g_direct
        assign a_skew[7:0]   = a_row[7:0];
        assign first_skew[0] = a_first_d;
      end
      else begin : g_delay
        reg [7:0] dly_a [0:k-1];
        reg       dly_f [0:k-1];
        integer   i;
        always @(posedge clk or negedge rst_n) begin
          if (!rst_n) begin
            for (i = 0; i < k; i = i + 1) begin
              dly_a[i] <= 8'd0;
              dly_f[i] <= 1'b0;
            end
          end
          else begin
            dly_a[0] <= a_row[8*k +: 8];
            dly_f[0] <= a_first_d;
            for (i = 1; i < k; i = i + 1) begin
              dly_a[i] <= dly_a[i-1];
              dly_f[i] <= dly_f[i-1];
            end
          end
        end
        assign a_skew[8*k +: 8] = dly_a[k-1];
        assign first_skew[k]    = dly_f[k-1];
      end
    end
  endgenerate

  // ---------------- systolic array ----------------
  wire [COLS*PSUM_W-1:0] psum_raw;

  NPU_PEArray #(
    .ROWS     (ROWS),
    .PAIRS    (PAIRS),
    .PSUM_W   (PSUM_W)
  ) u_array (
    .clk      (clk),
    .rst_n    (rst_n),
    .w_shift  (w_shift),
    .a_first  (first_skew),
    .a_in     (a_skew),
    .w_in     (b_rdata),
    .psum_out (psum_raw)
  );

  // ---------------- output deskew: pair column c delayed PAIRS - 1 - c ----------------
  wire [COLS*PSUM_W-1:0] psum_al;

  generate
    for (c = 0; c < PAIRS; c = c + 1) begin : g_deskew
      localparam D = PAIRS - 1 - c;
      if (D == 0) begin : g_direct
        assign psum_al[2*PSUM_W*c +: 2*PSUM_W] = psum_raw[2*PSUM_W*c +: 2*PSUM_W];
      end
      else begin : g_delay
        reg [2*PSUM_W-1:0] dly [0:D-1];
        integer i;
        always @(posedge clk) begin
          dly[0] <= psum_raw[2*PSUM_W*c +: 2*PSUM_W];
          for (i = 1; i < D; i = i + 1) dly[i] <= dly[i-1];
        end
        assign psum_al[2*PSUM_W*c +: 2*PSUM_W] = dly[D-1];
      end
    end
  endgenerate

  // ---------------- tag pipeline: tag of the row read in cycle t at t + ALIGN ----------------
  reg [ALIGN-1:0]      tv_sr;
  reg [ALIGN-1:0]      ti_sr;
  reg [C_AW-1:0]       tc_sr [0:ALIGN-1];
  integer              ti;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      tv_sr <= {ALIGN{1'b0}};
      ti_sr <= {ALIGN{1'b0}};
    end
    else begin
      tv_sr <= {tv_sr[ALIGN-2:0], tag_valid};
      ti_sr <= {ti_sr[ALIGN-2:0], tag_init};
    end
  end

  always @(posedge clk) begin
    tc_sr[0] <= tag_caddr;
    for (ti = 1; ti < ALIGN; ti = ti + 1) tc_sr[ti] <= tc_sr[ti-1];
  end

  // tag_valid is registered one cycle after the A read (both come from the
  // sequencer's registers in the same cycle), so stage i is cycle t + 1 + i.
  wire                 rmw_rd   = tv_sr[ALIGN-2];   // cycle t + ALIGN - 1
  wire [C_AW-1:0]      rmw_rdad = tc_sr[ALIGN-2];
  wire                 rmw_wr   = tv_sr[ALIGN-1];   // cycle t + ALIGN
  wire                 rmw_init = ti_sr[ALIGN-1];
  wire [C_AW-1:0]      rmw_wrad = tc_sr[ALIGN-1];

  // ---------------- C buffer: 16 x int32 per word, two halves ----------------
  // Half = address bit C_AW-1, or the job's half with cfg_db (its addresses
  // stay below 512). The stream reads / writes one half, a drain behind it
  // reads the other: one read and one write port per half.
  localparam CH_AW = C_AW - 1;
  reg  [COLS*32-1:0]   c_mem0 [0:(1<<CH_AW)-1];
  reg  [COLS*32-1:0]   c_mem1 [0:(1<<CH_AW)-1];
  reg  [COLS*32-1:0]   c_rdata0, c_rdata1;
  reg                  rmw_h_d;                   // half of last cycle's RMW read
  reg                  dr_h_d;                    // half of last cycle's drain read
  wire [COLS*32-1:0]   c_sum;
  wire                 rmw_rh  = db_r ? half_r : rmw_rdad[C_AW-1];
  wire                 rmw_wh  = db_r ? half_r : rmw_wrad[C_AW-1];
  wire                 dr_h    = d_db_r ? d_half_r : dr_caddr[C_AW-1];
  wire                 c_rd0   = (rmw_rd && !rmw_rh) || (dr_valid && !dr_h);
  wire                 c_rd1   = (rmw_rd && rmw_rh) || (dr_valid && dr_h);
  wire [CH_AW-1:0]     c_rdad0 = (dr_valid && !dr_h) ? dr_caddr[CH_AW-1:0] : rmw_rdad[CH_AW-1:0];
  wire [CH_AW-1:0]     c_rdad1 = (dr_valid && dr_h) ? dr_caddr[CH_AW-1:0] : rmw_rdad[CH_AW-1:0];
  wire [COLS*32-1:0]   c_rmw_q = rmw_h_d ? c_rdata1 : c_rdata0;
  wire [COLS*32-1:0]   c_dr_q  = dr_h_d ? c_rdata1 : c_rdata0;

  generate
    for (c = 0; c < COLS; c = c + 1) begin : g_cadd
      wire signed [31:0] ps = {{(32-PSUM_W){psum_al[PSUM_W*c+PSUM_W-1]}}, psum_al[PSUM_W*c +: PSUM_W]};
      assign c_sum[32*c +: 32] = rmw_init ? ps : c_rmw_q[32*c +: 32] + ps;
    end
  endgenerate

  always @(posedge clk) begin
    if (c_rd0) c_rdata0 <= c_mem0[c_rdad0];
    if (c_rd1) c_rdata1 <= c_mem1[c_rdad1];
    if (rmw_wr && !rmw_wh) c_mem0[rmw_wrad[CH_AW-1:0]] <= c_sum;
    if (rmw_wr && rmw_wh)  c_mem1[rmw_wrad[CH_AW-1:0]] <= c_sum;
    rmw_h_d <= rmw_rh;
    dr_h_d  <= dr_h;
  end

  // ---------------- Q buffer: 4 lanes ----------------
  reg  [31:0]          q_mem0 [0:(1<<Q_AW)-1];
  reg  [31:0]          q_mem1 [0:(1<<Q_AW)-1];
  reg  [31:0]          q_mem2 [0:(1<<Q_AW)-1];
  reg  [31:0]          q_mem3 [0:(1<<Q_AW)-1];
  reg  [4*32-1:0]      q_rdata;
  // the drain's Q word: + 256 in Q half 1
  wire [Q_AW-1:0]      dr_qad = dr_qaddr + {d_half_r, {(Q_AW-1){1'b0}}};

  always @(posedge clk) begin
    if (q_we && q_waddr[1:0] == 2'd0) q_mem0[q_waddr[Q_AW+1:2]] <= q_wdata;
    if (q_we && q_waddr[1:0] == 2'd1) q_mem1[q_waddr[Q_AW+1:2]] <= q_wdata;
    if (q_we && q_waddr[1:0] == 2'd2) q_mem2[q_waddr[Q_AW+1:2]] <= q_wdata;
    if (q_we && q_waddr[1:0] == 2'd3) q_mem3[q_waddr[Q_AW+1:2]] <= q_wdata;
    if (dr_valid) begin
      q_rdata <= {q_mem3[dr_qad], q_mem2[dr_qad], q_mem1[dr_qad], q_mem0[dr_qad]};
    end
  end

  // ---------------- CT buffer (column term): 4 lanes, written by the B loader ----------------
  // One read port: the loader's read-modify-write (B_KXN, while no drain
  // runs: NPU.v loads B_KXN tiles synchronously and after any drain), or
  // the drain, from its own slot.
  reg  [31:0]          ct_mem0 [0:(4<<CT_AW)-1];
  reg  [31:0]          ct_mem1 [0:(4<<CT_AW)-1];
  reg  [31:0]          ct_mem2 [0:(4<<CT_AW)-1];
  reg  [31:0]          ct_mem3 [0:(4<<CT_AW)-1];
  reg  [4*32-1:0]      ct_rdata;                // the drain's CT word, next cycle
  wire [CT_AW+1:0]     ct_rdad = {d_ctslot_r, dr_qaddr[CT_AW-1:0]};

  always @(posedge clk) begin
    if (ct_we[0]) ct_mem0[ct_waddr] <= ct_wdata[31:0];
    if (ct_we[1]) ct_mem1[ct_waddr] <= ct_wdata[63:32];
    if (ct_we[2]) ct_mem2[ct_waddr] <= ct_wdata[95:64];
    if (ct_we[3]) ct_mem3[ct_waddr] <= ct_wdata[127:96];
    if (dr_valid) begin
      ct_rdata <= {ct_mem3[ct_rdad], ct_mem2[ct_rdad], ct_mem1[ct_rdad], ct_mem0[ct_rdad]};
    end
  end

  // ---------------- R buffer (row term), written by the A loader ----------------
  reg  [31:0]          r_mem [0:(1<<M_W)-1];
  reg  [31:0]          r_rdata;

  always @(posedge clk) begin
    if (r_we) r_mem[r_waddr] <= r_wdata;
    if (dr_valid) begin
      r_rdata <= r_mem[dr_m | {d_rbank_r, {(M_W-1){1'b0}}}];   // bank 1: M <= 512
    end
  end

  // ---------------- drain: C word + Q + CT + R -> bias sum -> 4 PPU lanes ----------------
  // cycle d0: dr_valid, buffer reads; d1: lane select, bias sum (registered);
  // d2: PPU stage 1.
  reg                  dr_vld_d;
  reg [1:0]            dr_g_d;
  reg                  ppu_in_vld;
  reg [4*32-1:0]       ppu_acc;
  reg [4*32-1:0]       ppu_bias;
  reg [4*32-1:0]       ppu_mult;
  reg [4*6-1:0]        ppu_shift;
  wire [3:0]           ppu_vld;
  wire [31:0]          ppu_out;
  integer              lj;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      dr_vld_d   <= 1'b0;
      dr_g_d     <= 2'd0;
      ppu_in_vld <= 1'b0;
    end
    else begin
      dr_vld_d   <= dr_valid;
      dr_g_d     <= dr_group;
      ppu_in_vld <= dr_vld_d;
    end
  end

  always @(posedge clk) begin
    for (lj = 0; lj < 4; lj = lj + 1) begin
      ppu_acc[32*lj +: 32]  <= c_dr_q[32*(4*dr_g_d + lj) +: 32];
      ppu_bias[32*lj +: 32] <= (d_q_bias_r ? q_rdata[32*lj +: 32] : 32'd0) +
                               (d_zp_r ? ct_rdata[32*lj +: 32] + r_rdata : 32'd0);
      ppu_mult[32*lj +: 32] <= d_mult_r;
      ppu_shift[6*lj +: 6]  <= d_shift_r;
    end
  end

  generate
    for (j = 0; j < 4; j = j + 1) begin : g_ppu
      NPU_PPU u_ppu (
        .clk       (clk),
        .rst_n     (rst_n),
        .in_valid  (ppu_in_vld),
        .out_valid (ppu_vld[j]),
        .acc       (ppu_acc[32*j +: 32]),
        .bias      (ppu_bias[32*j +: 32]),
        .mult      (ppu_mult[32*j +: 32]),
        .shift     (ppu_shift[6*j +: 6]),
        .out_zp    (d_out_zp_r),
        .act_min   (d_act_min_r),
        .act_max   (d_act_max_r),
        .out_data  (ppu_out[8*j +: 8])
      );
    end
  endgenerate

  // ---------------- output FIFO with credits ----------------
  reg  [31:0]          fifo [0:FIFO_D-1];
  reg  [FIFO_AW:0]     wp_r, rp_r;
  wire                 push = ppu_vld[0];
  wire                 pop  = out_valid && out_ready;

  assign fifo_cnt  = wp_r - rp_r;
  assign out_valid = (fifo_cnt != 0);
  assign out_data  = fifo[rp_r[FIFO_AW-1:0]];
  // issue only when the group has a FIFO slot reserved; - 2: the sequencer's
  // issue register adds one group that inflight_r does not count yet
  assign dr_ready  = (fifo_cnt + inflight_r) < (FIFO_D - 2);

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      wp_r       <= {(FIFO_AW+1){1'b0}};
      rp_r       <= {(FIFO_AW+1){1'b0}};
      inflight_r <= {(FIFO_AW+1){1'b0}};
    end
    else begin
      if (push) wp_r <= wp_r + 1'b1;
      if (pop)  rp_r <= rp_r + 1'b1;
      case ({dr_valid, push})
        2'b10:   inflight_r <= inflight_r + 1'b1;
        2'b01:   inflight_r <= inflight_r - 1'b1;
        default: inflight_r <= inflight_r;
      endcase
    end
  end

  always @(posedge clk) begin
    if (push) fifo[wp_r[FIFO_AW-1:0]] <= ppu_out;
  end
endmodule
