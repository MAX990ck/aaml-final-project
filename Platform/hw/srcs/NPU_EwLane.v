`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: NPU_EwLane
// Description: One of NPU_EwCore's 8 ARITH lanes (LN = 0..7; lanes 0..3 also
// do softmax), moved as it was from NPU_EwCore's g_ar: its copies of the
// lane tables H0 / H1 (two sets, 256 x 32 each) and of the threshold tree;
// stage 1 reads the tables for element e = first + LN of the issue (ARITH:
// at the operand bytes + 128; softmax: at mx - x); ARITH: stages 2..4
// combine (ADD: H0 + H1; MUL: one DSP product; SQD: (H0 - H1)^2), stages
// 5..12 the threshold search, one tree level each: ar_byte = (count of
// thresholds <= v) - 128. Lane 0 also takes the row sum of an RSUM through
// the thresholds (thr_go: into v at stage 4). Softmax: sm_acc = the masked
// acc (stage 1), sm_byte = the OUT byte (stage 5). It runs every cycle;
// NPU_EwCore's valid pipelines say which results it takes.
//
// Contract
//   1. Table writes (h0_we, h1_we, th_we at word lut_waddr of set lut_wset)
//      and reads (set tset) are independent: a table loads into one set
//      while a job reads the other.
//   2. Latencies as in NPU_EwCore (AR_N = 12, SM_N = 5, THR_N = 9).
//   3. No reset: data only.
//
// Author: final project NPU
// History: 2026-12-18  from NPU_EwCore.v
//////////////////////////////////////////////////////////////////////////////////


module NPU_EwLane #(
  parameter integer LN = 0
) (
  input                     clk,
  // table writes (NPU_EwCore decodes them)
  input                     h0_we,
  input                     h1_we,
  input                     th_we,
  input      [7:0]          th_p,              // threshold p = j + 1
  input      [7:0]          lut_waddr,
  input      [31:0]         lut_wdata,
  input                     lut_wset,
  // the issue
  input                     tset,              // lane table set of the job
  input                     md_ar,             // ARITH (else softmax)
  input                     ar_mul,
  input                     ar_sqd,
  input      [3:0]          ar_byte,           // first element of the issue: ARITH
  input      [3:0]          sm_byte,           //   softmax
  input      [127:0]        cx_r,              // the current X / Y group
  input      [127:0]        cy_r,
  input                     xc_r,              // X / Y: 0 = byte 0 for all columns
  input                     yc_r,
  input      [15:0]         col_ok,            // column < C
  // softmax
  input      [7:0]          sm_kb,             // row max
  input      [31:0]         sm_sc_r,           // scale, stage 1
  input      [5:0]          sm_sh,             // shift, stage 4
  // the row sum into lane 0's threshold search
  input                     thr_go,
  input  signed [31:0]      thr_val,
  // results
  output     [7:0]          ar_result,         // stage 12
  output     [31:0]         sm_acc,            // stage 1 (lanes 0..3, else 0)
  output     [7:0]          sm_result          // stage 5 (lanes 0..3, else 0)
);
  genvar lv;

  // ---- table writes: one more register, in this lane ----
  // The write data came straight from one register in NPU.v to the tables of
  // all 8 lanes (~10 RAMs each): a 10.5 ns route with no logic. Each lane now
  // takes its own copy one cycle later. A job reads a table at least 3 cycles
  // after the table's last write (NPU_EwCore checks this in simulation:
  // TABLE GAP), so the extra cycle never meets a read.
  // dont_touch: Vivado otherwise merges the 8 lanes' equal copies back
  // into one register (100 MHz: one lane's wdata_q drove another lane's RAMs).
  (* dont_touch = "true" *) reg         h0_we_q, h1_we_q, th_we_q, wset_q;
  (* dont_touch = "true" *) reg  [7:0]  th_p_q, waddr_q;
  (* dont_touch = "true" *) reg  [31:0] wdata_q;
  always @(posedge clk) begin
    h0_we_q <= h0_we;
    h1_we_q <= h1_we;
    th_we_q <= th_we;
    wset_q  <= lut_wset;
    th_p_q  <= th_p;
    waddr_q <= lut_waddr;
    wdata_q <= lut_wdata;
  end

  // ---- tables of this lane (copies: 8 reads per cycle in all) ----
  // two sets (ping-pong: the next job's table loads while this job reads
  // the other set); 256 x 32 per set, both in one RAMB18
  reg  [31:0] h0 [0:511];
  reg  [31:0] h1 [0:511];
  always @(posedge clk) begin
    if (h0_we_q) h0[{wset_q, waddr_q}] <= wdata_q;
    if (h1_we_q) h1[{wset_q, waddr_q}] <= wdata_q;
  end

  // ---- stage 1: table reads ----
  wire [3:0]  e  = (md_ar ? ar_byte : sm_byte) + LN;
  wire [7:0]  xb = xc_r ? cx_r[8*e +: 8] : cx_r[7:0];
  wire [7:0]  yb = yc_r ? cy_r[8*e +: 8] : cy_r[7:0];
  wire [7:0]  kl = sm_kb - xb;                 // softmax: mx - x, 0 .. 255
  wire [7:0]  ix = md_ar ? (xb ^ 8'h80) : kl;  // ARITH index: the byte + 128
  wire [7:0]  iy = md_ar ? (yb ^ 8'h80) : kl;
  reg  signed [31:0] hx_r, hy_r;
  reg         lok_r;                           // column valid (STAT sum)
  always @(posedge clk) begin
    hx_r  <= h0[{tset, ix}];
    hy_r  <= h1[{tset, iy}];
    lok_r <= col_ok[e];
  end

  // ---- softmax (lanes 0..3) ----
  generate
    if (LN < 4) begin : g_sm
      assign sm_acc = lok_r ? hy_r : 32'd0;
      wire [31:0] hxu = hx_r;                  // exp0 >= 0
      // stage 2 only registers the operands (the DSP's A / B registers) and
      // stage 3 multiplies: the table RAM's output no longer runs through the
      // DSP cascade in one cycle. Same latency as before (stage 2 was the
      // product, stage 3 a copy of it).
      reg  [31:0] sma_r, smb_r;                // stage 2: operands
      (* use_dsp = "yes" *) reg [63:0] spr_r;  // stage 3: scale e
      reg  [31:0] shm_r;                       // stage 4: SRDHM
      reg  [31:0] sdv_r;                       // stage 5: RoundingDivideByPOT
      wire [63:0] shm_w = (spr_r + 64'd1073741824) >> 31;
      wire [31:0] smask = (32'd1 << sm_sh) - 32'd1;
      always @(posedge clk) begin
        sma_r <= hxu;
        smb_r <= sm_sc_r;
        spr_r <= sma_r * smb_r;
        shm_r <= shm_w[31:0];
        sdv_r <= (shm_r >> sm_sh) + (((shm_r & smask) > (smask >> 1)) ? 32'd1 : 32'd0);
      end
      assign sm_result = (sdv_r > 32'd255) ? 8'h7f : (sdv_r[7:0] - 8'd128);
    end
    else begin : g_nosm
      assign sm_acc    = 32'd0;
      assign sm_result = 8'd0;
    end
  endgenerate

  // ---- stages 2..4: combine (ADD: sum; MUL / SQD: one DSP product) ----
  reg  signed [31:0] sum_r, sum2_r, v_r;
  reg  signed [17:0] fa_r, fb_r;
  (* use_dsp = "yes" *) reg signed [35:0] pm_r;
  wire signed [31:0] dif = hx_r - hy_r;
  always @(posedge clk) begin
    sum_r  <= hx_r + hy_r;
    fa_r   <= ar_mul ? hx_r[17:0] : dif[17:0];
    fb_r   <= ar_mul ? hy_r[17:0] : dif[17:0];
    pm_r   <= fa_r * fb_r;
    sum2_r <= sum_r;
    v_r    <= (LN == 0 && thr_go) ? thr_val :
              (ar_mul || ar_sqd) ? pm_r[31:0] : sum2_r;
  end

  // ---- stages 5..12: one tree level per stage ----
  // t is stored as a search tree, one RAM per level: t[j] with p = j + 1 =
  // (2n + 1) * 2^(7 - s) at level s, node n. Levels 0..5 in LUTRAM (read in
  // their stage); levels 6 and 7 (128 / 256 words, most of the LUTRAM) in a
  // block RAM each, read one stage early: the address is the stage before's
  // next node bits (snx), the registered output lines up with v_s / n_s like
  // a LUTRAM read
  wire signed [31:0] sv  [0:8];                // value at level s
  wire [7:0]         sn  [0:8];                // node bits so far (low s bits)
  wire [7:0]         snx [0:7];                // level s's next node bits (n_s input)
  assign sv[0] = v_r;
  assign sn[0] = 8'd0;
  generate
    for (lv = 0; lv < 8; lv = lv + 1) begin : g_lv
      // p = (2n + 1) * 2^(7 - lv): low 7 - lv bits zero, bit 7 - lv set
      wire        lv_we = th_we_q &&
                          ((th_p_q & ((8'd1 << (8 - lv)) - 8'd1)) == (8'd1 << (7 - lv)));
      wire [31:0] node;
      if (lv == 0) begin : g_root
        reg [31:0] tl [0:1];                   // t[127] of each set
        always @(posedge clk) if (lv_we) tl[wset_q] <= wdata_q;
        assign node = tl[tset];
      end
      else if (lv < 6) begin : g_nodes
        reg [31:0] tl [0:(2<<lv)-1];           // level lv nodes of each set
        wire [7:0]  wn = th_p_q >> (8 - lv);
        always @(posedge clk) if (lv_we) tl[{wset_q, wn[lv-1:0]}] <= wdata_q;
        assign node = tl[{tset, sn[lv][lv-1:0]}];
      end
      else begin : g_bram
        (* ram_style = "block" *) reg [31:0] tl [0:(2<<lv)-1];
        reg  [31:0] tq_r;                      // node of the next stage's element
        wire [7:0]  wn = th_p_q >> (8 - lv);
        always @(posedge clk) begin
          if (lv_we) tl[{wset_q, wn[lv-1:0]}] <= wdata_q;
          tq_r <= tl[{tset, snx[lv-1][lv-1:0]}];
        end
        assign node = tq_r;
      end
      reg  signed [31:0] v_s;
      reg  [7:0]         n_s;
      assign snx[lv] = {sn[lv][6:0], (sv[lv] >= $signed(node))};
      always @(posedge clk) begin
        v_s <= sv[lv];
        n_s <= snx[lv];
      end
      assign sv[lv+1] = v_s;
      assign sn[lv+1] = n_s;
    end
  endgenerate

  // count of thresholds <= v, as int8: count - 128
  assign ar_result = sn[8] ^ 8'h80;
endmodule
