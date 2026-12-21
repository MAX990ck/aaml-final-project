`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: NPU_ABuf
// Description: NPU_GemmCore's A buffer, moved as it was: 4 banks of 32 bits
// (a 128-bit word per address, 2^A_AW words). Two ports per bank: B reads
// for the GEMM stream (or the EW core while no compute job runs); A writes
// (loader, EW / GEMM output to A) or, while a compute job streams, the EW
// core's reads in cycles without a write (one address per port, so each
// bank stays a true dual-port BRAM). With ROWS other than 16 (20) each bank
// is split by word parity and a gearbox makes the array row (ROWS bytes from
// lane a_phase of word a_rd_addr on, into the next word).
//
// Contract
//   1. a_row / a_first_d: the cycle after a_rd_en (a_first_d every cycle:
//      0 without a read).
//   2. ew_rdata: the cycle after a granted ew_rd_en (port B while job_r is
//      low, else port A when no write).
//   3. a_we / a_we2 / l_we never write the same bank.
//   4. ROWS = 16 or 20.
//
// Author: final project NPU
// History: 2026-12-18  from NPU_GemmCore.v
//////////////////////////////////////////////////////////////////////////////////


module NPU_ABuf #(
  parameter integer ROWS = 16,
  parameter integer A_AW = 13
) (
  input                     clk,
  input                     rst_n,
  input                     job_r,              // a compute job streams (port B is the GEMM's)
  // the GEMM's reads (NPU_GemmSeq)
  input                     a_rd_en,
  input      [A_AW-1:0]     a_rd_addr,
  input      [1:0]          a_phase,
  input                     a_first,
  output     [ROWS*8-1:0]   a_row,              // the array row read last cycle
  output reg                a_first_d,
  // writes
  input                     a_we,
  input      [A_AW+1:0]     a_waddr,
  input      [31:0]         a_wdata,
  input                     a_we2,
  input      [31:0]         a_wdata2,
  input                     l_we,
  input      [A_AW+1:0]     l_waddr,
  input      [31:0]         l_wdata,
  // the EW core's reads
  input                     ew_rd_en,
  input      [A_AW-1:0]     ew_rd_addr,
  output                    ew_rd_gnt,
  output     [127:0]        ew_rdata
);
  reg [127:0]          ew_qa;                     // port A data (EW)
  reg                  ew_from_a_r;               // the EW read of last cycle went to port A
  wire [127:0]         a_rdata;                   // port B: the word read last cycle (EW)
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
`ifndef SYNTHESIS
        // simulation: start at 0 like the FPGA's BRAM after configuration.
        // With ROWS = 20 the array reads A bytes past K (they meet zero
        // weights, b_zero); never written, they would be x and x * 0 = x.
        integer zi;
        initial for (zi = 0; zi < (1 << A_AW); zi = zi + 1) mem[zi] = 32'd0;
`endif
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
      // (the sums for both sources, then the mux: ew_gnt_b comes late, from
      // the EW issue logic, and used to sit in front of the even half's
      // incrementer; the address is the same)
      wire [A_AW-2:0] ew_hi  = ew_rd_addr[A_AW-1:1];
      // (keep: Vivado's resource sharing otherwise folds the two sums back
      // into one incrementer behind the mux)
      (* keep = "true" *) wire [A_AW-2:0] ew_ev = ew_hi + ew_rd_addr[0];
      wire [A_AW-2:0] ar_hi  = a_rd_addr[A_AW-1:1];
      (* keep = "true" *) wire [A_AW-2:0] ar_ev = ar_hi + a_rd_addr[0];
      wire [A_AW-2:0] rd_hi  = ew_gnt_b ? ew_hi : ar_hi;  // = a_rd_mux[A_AW-1:1]
      wire [A_AW-2:0] rd_ev  = ew_gnt_b ? ew_ev : ar_ev;  // even half: W or W + 1
      reg  [255:0]    q_b;                              // {lane, half}: q_b[64 * lane + 32 * half]
      reg  [255:0]    q_a;
      reg             w0_b, w0_a;                       // W odd
      reg  [1:0]      ph_b;
      for (ab = 0; ab < 8; ab = ab + 1) begin : g_abank
        localparam integer LN = ab / 2;                 // lane
        localparam integer HF = ab % 2;                 // word parity
        reg  [31:0]     mem [0:(1<<(A_AW-1))-1];
`ifndef SYNTHESIS
        // simulation: start at 0 like the FPGA's BRAM after configuration.
        // With ROWS = 20 the array reads A bytes past K (they meet zero
        // weights, b_zero); never written, they would be x and x * 0 = x.
        integer zi;
        initial for (zi = 0; zi < (1 << (A_AW-1)); zi = zi + 1) mem[zi] = 32'd0;
`endif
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
endmodule
