`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: NPU_CmdQueue
// Description: Command queue of the final project NPU (NPU.v, "Command
// queue"). The CPU's command (NPU_start; the ports hold until NPU_done)
// either goes into the queue (q_push: done the next cycle) or waits until
// the queue is empty and runs directly. The command the top FSM takes is in
// c_* (the queue's head, or the CPU's direct command) from c_start until
// command_done. With q_err (a queued command failed) the queued commands
// left are dropped.
//
//   queued   funct3 3 and a settings command, LOAD_A / B / Q or RUN without
//            rs2[0], or EW_RUN without D-cache work (or with rs2[3])
//   direct   anything else (c_f3 = funct3, 3 read as 1)
//
// Contract
//   1. c_* hold from c_start until command_done (c_busy).
//   2. Order: the queue is FIFO; a direct command waits for an empty queue.
//   3. Reset: empty, no command.
//
// Author: final project NPU
// History: 2026-12-18  from NPU.v
//////////////////////////////////////////////////////////////////////////////////


module NPU_CmdQueue #(
  parameter QB = 3                              // depth 2^QB
) (
  input                     clk,
  input                     rst_n,
  // CPU
  input                     NPU_start,
  input      [2:0]          funct3_i,
  input      [6:0]          cpu_f7,
  input      [31:0]         rs1_i,
  input      [31:0]         rs2_i,
  output                    q_push,             // the CPU's command went into the queue
  // the command
  input                     command_done,       // the top FSM finished c_*
  input                     q_err,              // a queued command failed: drop the rest
  output reg                c_busy_r,
  output reg                c_q_r,              // c_* came from the queue
  output reg                c_start_r,          // Pulse: c_* is new
  output reg [6:0]          c_f7_r,
  output reg [2:0]          c_f3_r,
  output reg [31:0]         c_rs1_r,
  output reg [31:0]         c_rs2_r,
  output reg [QB:0]         q_n_r               // queued commands
);
  localparam integer  QD = 1 << QB;
  localparam [2:0]    F3_QUE   = 3'd3;

  wire        cpu_qable = (funct3_i[2:0] == F3_QUE) &&
                          ((cpu_f7 <= 7'h08) ||
                           ((cpu_f7 == 7'h10 || cpu_f7 == 7'h11 || cpu_f7 == 7'h12 ||
                             cpu_f7 == 7'h13) && !rs2_i[0]) ||
                           (cpu_f7 == 7'h16 && (!rs2_i[0] || rs2_i[3])));

  reg  [70:0] q_mem [0:QD-1];                   // {funct7, rs1, rs2}
  reg  [QB-1:0] q_wp_r, q_rp_r;
  wire        q_empty = (q_n_r == 0);
  wire        q_full  = (q_n_r == QD);
  wire [70:0] q_head  = q_mem[q_rp_r];

  reg         cpu_pend_r;                       // the CPU's command waits

  wire        cpu_req  = NPU_start || cpu_pend_r;
  assign      q_push   = cpu_req && cpu_qable && !q_full;
  wire        c_ld_q   = !c_busy_r && !q_empty;
  wire        q_drop   = c_ld_q && q_err;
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
endmodule
