`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: dcache_coh_port
// Description: Lab 5 hardware cache coherence, CPU side. The NPU asks for
// one D-cache line at a time (NPU_CohMaint):
//   clean  write the line back if it is dirty, keep it valid
//   flush  write the line back if it is dirty, then invalidate it
// This port borrows dcache_pro's request inputs for the line, using the
// same flush_i / writeback_i operations as a Zicbom CBO from the LSU.
//
// When the port may take the D-cache: the NPU only asks while the CPU
// waits for an NPU custom instruction in EX. An older load / store may
// still be in flight in MEM (a non-memory instruction can run ahead of
// it), so a line starts only while MEM is idle (mem_idle = no request in
// flight and none being dispatched). Nothing younger than the NPU
// instruction can reach MEM before NPU_done, so MEM stays idle for the
// rest of the walk and every CPU store before the instruction is already
// in the D-cache.
//
// MEM ignores the D-cache response pulse of a line: its fast path is idle
// and mmu_cache_ctrl only forwards responses while it waits for one.
//
// Range walk (final project): line addresses are 32-byte aligned, so
// req_addr[1:0] carries an opcode and no new wire crosses the block design.
//   op 0  line clean / flush of req_addr[31:5] (above)
//   op 1  set the range end: line req_addr[31:5] is the first one past it;
//         acked at once, the D-cache is not used
//   op 2  walk every set of the D-cache and clean / flush (req_flush) the
//         lines in [req_addr[31:5], end): one cycle per set plus the
//         write-backs, so a large range costs ~520 cycles instead of one
//         request per line
//
//   | State  | Work                                    | Event -> next          |
//   |--------|-----------------------------------------|------------------------|
//   | P_IDLE | wait for a request                      | req && MEM idle && the |
//   |        |                                         | D-cache ready -> P_ISSUE|
//   | P_ISSUE| drive flush_i / writeback_i, line addr  | -> P_WAIT              |
//   | P_WAIT | the D-cache writes back (WM / WMEND)    | dcache_vld -> P_IDLE,  |
//   |        |                                         | ack                    |
//   | P_WALK | dcache_pro walks the sets (CL_SCAN ...) | walk_done -> P_IDLE,   |
//   |        |                                         | ack                    |
//
// Contract
//   1. Work: one line operation per request.
//   2. Acceptance: req_valid is held with req_addr / req_flush until ack.
//   3. Stability: dc_* are driven only while sel is high.
//   4. Timing: a clean line takes 3 cycles; a dirty line adds the write-back;
//      op 1 takes 1 cycle; op 2 takes 512 cycles plus the write-backs.
//   5. Done: ack pulses once per line, after the D-cache finished it (after
//      the write response of a write-back).
//   6. Reset: back to P_IDLE.
//
// Author: Lab 5 hardware coherence
// History: 2026-11-23  first version
//          2026-12-10  range walk (op 1 / op 2)
//////////////////////////////////////////////////////////////////////////////////


module dcache_coh_port (
  // Global
  input             clk,                  // Rising-edge clock
  input             rst_n,                // Active-low reset

  // NPU line requests
  input             req_valid,            // A line request is offered
  input             req_flush,            // 1: flush, 0: clean
  input      [31:0] req_addr,             // Line-aligned byte address
  output reg        ack,                  // Pulse: the line is done

  // CPU state
  input             mem_idle,             // No MEM access in flight or starting
  input             dcache_ready,         // dcache_pro is in IDLE
  input             dcache_vld,           // dcache_pro's response pulse
  input             dcache_walk_done,     // dcache_pro's range walk finished

  // D-cache request override
  output            sel,                  // The port drives the D-cache inputs
  output     [31:0] dc_addr,              // cpu_daddr_i
  output            dc_flush,             // flush_i
  output            dc_writeback,         // writeback_i
  output            dc_walk,              // walk_i (level)
  output            dc_walk_flush,        // walk_flush_i
  output     [26:0] dc_walk_lo,           // walk_lo_i: first line
  output     [26:0] dc_walk_hi           // walk_hi_i: first line past the range
);
  localparam [1:0] P_IDLE  = 2'd0,
                   P_ISSUE = 2'd1,
                   P_WAIT  = 2'd2,
                   P_WALK  = 2'd3;

  localparam [1:0] OP_LINE = 2'd0,
                   OP_END  = 2'd1,
                   OP_WALK = 2'd2;

  reg [1:0]  state_cs;
  reg [1:0]  state_ns;
  reg [31:0] addr_r;
  reg        flush_r;
  reg [26:0] hi_r;

  wire       req_end = (req_addr[1:0] == OP_END);
  wire       take = (state_cs == P_IDLE) && req_valid && !ack && mem_idle && dcache_ready;
  wire       take_walk = take && (req_addr[1:0] == OP_WALK);
  wire       take_line = take && !req_end && !take_walk;   // op 0 (op 3: like op 0)

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n)
      state_cs <= P_IDLE;
    else
      state_cs <= state_ns;
  end

  always @(*) begin
    state_ns = state_cs;
    case (state_cs)
      P_IDLE:  if (take_line)       state_ns = P_ISSUE;
               else if (take_walk)  state_ns = P_WALK;
      P_ISSUE:                      state_ns = P_WAIT;
      P_WAIT:  if (dcache_vld)      state_ns = P_IDLE;
      P_WALK:  if (dcache_walk_done) state_ns = P_IDLE;
      default:                 state_ns = P_IDLE;
    endcase
  end

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      addr_r  <= 32'd0;
      flush_r <= 1'b0;
      hi_r    <= 27'd0;
      ack     <= 1'b0;
    end
    else begin
      ack <= ((state_cs == P_WAIT) && dcache_vld) || ((state_cs == P_WALK) && dcache_walk_done) ||
             (take && req_end);
      if (take && req_end)
        hi_r <= req_addr[31:5];
      else if (take) begin
        addr_r  <= {req_addr[31:5], 5'd0};
        flush_r <= req_flush;
      end
    end
  end

  // sel (= state_cs != P_IDLE) as its own register: it selects the D-cache
  // address in MEM.v, so the coherence address reaches the cache's arrays
  // through one LUT less than a decode of state_cs
  reg sel_q;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) sel_q <= 1'b0;
    else        sel_q <= (state_ns != P_IDLE);
  end
  assign sel           = sel_q;
  assign dc_walk       = (state_cs == P_WALK);
  assign dc_walk_flush = flush_r;
  assign dc_walk_lo    = addr_r[31:5];
  assign dc_walk_hi    = hi_r;
  assign dc_addr      = addr_r;
  assign dc_flush     = (state_cs == P_ISSUE) && flush_r;
  assign dc_writeback = (state_cs == P_ISSUE) && !flush_r;
endmodule
