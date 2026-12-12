`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: NPU_CohMaint
// Description: Hardware cache maintenance of one byte range, Lab 5. Walks
// the 32-byte D-cache lines that overlap [addr, addr + byte_count) and asks
// the CPU's D-cache, line by line, to
//   clean  (flush = 0): write a dirty line back, keep it valid
//   flush  (flush = 1): write a dirty line back, then invalidate it
// through the coherence port (CPU / Backend_top / dcache_coh_port). A line
// request stays up until its ack; the ack comes once the D-cache finished
// the line, after the write response of a write-back, so the line's data is
// in DDR when the next line is requested and when done pulses.
//
// A range of WALK_MIN lines or more is not walked line by line: the
// D-cache walks its own sets once (dcache_coh_port op 1 / op 2), which
// costs ~520 cycles plus the write-backs instead of ~40 cycles per line.
// The two requests (low 2 address bits = opcode):
//   {first line past the range, 5'b00001}   op 1: set the range end
//   {first line,                5'b00010}   op 2: walk, clean / flush
//
// Contract
//   1. Work: any byte_count; 0 finishes at once without requests.
//   2. Acceptance: start is a one-cycle pulse while busy is low; it samples
//      addr, byte_count and flush.
//   3. Stability: coh_req_* hold while coh_req_valid && !coh_req_ack.
//   4. Timing: one request in flight; the next request follows the ack.
//   5. Done: done pulses once per start, after the last line's ack.
//   6. Abort / reset: no abort; reset returns to idle.
//
// Author: Lab 5 hardware coherence
// History: 2026-11-23  first version
//          2026-12-10  set walk for large ranges
//////////////////////////////////////////////////////////////////////////////////


module NPU_CohMaint #(
  parameter WALK_MIN = 16                 // lines; at least this many -> set walk
) (
  // Global
  input             clk,                  // Rising-edge clock
  input             rst_n,                // Active-low reset

  // Job
  input             start,                // Pulse: maintain one range
  input      [31:0] addr,                 // First byte, any alignment
  input      [31:0] byte_count,           // Bytes, 0 = nothing
  input             flush,                // 1: write back + invalidate
  output            busy,                 // A range is being walked
  output            done,                 // Pulse: range finished

  // Coherence port to the CPU's D-cache
  output            coh_req_valid,        // A line request is offered
  output            coh_req_flush,        // 1: flush, 0: clean
  output     [31:0] coh_req_addr,         // Line-aligned byte address
  input             coh_req_ack           // Pulse: the line is done
);
  localparam LINE_BITS = 5;               // 32-byte D-cache lines

  reg                  busy_r;
  reg                  done_r;
  reg                  flush_r;
  reg  [31-LINE_BITS:0] line_r;           // line being requested
  reg  [31-LINE_BITS:0] last_r;           // last line of the range
  reg                  walk_r;            // walk mode
  reg                  wend_r;            // walk mode: op 1 (range end) pending

  wire [32:0]          end_byte  = {1'b0, addr} + {1'b0, byte_count} - 33'd1;
  wire                 empty     = (byte_count == 32'd0);
  wire                 line_last = (line_r == last_r);
  wire [31-LINE_BITS:0] n_lines  = end_byte[31:LINE_BITS] - addr[31:LINE_BITS] + 1'b1;
  wire                 use_walk  = (n_lines >= WALK_MIN);

  assign busy          = busy_r;
  assign done          = done_r;
  assign coh_req_valid = busy_r;
  assign coh_req_flush = flush_r;
  assign coh_req_addr  = !walk_r ? {line_r, {LINE_BITS{1'b0}}} :
                         wend_r  ? {last_r + 1'b1, {(LINE_BITS-2){1'b0}}, 2'd1} :
                                   {line_r, {(LINE_BITS-2){1'b0}}, 2'd2};

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      busy_r  <= 1'b0;
      done_r  <= 1'b0;
      flush_r <= 1'b0;
      line_r  <= {(32-LINE_BITS){1'b0}};
      last_r  <= {(32-LINE_BITS){1'b0}};
      walk_r  <= 1'b0;
      wend_r  <= 1'b0;
    end
    else begin
      done_r <= 1'b0;
      if (start && !busy_r) begin
        flush_r <= flush;
        line_r  <= addr[31:LINE_BITS];
        last_r  <= end_byte[31:LINE_BITS];
        walk_r  <= use_walk;
        wend_r  <= use_walk;
        busy_r  <= !empty;
        done_r  <= empty;
      end
      else if (busy_r && coh_req_ack && wend_r) begin
        wend_r <= 1'b0;
      end
      else if (busy_r && coh_req_ack) begin
        if (walk_r || line_last) begin
          busy_r <= 1'b0;
          done_r <= 1'b1;
        end
        else begin
          line_r <= line_r + {{(31-LINE_BITS){1'b0}}, 1'b1};
        end
      end
    end
  end
endmodule
