`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: IterDivider
// Description: RV32M DIV / DIVU / REM / REMU, iterative restoring division,
// two quotient bits a cycle (radix 4 as two radix-2 steps in series). It
// replaces SRTDivider (fully unrolled, 21 stages, about 3.9k LUTs): the CPU
// holds EX until DIV_done, so one division is in flight at a time and the
// unrolled stages sat idle.
//
// On magnitudes |a| / |b|; signs applied at the end:
//   quotient  negative when signed and sign(a) != sign(b)
//   remainder negative when signed and a < 0
// Special cases (RISC-V spec):
//   b = 0              -> quotient all ones, remainder a
//   -2^31 / -1 (signed) -> quotient -2^31, remainder 0 (falls out of the
//                         magnitudes: |a| = 2^31, |b| = 1)
//
//   | State  | Work                                  | Event -> next      |
//   |--------|---------------------------------------|--------------------|
//   | D_IDLE | wait                                  | start -> D_ABS     |
//   | D_ABS  | magnitudes of the latched operands    | -> D_ITER          |
//   | D_ITER | two restoring steps a cycle           | 16th -> D_FIN      |
//   | D_FIN  | signs / special cases, result register| -> D_IDLE (done)   |
//
// Contract
//   1. Work: one RV32M division or remainder per start.
//   2. Acceptance: start is a pulse; operands and MUL_DIV_ctrl sampled with
//      it. A start while busy restarts with the new operands (the older one
//      gives no done).
//   3. Timing: DIV_done 19 cycles after start.
//   4. Done: DIV_done pulses once per accepted start (not restarted).
//   5. Stability: DIV_out holds from DIV_done until the next result.
//   6. Reset: back to D_IDLE, DIV_done low.
//
// Author: final project
// History: 2026-12-12  first version (replaces SRTDivider: LUTs)
//////////////////////////////////////////////////////////////////////////////////
module IterDivider (
    // Global
    input  wire         clk,                // clock
    input  wire         rst_n,              // reset, active low

    // Request
    input  wire         start,              // pulse: divide remainder / divisor
    input  wire [2:0]   MUL_DIV_ctrl,       // [1] remainder, [0] unsigned
    input  wire [31:0]  remainder,          // dividend (rs1)
    input  wire [31:0]  divisor,            // divisor (rs2)

    // Result
    output wire [31:0]  DIV_out,            // quotient or remainder
    output wire         DIV_done            // pulse: DIV_out valid
);

    localparam [1:0] D_IDLE = 2'd0,
                     D_ABS  = 2'd1,
                     D_ITER = 2'd2,
                     D_FIN  = 2'd3;
    localparam [3:0] LAST_ITER = 4'd15;     // 16 cycles of two bits

    // one restoring step: shift in the next dividend bit, subtract if it fits
    // in: {rem, quotient register}; out: {rem', quotient register'}
    function [63:0] div_step;
        input [31:0] rem;
        input [31:0] quo;
        input [31:0] den;
        reg   [32:0] sh;
        reg   [33:0] diff;
        begin
            sh   = {rem, quo[31]};
            diff = {1'b0, sh} - {2'b00, den};
            if (!diff[33]) div_step = {diff[31:0], quo[30:0], 1'b1};
            else           div_step = {sh[31:0],   quo[30:0], 1'b0};
        end
    endfunction

    reg  [1:0]  state_cs, state_ns;
    reg  [3:0]  iter_r;
    reg  [31:0] a_r, b_r;                   // operands as given
    reg         uns_r, rem_sel_r;
    reg  [31:0] quo_r;                      // dividend bits out, quotient bits in
    reg  [31:0] rem_r;                      // partial remainder (< |b|)
    reg  [31:0] den_r;                      // |b|
    reg  [31:0] out_r;
    reg         done_r;

    wire a_neg = !uns_r && a_r[31];
    wire b_neg = !uns_r && b_r[31];
    wire b_zero = (b_r == 32'd0);

    wire [63:0] step1 = div_step(rem_r, quo_r, den_r);
    wire [63:0] step2 = div_step(step1[63:32], step1[31:0], den_r);

    wire [31:0] q_fin = (a_neg ^ b_neg) ? (32'd0 - quo_r) : quo_r;
    wire [31:0] r_fin = a_neg ? (32'd0 - rem_r) : rem_r;

    // FSM
    always @(*) begin
        state_ns = state_cs;
        case (state_cs)
            D_IDLE:  state_ns = D_IDLE;
            D_ABS:   state_ns = D_ITER;
            D_ITER:  state_ns = (iter_r == LAST_ITER) ? D_FIN : D_ITER;
            D_FIN:   state_ns = D_IDLE;
            default: state_ns = D_IDLE;
        endcase
        if (start) state_ns = D_ABS;
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) state_cs <= D_IDLE;
        else        state_cs <= state_ns;
    end

    // Datapath
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            iter_r    <= 4'd0;
            a_r       <= 32'd0;
            b_r       <= 32'd0;
            uns_r     <= 1'b0;
            rem_sel_r <= 1'b0;
            quo_r     <= 32'd0;
            rem_r     <= 32'd0;
            den_r     <= 32'd0;
            out_r     <= 32'd0;
            done_r    <= 1'b0;
        end else begin
            done_r <= 1'b0;
            if (start) begin
                a_r       <= remainder;
                b_r       <= divisor;
                uns_r     <= MUL_DIV_ctrl[0];
                rem_sel_r <= MUL_DIV_ctrl[1];
            end else begin
                case (state_cs)
                    D_ABS: begin
                        quo_r  <= a_neg ? (32'd0 - a_r) : a_r;
                        den_r  <= b_neg ? (32'd0 - b_r) : b_r;
                        rem_r  <= 32'd0;
                        iter_r <= 4'd0;
                    end
                    D_ITER: begin
                        quo_r  <= step2[31:0];
                        rem_r  <= step2[63:32];
                        iter_r <= iter_r + 4'd1;
                    end
                    D_FIN: begin
                        if (rem_sel_r) out_r <= b_zero ? a_r : r_fin;
                        else           out_r <= b_zero ? 32'hffff_ffff : q_fin;
                        done_r <= 1'b1;
                    end
                    default: begin
                        iter_r <= iter_r;
                    end
                endcase
            end
        end
    end

    assign DIV_out  = out_r;
    assign DIV_done = done_r;

endmodule
