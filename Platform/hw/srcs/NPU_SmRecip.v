`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: NPU_SmRecip
// Description: The softmax row reciprocal of tflite::reference_ops::Softmax
// (int8), bit-exact: for a row sum s > 0
//   scale = tflite::GetReciprocal(s, 12, &nbits)
//   shift = nbits + 31 - 8 = 35 - clz(s)
// GetReciprocal is gemmlowp's one_over_one_plus_x_for_x_in_0_1 (Newton,
// three iterations) on the sum normalized to [1, 2); the steps here are its
// own operations on raw int32 values:
//   c   = clz(s);  hd = (s << c) >> 1           RoundingHalfSum(s' - 1, One)
//   x   = 1515870810 + SRDHM(hd, -1010580540)   48/17 - 32/17 hd       (F2)
//   3x: q = 2^29 - SRDHM(hd, x)                 One - hd x             (F2)
//       x = x + SatShl(SRDHM(x, q), 2)          Rescale<2>(x q)
//   scale = SatShl(x, 1)                        Rescale<0>(ExactMulByPot<-1>)
// SRDHM(a, b) = (a b + 2^30) >>> 31 (equal to gemmlowp's nudge and round
// toward zero for every sign), INT32_MAX for a = b = INT32_MIN; SatShl
// saturates to int32; + and - wrap as in gemmlowp. The sequence was checked
// against GetReciprocal for every s in 1 .. 2^31 - 1.
//
// One signed 32 x 32 product (DSP) per step, 4 cycles a step, 7 steps:
//   | State  | Work                                   | Event -> next     |
//   |--------|----------------------------------------|-------------------|
//   | R_IDLE | wait                                   | start -> R_MUL    |
//   | R_MUL  | product of step k (operands, product,  | 4th cycle: k < 6  |
//   |        | product register, SRDHM); 4th cycle:   |   -> R_MUL (k+1); |
//   |        | update x or q, next operands           |   else -> R_FIN   |
//   | R_FIN  | scale = SatShl(x, 1)                   | -> R_IDLE (done)  |
//
// Contract
//   1. Work: scale and shift of one row sum.
//   2. Acceptance: start is a pulse while busy is low (sum sampled).
//   3. Stability: scale / shift hold from done until the next start.
//   4. Timing: done 30 cycles after start.
//   5. Done: done pulses once per start.
//   6. Reset: back to R_IDLE.
//
// Author: final project NPU
// History: 2026-12-12  first version
//////////////////////////////////////////////////////////////////////////////////


module NPU_SmRecip (
  // Global
  input                     clk,                // Rising-edge clock
  input                     rst_n,              // Active-low reset

  // Command
  input                     start,              // Pulse: one reciprocal
  input      [31:0]         sum,                // row sum (> 0)
  output                    busy,               // a reciprocal runs

  // Result
  output reg                done,               // Pulse: scale / shift valid
  output reg [31:0]         scale,              // GetReciprocal(sum, 12, ...)
  output reg [5:0]          shift               // 35 - clz(sum)
);
  localparam [1:0] R_IDLE = 2'd0,
                   R_MUL  = 2'd1,
                   R_FIN  = 2'd2;

  localparam signed [31:0] C_48_17     = 32'sd1515870810;  // 48/17, F2
  localparam signed [31:0] C_NEG_32_17 = -32'sd1010580540; // -32/17, F2
  localparam signed [31:0] F2_ONE      = 32'sd536870912;   // 1.0, F2
  localparam signed [31:0] I32_MAX     = 32'sh7fffffff;
  localparam signed [31:0] I32_MIN     = 32'sh80000000;
  localparam [2:0]         LAST_STEP   = 3'd6;

  // SatShl(x, e) for e = 1, 2: x << e, saturated to int32
  function signed [31:0] sat_shl;
    input signed [31:0] x;
    input [1:0]         e;
    reg   signed [31:0] th;
    begin
      th = (e == 2'd1) ? 32'sh3fffffff : 32'sh1fffffff;
      if (x > th)
        sat_shl = I32_MAX;
      else if (x < -th)
        sat_shl = I32_MIN;
      else
        sat_shl = x <<< e;
    end
  endfunction

  // count of leading zeros
  function [5:0] clz32;
    input [31:0] v;
    integer      i;
    reg          found;
    begin
      clz32 = 6'd32;
      found = 1'b0;
      for (i = 31; i >= 0; i = i - 1) begin
        if (!found && v[i]) begin
          clz32 = 6'd31 - i[5:0];
          found = 1'b1;
        end
      end
    end
  endfunction

  reg  [1:0]          rs_cs, rs_ns;
  reg  [2:0]          step_r;                   // 0 .. 6
  reg  [1:0]          cnt_r;                    // cycle of the step
  reg  signed [31:0]  hd_r;                     // half denominator (F0)
  reg  signed [31:0]  x_r;                      // estimate (F2)
  reg  signed [31:0]  ma_r, mb_r;               // operands
  reg                 ov_r [0:1];               // both INT32_MIN, along the product
  (* use_dsp = "yes" *) reg signed [63:0] pm_r; // product
  reg  signed [63:0]  pr_r;                     // product register
  reg  signed [31:0]  res_r;                    // SRDHM

  wire [5:0]          c_w   = clz32(sum);
  wire [31:0]         nrm_w = sum << c_w;       // bit 31 set (sum > 0)
  wire signed [63:0]  rnd_w = pr_r + 64'sd1073741824;
  wire                upd   = (rs_cs == R_MUL) && (cnt_r == 2'd3);   // res_r valid

  // step results: step 0 and the even steps give x, the odd steps q
  wire signed [31:0]  x0_w  = C_48_17 + res_r;
  wire signed [31:0]  q_w   = F2_ONE - res_r;
  wire signed [31:0]  xn_w  = x_r + sat_shl(res_r, 2'd2);

  assign busy = (rs_cs != R_IDLE);

  // ---------------- FSM ----------------
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) rs_cs <= R_IDLE;
    else        rs_cs <= rs_ns;
  end

  always @(*) begin
    rs_ns = rs_cs;
    case (rs_cs)
      R_IDLE:  if (start)                         rs_ns = R_MUL;
      R_MUL:   if (upd && step_r == LAST_STEP)    rs_ns = R_FIN;
      R_FIN:                                      rs_ns = R_IDLE;
      default:                                    rs_ns = R_IDLE;
    endcase
  end

  // ---------------- product pipeline ----------------
  always @(posedge clk) begin
    pm_r     <= ma_r * mb_r;
    pr_r     <= pm_r;
    ov_r[0]  <= (ma_r == I32_MIN) && (mb_r == I32_MIN);
    ov_r[1]  <= ov_r[0];
    res_r    <= ov_r[1] ? I32_MAX : rnd_w[62:31];
  end

  // ---------------- steps ----------------
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      step_r <= 3'd0;
      cnt_r  <= 2'd0;
      hd_r   <= 32'sd0;
      x_r    <= 32'sd0;
      ma_r   <= 32'sd0;
      mb_r   <= 32'sd0;
      done   <= 1'b0;
      scale  <= 32'd0;
      shift  <= 6'd0;
    end
    else begin
      done <= 1'b0;
      case (rs_cs)
        R_IDLE: begin
          if (start) begin
            hd_r   <= {1'b0, nrm_w[31:1]};
            ma_r   <= {1'b0, nrm_w[31:1]};
            mb_r   <= C_NEG_32_17;
            shift  <= 6'd35 - c_w;
            step_r <= 3'd0;
            cnt_r  <= 2'd0;
          end
        end
        R_MUL: begin
          cnt_r <= cnt_r + 1'b1;
          if (upd) begin
            step_r <= step_r + 1'b1;
            if (step_r == 3'd0) begin           // x = 48/17 - 32/17 hd
              x_r  <= x0_w;
              ma_r <= hd_r;
              mb_r <= x0_w;
            end
            else if (step_r[0]) begin           // q = One - hd x
              ma_r <= x_r;
              mb_r <= q_w;
            end
            else begin                          // x += Rescale<2>(x q)
              x_r  <= xn_w;
              ma_r <= hd_r;
              mb_r <= xn_w;
            end
          end
        end
        R_FIN: begin
          scale <= sat_shl(x_r, 2'd1);
          done  <= 1'b1;
        end
        default: begin
          step_r <= 3'd0;
        end
      endcase
    end
  end
endmodule
