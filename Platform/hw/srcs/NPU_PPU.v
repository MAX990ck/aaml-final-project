`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: NPU_PPU
// Description: One requantization lane of the final project NPU: int32
// accumulator -> int8, bit-exact with TFLM's FullyConnected output stage
// (double-rounding MultiplyByQuantizedMultiplier, TFLITE_SINGLE_ROUNDING off):
//   x   = acc + bias                                   (int32, wraps)
//   xl  = x * 2^left_shift,  left_shift  = max(shift, 0)
//   h   = SaturatingRoundingDoublingHighMul(xl, mult)
//       = (xl * mult + nudge) / 2^31, truncated toward zero,
//         nudge = 2^30 if xl * mult >= 0 else 1 - 2^30
//   r   = RoundingDivideByPOT(h, right_shift), right_shift = max(-shift, 0)
//   y   = clamp(r + out_zp, act_min, act_max)          (int8)
//
//   stage | work
//   ------|---------------------------------------------
//   1     | x = acc + bias, split shift
//   2     | xl = x << left_shift
//   3, 4  | p = xl * mult (32 x 32, DSP48E1 with M / P registers)
//   5     | h = SRDHM rounding / truncation
//   6     | r = rounding right shift
//   7     | y = clamp(r + out_zp)
//
// Contract
//   1. Work: y as above for every in_valid cycle.
//   2. Acceptance: one input per cycle, no stall (the caller only issues
//      when the output side has room).
//   3. Stability: none, every input is registered in stage 1.
//   4. Timing: out_valid / out_data LAT = 7 cycles after in_valid.
//   5. Valid: out_valid marks out_data.
//   6. Reset: clears the valid pipeline (data registers need no reset).
//
// Author: final project NPU
// History: 2026-12-10  first version
//////////////////////////////////////////////////////////////////////////////////


module NPU_PPU (
  // Global
  input                     clk,                // Rising-edge clock
  input                     rst_n,              // Active-low reset

  // Control
  input                     in_valid,           // acc and the params are valid
  output                    out_valid,          // out_data is valid

  // Data
  input      signed [31:0]  acc,                // int32 accumulator
  input      signed [31:0]  bias,               // int32 bias (+ folded input zp)
  input      signed [31:0]  mult,               // quantized multiplier, >= 0
  input      signed [5:0]   shift,              // -31..30, negative = right
  input      signed [7:0]   out_zp,             // output zero point
  input      signed [7:0]   act_min,            // clamp low
  input      signed [7:0]   act_max,            // clamp high
  output reg signed [7:0]   out_data            // requantized int8
);
  localparam LAT = 7;
  localparam signed [31:0] INT32_MIN = 32'sh8000_0000;
  localparam signed [31:0] INT32_MAX = 32'sh7fff_ffff;

  reg [LAT-1:0] vld_r;

  // stage 1
  reg signed [31:0] x_s1;
  reg        [4:0]  ls_s1;
  reg        [4:0]  rs_s1;
  reg signed [31:0] mult_s1;
  // stage 2
  reg signed [31:0] xl_s2;
  reg        [4:0]  rs_s2;
  reg signed [31:0] mult_s2;
  // stages 3, 4 (DSP: MREG, PREG)
  reg signed [63:0] p_s3;
  reg signed [63:0] p_s4;
  reg               sat_s3;
  reg               sat_s4;
  reg        [4:0]  rs_s3;
  reg        [4:0]  rs_s4;
  // stage 5
  reg signed [31:0] h_s5;
  reg        [4:0]  rs_s5;
  // stage 6
  reg signed [31:0] r_s6;

  // per-layer params are stable while a job runs: used directly in stage 7
  wire signed [63:0] nudge;
  wire signed [63:0] v;
  wire signed [63:0] v_shr;
  wire signed [31:0] h_trunc;
  wire        [31:0] mask;
  wire        [31:0] remainder;
  wire        [31:0] threshold;
  wire signed [31:0] h_shr;            // own signed wire: >>> stays arithmetic
  wire signed [31:0] y;

  assign out_valid = vld_r[LAT-1];

  // ---------------- valid pipeline ----------------
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      vld_r <= {LAT{1'b0}};
    end
    else begin
      vld_r <= {vld_r[LAT-2:0], in_valid};
    end
  end

  // ---------------- stages 1, 2 ----------------
  always @(posedge clk) begin
    x_s1    <= acc + bias;
    ls_s1   <= (shift > 6'sd0) ? shift[4:0] : 5'd0;
    rs_s1   <= (shift > 6'sd0) ? 5'd0 : -shift;
    mult_s1 <= mult;

    xl_s2   <= x_s1 <<< ls_s1;
    rs_s2   <= rs_s1;
    mult_s2 <= mult_s1;
  end

  // ---------------- stages 3, 4: 32 x 32 multiply ----------------
  always @(posedge clk) begin
    p_s3   <= xl_s2 * mult_s2;
    sat_s3 <= (xl_s2 == INT32_MIN) && (mult_s2 == INT32_MIN);
    rs_s3  <= rs_s2;

    p_s4   <= p_s3;
    sat_s4 <= sat_s3;
    rs_s4  <= rs_s3;
  end

  // ---------------- stage 5: SaturatingRoundingDoublingHighMul ----------------
  // (p + nudge) / 2^31 with C truncation toward zero: an arithmetic shift
  // rounds down, so add 1 for a negative value with a non-zero remainder.
  assign nudge   = (p_s4 >= 64'sd0) ? 64'sd1073741824 : (64'sd1 - 64'sd1073741824);
  assign v       = p_s4 + nudge;
  assign v_shr   = v >>> 31;
  assign h_trunc = v_shr[31:0] + {31'd0, (v < 64'sd0) && (v[30:0] != 31'd0)};

  always @(posedge clk) begin
    h_s5  <= sat_s4 ? INT32_MAX : h_trunc;
    rs_s5 <= rs_s4;
  end

  // ---------------- stage 6: RoundingDivideByPOT ----------------
  assign mask      = (32'd1 << rs_s5) - 32'd1;
  assign remainder = h_s5 & mask;
  assign threshold = (mask >> 1) + {31'd0, h_s5[31]};
  assign h_shr     = h_s5 >>> rs_s5;

  always @(posedge clk) begin
    r_s6 <= h_shr + $signed({31'd0, (remainder > threshold)});
  end

  // ---------------- stage 7: output zero point and clamp ----------------
  assign y = r_s6 + {{24{out_zp[7]}}, out_zp};       // int32, wraps like the C code

  always @(posedge clk) begin
    if (y < $signed({{24{act_min[7]}}, act_min})) begin
      out_data <= act_min;
    end
    else if (y > $signed({{24{act_max[7]}}, act_max})) begin
      out_data <= act_max;
    end
    else begin
      out_data <= y[7:0];
    end
  end
endmodule
