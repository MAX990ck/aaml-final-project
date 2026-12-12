`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: NPU_PE
// Description: Two weight-stationary PEs of adjacent columns (n, n + 1) in one
// DSP48E1 (final project NPU, pack2). Both PEs of a row see the same
// activation a, so one multiply gives both products:
//   wpack = w1 * 2^16 + w0                  (25-bit A port, packed at the top
//                                            of the array, NPU_PEArray)
//   p     = wpack * a = w1*a * 2^16 + w0*a  (int8 * int8 lies in
//                                            [-16256, 16384]: 16 bits signed)
//   lo    = sign-extended p[15:0]           = w0 * a
//   hi    = p[32:16] + p[15]                = w1 * a (p[15] undoes the borrow
//                                            of a negative lo; it is the carry
//                                            in of the psum adder)
// The two products are added to the partial sums coming down the two columns
// in fabric; the packed fields are 16 bits wide, so sums cannot stay in the
// DSP.
//
//   a_in  ->[a_r]-> a_out (right)       wp_in (above) ->[shadow_r]-> wp_out
//      \                                                     |
//       DSP48E1: AREG = active weights (loaded from shadow_r on a_first)
//                BREG = a, MREG, PREG
//                         |
//   psum0_in, psum1_in -> (+lo, +hi) -> [psum*_r] -> psum0_out, psum1_out
//
// Timing (a enters at cycle t): BREG / AREG at the end of t, MREG t + 1,
// PREG t + 2, the psum adders register at the end of t + 3. A column of
// these pairs is a systolic array as long as row r gets its a one cycle
// after row r - 1 (the caller skews A), see NPU_PEArray.
//
// Contract
//   1. Work: psum0_out = psum0_in + w0 * a, psum1_out = psum1_in + w1 * a,
//      w0 / w1 the active weights when a entered, a and the weights int8.
//   2. Acceptance: every cycle; a_first marks the first a of a new weight
//      block, which switches the active weights to the shadow ones.
//   3. Stability: wp_in is taken when w_shift is high; shadow_r must hold the
//      next block's weights when its a_first arrives.
//   4. Timing: a_out / a_first_out / wp_out 1 cycle; psum outputs 4 cycles
//      after a for the product, 1 cycle after psum_in for the sum.
//   5. Valid: no valid bits on the data path; the sequencer knows the timing.
//   6. Reset: clears the fabric registers. The DSP registers have no reset
//      (DSP48E1 registers only support a synchronous one); their contents
//      only reach psum outputs that the sequencer has not marked valid yet.
//
// Author: final project NPU
// History: 2026-12-10  first version
//          2026-12-10  renamed from NPU_PEPair
//////////////////////////////////////////////////////////////////////////////////


module NPU_PE #(
  parameter PSUM_W = 21                         // 16 rows * 16384 < 2^20
) (
  // Global
  input                          clk,           // Rising-edge clock
  input                          rst_n,         // Active-low reset

  // Control
  input                          w_shift,       // shadow_r takes wp_in
  input                          a_first,       // a_in starts a new weight block
  output reg                     a_first_out,   // a_first to the pair on the right

  // Data
  input  signed [7:0]            a_in,          // activation from the left
  output reg signed [7:0]        a_out,         // activation to the right
  input  signed [24:0]           wp_in,         // packed weights from above
  output signed [24:0]           wp_out,        // packed weights to below
  input  signed [PSUM_W-1:0]     psum0_in,      // column n partial sum
  input  signed [PSUM_W-1:0]     psum1_in,      // column n + 1 partial sum
  // use_dsp "no": the psum adders stay in fabric (one DSP per pair)
  (* use_dsp = "no" *) output reg signed [PSUM_W-1:0] psum0_out,  // psum0_in + w0 * a
  (* use_dsp = "no" *) output reg signed [PSUM_W-1:0] psum1_out   // psum1_in + w1 * a
);
  localparam PROD_W  = 33;                      // 25-bit wpack * 8-bit a
  localparam FIELD_W = 16;                      // packed field width

  reg  signed [24:0]        shadow_r;           // next block's packed weights

  // DSP48E1 pipeline (inferred: AREG, BREG, MREG, PREG; the multiply maps
  // to a DSP by default)
  reg signed [24:0]         wact_r;             // AREG
  reg signed [7:0]          a_dsp_r;            // BREG
  reg signed [PROD_W-1:0]   m_r;                // MREG
  reg signed [PROD_W-1:0]   p_r;                // PREG

  wire signed [PSUM_W-1:0]  lo_ext;
  wire signed [PSUM_W-1:0]  hi_ext;
  wire        [PSUM_W-1:0]  borrow;

  assign wp_out = shadow_r;

  // ---------------- fabric: activation, flag and weight shift ----------------
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      a_out       <= 8'sd0;
      a_first_out <= 1'b0;
      shadow_r    <= 25'sd0;
    end
    else begin
      a_out       <= a_in;
      a_first_out <= a_first;
      if (w_shift) begin
        shadow_r <= wp_in;
      end
      else begin
        shadow_r <= shadow_r;
      end
    end
  end

  // ---------------- DSP48E1: wpack * a ----------------
  always @(posedge clk) begin
    if (a_first) begin
      wact_r <= shadow_r;
    end
    else begin
      wact_r <= wact_r;
    end
    a_dsp_r <= a_in;
    m_r     <= wact_r * a_dsp_r;
    p_r     <= m_r;
  end

  // ---------------- fabric: split the fields, add to the partial sums ----------------
  assign lo_ext = {{(PSUM_W-FIELD_W){p_r[FIELD_W-1]}}, p_r[FIELD_W-1:0]};
  assign hi_ext = {{(PSUM_W-(PROD_W-FIELD_W)){p_r[PROD_W-1]}}, p_r[PROD_W-1:FIELD_W]};
  assign borrow = {{(PSUM_W-1){1'b0}}, p_r[FIELD_W-1]};

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      psum0_out <= {PSUM_W{1'b0}};
      psum1_out <= {PSUM_W{1'b0}};
    end
    else begin
      psum0_out <= psum0_in + lo_ext;
      psum1_out <= psum1_in + hi_ext + borrow;
    end
  end
endmodule
