`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: NPU_PEArray
// Description: Weight-stationary systolic array, ROWS (k) x 2*PAIRS (n),
// built from NPU_PE (two columns per DSP48E1). Final project NPU.
//
//   w_in (top, one int8 weight per column) -> pack -> shadow chain, down
//                  col 0,1   col 2,3   ...  col 2P-2,2P-1
//   a_in[0]  -> [pair]  -> [pair]  -> ... -> [pair]     row k = 0
//   a_in[1]  -> [pair]  -> [pair]  -> ... -> [pair]     row k = 1
//     ...         |  psum down
//   a_in[R-1]-> [pair]  -> [pair]  -> ... -> [pair]
//                  v          v                 v
//               psum_out (bottom, one PSUM_W sum per column)
//
// Weights: during a preload the sequencer drives one row of weights per
// cycle at w_in with w_shift high, last row (k = ROWS - 1) first; after ROWS
// shifts every shadow register holds its own weight. The packing
// (w1 * 2^16 + w0) is done once per pair column here at the top.
// Activations: row k of output row m must enter at a_in[k] k cycles after
// row 0 (the caller skews A); a_first goes with the first a of a block and
// switches the PEs to the preloaded weights as it moves right.
// Results: column n of output row m appears at psum_out 4 + (ROWS - 1) + n/2
// cycles after a_in[0] of row m (each pair column adds a cycle).
//
// Contract
//   1. Work: psum_out[n] = sum_k a[k] * w[k][n] for the active block.
//   2. Acceptance: one a vector (skewed) per cycle; one weight row per cycle
//      with w_shift.
//   3. Stability: a block's shadow weights stay until its a_first passes
//      every PE (w_shift low from then until the last pair column swaps).
//   4. Timing: see Results above.
//   5. Valid: none on the data path; the sequencer tracks timing.
//   6. Reset: clears the fabric registers (see NPU_PE).
//   w_shift comes as ROWS * PAIRS identical bits: a single register would
//   drive the clock enable of every shadow bit (6400 loads).
//
// Author: final project NPU
// History: 2026-12-10  first version
//          2026-12-10  w_shift per pair (fanout)
//          2026-12-10  renamed from NPU_SysArray
//////////////////////////////////////////////////////////////////////////////////


module NPU_PEArray #(
  parameter ROWS   = 16,                        // k
  parameter PAIRS  = 8,                         // n / 2
  parameter PSUM_W = 21                         // column partial sum width
) (
  // Global
  input                              clk,       // Rising-edge clock
  input                              rst_n,     // Active-low reset

  // Control
  input      [ROWS*PAIRS-1:0]        w_shift,   // shift one weight row in; one
                                                // copy per pair (row r, pair
                                                // column c at [r*PAIRS + c]),
                                                // all equal, to bound fanout
  input      [ROWS-1:0]              a_first,   // per row: first a of a block

  // Data
  input      [ROWS*8-1:0]            a_in,      // row k at [8k +: 8], skewed
  input      [2*PAIRS*8-1:0]         w_in,      // column n at [8n +: 8]
  output     [2*PAIRS*PSUM_W-1:0]    psum_out   // column n at [PSUM_W*n +: PSUM_W]
);
  // Horizontal links: a / a_first at pair column c (c = 0 is the left input).
  wire [7:0]           a_h     [0:ROWS-1][0:PAIRS];
  wire                 first_h [0:ROWS-1][0:PAIRS];
  // Vertical links: packed weights and the two partial sums at row r.
  wire [24:0]          wp_v    [0:ROWS][0:PAIRS-1];
  wire [PSUM_W-1:0]    ps0_v   [0:ROWS][0:PAIRS-1];
  wire [PSUM_W-1:0]    ps1_v   [0:ROWS][0:PAIRS-1];

  genvar r, c;
  generate
    for (c = 0; c < PAIRS; c = c + 1) begin : g_top
      wire signed [7:0] w0 = w_in[8*(2*c)   +: 8];
      wire signed [7:0] w1 = w_in[8*(2*c+1) +: 8];
      // w1 * 2^16 + w0 with w0 sign-extended
      assign wp_v[0][c]  = {{17{w1[7]}}, w1, 16'd0} + {{17{w0[7]}}, w0};
      assign ps0_v[0][c] = {PSUM_W{1'b0}};
      assign ps1_v[0][c] = {PSUM_W{1'b0}};
    end

    for (r = 0; r < ROWS; r = r + 1) begin : g_row
      assign a_h[r][0]     = a_in[8*r +: 8];
      assign first_h[r][0] = a_first[r];
      for (c = 0; c < PAIRS; c = c + 1) begin : g_col
        NPU_PE #(
          .PSUM_W      (PSUM_W)
        ) u_pe (
          .clk         (clk),
          .rst_n       (rst_n),
          .w_shift     (w_shift[r*PAIRS + c]),
          .a_first     (first_h[r][c]),
          .a_first_out (first_h[r][c+1]),
          .a_in        (a_h[r][c]),
          .a_out       (a_h[r][c+1]),
          .wp_in       (wp_v[r][c]),
          .wp_out      (wp_v[r+1][c]),
          .psum0_in    (ps0_v[r][c]),
          .psum1_in    (ps1_v[r][c]),
          .psum0_out   (ps0_v[r+1][c]),
          .psum1_out   (ps1_v[r+1][c])
        );
      end
    end

    for (c = 0; c < PAIRS; c = c + 1) begin : g_out
      assign psum_out[PSUM_W*(2*c)   +: PSUM_W] = ps0_v[ROWS][c];
      assign psum_out[PSUM_W*(2*c+1) +: PSUM_W] = ps1_v[ROWS][c];
    end
  endgenerate
endmodule
