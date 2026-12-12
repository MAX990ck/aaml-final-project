`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// tb_pe_array: NPU_PEArray (16 x 16 WS, pack2) against a reference GEMM.
// Several weight blocks run back to back with different row counts M; the
// next block's weights are preloaded while the current block streams (as
// soon as the last PE has switched), so preload overlaps compute whenever
// M >= ROWS + PAIRS.
//
// Schedule (cycle = edge number):
//   T(b)   first a of block b enters a_in[0]
//   P(b)   first weight shift of block b = T(b-1) + ROWS + PAIRS - 1
//   T(b)   = max(T(b-1) + M(b-1), P(b) + ROWS)
//   row k of output row m enters at T(b) + m + k (skew); column n of that
//   row is checked after edge T(b) + m + (ROWS - 1) + n/2 + 3.
//
//   cd Platform/hw && iverilog -g2012 -s tb_pe_array -o /tmp/tb_pe_array \
//     sim/tb_pe_array.v srcs/NPU_PEArray.v srcs/NPU_PE.v && vvp -n /tmp/tb_pe_array
//////////////////////////////////////////////////////////////////////////////////
module tb_pe_array;
  localparam ROWS   = 16;
  localparam PAIRS  = 8;
  localparam COLS   = 2 * PAIRS;
  localparam PSUM_W = 21;
  localparam NB     = 8;                        // weight blocks
  localparam MAXM   = 64;
  localparam CYC    = 2048;

  reg clk = 0, rst_n = 0;
  always #5 clk = ~clk;

  reg                       w_shift;
  reg  [ROWS-1:0]           a_first;
  reg  [ROWS*8-1:0]         a_in;
  reg  [COLS*8-1:0]         w_in;
  wire [COLS*PSUM_W-1:0]    psum_out;

  NPU_PEArray #(
    .ROWS     (ROWS),
    .PAIRS    (PAIRS),
    .PSUM_W   (PSUM_W)
  ) dut (
    .clk      (clk),
    .rst_n    (rst_n),
    .w_shift  ({(ROWS*PAIRS){w_shift}}),
    .a_first  (a_first),
    .a_in     (a_in),
    .w_in     (w_in),
    .psum_out (psum_out)
  );

  // Test data
  reg signed [7:0] W [0:NB-1][0:ROWS-1][0:COLS-1];
  reg signed [7:0] A [0:NB-1][0:MAXM-1][0:ROWS-1];
  integer          M [0:NB-1];
  integer          T [0:NB-1];
  integer          P [0:NB-1];

  // Per-cycle stimulus and expected outputs
  reg [ROWS*8-1:0]       st_a     [0:CYC-1];
  reg [ROWS-1:0]         st_first [0:CYC-1];
  reg                    st_shift [0:CYC-1];
  reg [COLS*8-1:0]       st_w     [0:CYC-1];
  reg signed [PSUM_W-1:0] ex_v    [0:CYC*COLS-1];
  reg                    ex_on    [0:CYC*COLS-1];

  integer b, m, k, n, t, s, last, checked, errors;
  integer acc;
  initial begin
    // M per block: below ROWS, exactly ROWS, the overlap point, longer
    M[0] = 20; M[1] = 1; M[2] = 16; M[3] = 24; M[4] = 5; M[5] = 40; M[6] = 2; M[7] = 33;
    for (b = 0; b < NB; b = b + 1) begin
      for (k = 0; k < ROWS; k = k + 1)
        for (n = 0; n < COLS; n = n + 1)
          W[b][k][n] = (b == 1) ? -8'sd128 : $random;   // block 1: extreme weights
      for (m = 0; m < MAXM; m = m + 1)
        for (k = 0; k < ROWS; k = k + 1)
          A[b][m][k] = (b == 1) ? -8'sd128 : $random;
    end
    for (t = 0; t < CYC; t = t + 1) begin
      st_a[t] = 0; st_first[t] = 0; st_shift[t] = 0; st_w[t] = 0;
      for (n = 0; n < COLS; n = n + 1) ex_on[t * COLS + n] = 0;
    end
    // schedule
    P[0] = 2;
    T[0] = P[0] + ROWS;
    for (b = 1; b < NB; b = b + 1) begin
      P[b] = T[b-1] + ROWS + PAIRS - 1;
      T[b] = T[b-1] + M[b-1];
      if (T[b] < P[b] + ROWS) T[b] = P[b] + ROWS;
    end
    for (b = 0; b < NB; b = b + 1) begin
      for (s = 0; s < ROWS; s = s + 1) begin   // last row first
        st_shift[P[b] + s] = 1;
        for (n = 0; n < COLS; n = n + 1)
          st_w[P[b] + s][8*n +: 8] = W[b][ROWS-1-s][n];
      end
      for (m = 0; m < M[b]; m = m + 1) begin
        for (k = 0; k < ROWS; k = k + 1) begin
          st_a[T[b] + m + k][8*k +: 8] = A[b][m][k];
          if (m == 0) st_first[T[b] + k][k] = 1'b1;
        end
        for (n = 0; n < COLS; n = n + 1) begin
          acc = 0;
          for (k = 0; k < ROWS; k = k + 1) acc = acc + A[b][m][k] * W[b][k][n];
          t = T[b] + m + (ROWS - 1) + n / 2 + 3;
          ex_v[t * COLS + n]  = acc;
          ex_on[t * COLS + n] = 1;
        end
      end
    end
    last = T[NB-1] + M[NB-1] + ROWS + PAIRS + 8;
  end

  // Drive at negedge for edge e + 1; check after each edge.
  integer e = 0;
  initial begin
    checked = 0; errors = 0;
    w_shift = 0; a_first = 0; a_in = 0; w_in = 0;
    repeat (2) @(negedge clk);
    rst_n = 1;
    for (e = 0; e < last; e = e + 1) begin
      w_shift = st_shift[e];
      w_in    = st_w[e];
      a_in    = st_a[e];
      a_first = st_first[e];
      @(posedge clk);
      #1;
      for (n = 0; n < COLS; n = n + 1)
        if (ex_on[e * COLS + n]) begin
          checked = checked + 1;
          if ($signed(psum_out[PSUM_W*n +: PSUM_W]) !== ex_v[e * COLS + n]) begin
            errors = errors + 1;
            if (errors <= 10)
              $display("MISMATCH edge %0d col %0d: got %0d want %0d", e, n,
                       $signed(psum_out[PSUM_W*n +: PSUM_W]), ex_v[e * COLS + n]);
          end
        end
      @(negedge clk);
    end
    acc = 0;
    for (b = 0; b < NB; b = b + 1) acc = acc + M[b];
    $display("tb_pe_array: %0d blocks, %0d rows, %0d outputs checked, %0d errors -> %s",
             NB, acc, checked, errors, (errors == 0 && checked == acc * COLS) ? "PASS" : "FAIL");
    for (b = 0; b < NB; b = b + 1)
      $display("  block %0d: M %0d, preload at %0d, first a at %0d%s", b, M[b], P[b], T[b],
               (b > 0 && T[b] == T[b-1] + M[b-1]) ? " (preload hidden)" : "");
    $finish;
  end
endmodule
