`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// tb_ppu: NPU_PPU against vectors made by TFLM's MultiplyByQuantizedMultiplier
// (sim/vectors/gen_ppu_vectors.cc). One case per cycle, checked LAT later.
//
//   vvp -n /tmp/tb_ppu +vec=sim/vectors/ppu_vectors.hex
//////////////////////////////////////////////////////////////////////////////////
module tb_ppu;
  localparam LAT  = 7;
  localparam MAXN = 400000;

  reg clk = 0, rst_n = 0;
  always #5 clk = ~clk;

  reg               in_valid = 0;
  reg signed [31:0] acc = 0, bias = 0, mult = 0;
  reg signed [5:0]  shift = 0;
  reg signed [7:0]  out_zp = 0, act_min = -128, act_max = 127;
  wire              out_valid;
  wire signed [7:0] out_data;

  NPU_PPU dut (
    .clk       (clk),
    .rst_n     (rst_n),
    .in_valid  (in_valid),
    .out_valid (out_valid),
    .acc       (acc),
    .bias      (bias),
    .mult      (mult),
    .shift     (shift),
    .out_zp    (out_zp),
    .act_min   (act_min),
    .act_max   (act_max),
    .out_data  (out_data)
  );

  reg [31:0] v_acc [0:MAXN-1], v_bias [0:MAXN-1], v_mult [0:MAXN-1];
  reg [7:0]  v_shift [0:MAXN-1], v_zp [0:MAXN-1], v_lo [0:MAXN-1], v_hi [0:MAXN-1], v_exp [0:MAXN-1];
  integer n = 0, fd, r, i, got = 0, errors = 0;
  reg [8*256-1:0] path;

  // out_zp / act_min / act_max are per-layer in the NPU, so this bench holds
  // them for LAT cycles: they change only every LAT + 1 cases, and the
  // expected value uses the params of its own case.
  always @(posedge clk) if (rst_n && out_valid) begin
    if (out_data !== $signed(v_exp[got][7:0])) begin
      errors = errors + 1;
      if (errors <= 10)
        $display("MISMATCH case %0d: acc %h bias %h mult %h shift %0d zp %0d [%0d,%0d] got %0d want %0d",
                 got, v_acc[got], v_bias[got], v_mult[got], $signed(v_shift[got][5:0]),
                 $signed(v_zp[got]), $signed(v_lo[got]), $signed(v_hi[got]), out_data,
                 $signed(v_exp[got]));
    end
    got = got + 1;
  end

  initial begin
    if (!$value$plusargs("vec=%s", path)) path = "sim/vectors/ppu_vectors.hex";
    fd = $fopen(path, "r");
    if (fd == 0) begin $display("cannot open %0s", path); $finish; end
    while (n < MAXN && $fscanf(fd, "%h %h %h %h %h %h %h %h\n", v_acc[n], v_bias[n], v_mult[n],
                               v_shift[n], v_zp[n], v_lo[n], v_hi[n], v_exp[n]) == 8)
      n = n + 1;
    $fclose(fd);
    repeat (2) @(negedge clk);
    rst_n = 1;
    for (i = 0; i < n; i = i + 1) begin
      @(negedge clk);
      // a new per-layer param set: let the previous case leave the pipeline
      if (v_zp[i] !== v_zp[i > 0 ? i - 1 : 0] || v_lo[i] !== v_lo[i > 0 ? i - 1 : 0] ||
          v_hi[i] !== v_hi[i > 0 ? i - 1 : 0]) begin
        in_valid = 0;
        repeat (LAT) @(negedge clk);
      end
      in_valid = 1;
      acc = v_acc[i]; bias = v_bias[i]; mult = v_mult[i]; shift = v_shift[i][5:0];
      out_zp = v_zp[i]; act_min = v_lo[i]; act_max = v_hi[i];
    end
    @(negedge clk);
    in_valid = 0;
    repeat (LAT + 2) @(negedge clk);
    $display("tb_ppu: %0d cases, %0d checked, %0d errors -> %s", n, got, errors,
             (errors == 0 && got == n) ? "PASS" : "FAIL");
    $finish;
  end
endmodule
