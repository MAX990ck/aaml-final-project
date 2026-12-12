`timescale 1ns / 1ps
//   cd Platform/hw && iverilog -g2012 -o /tmp/tb_sm_recip sim/tb_sm_recip.v srcs/NPU_SmRecip.v && vvp -n /tmp/tb_sm_recip
// tb_sm_recip: NPU_SmRecip against vectors/recip_vectors.txt (sum, scale,
// shift from vectors/gen_recip_vectors.cc, whose step model equals
// tflite::GetReciprocal for every positive int32 sum).
module tb_sm_recip;
  localparam N = 4000;
  reg         clk = 1'b0;
  reg         rst_n = 1'b0;
  reg         start = 1'b0;
  reg  [31:0] sum = 32'd0;
  wire        busy, done;
  wire [31:0] scale;
  wire [5:0]  shift;
  reg  [31:0] vs [0:N-1];
  reg  [31:0] vr [0:N-1];
  reg  [7:0]  vh [0:N-1];
  integer     i, fd, errs, t0, lat;

  always #5 clk = ~clk;

  NPU_SmRecip u_dut (
    .clk   (clk),
    .rst_n (rst_n),
    .start (start),
    .sum   (sum),
    .busy  (busy),
    .done  (done),
    .scale (scale),
    .shift (shift)
  );

  initial begin
    fd = $fopen("sim/vectors/recip_vectors.txt", "r");
    for (i = 0; i < N; i = i + 1)
      if ($fscanf(fd, "%h %h %h\n", vs[i], vr[i], vh[i]) != 3) $display("read error %0d", i);
    $fclose(fd);
    errs = 0;
    lat  = 0;
    repeat (3) @(posedge clk);
    rst_n = 1'b1;
    for (i = 0; i < N; i = i + 1) begin
      @(posedge clk);
      while (busy) @(posedge clk);
      sum   <= vs[i];
      start <= 1'b1;
      t0 = $time;
      @(posedge clk);
      start <= 1'b0;
      sum   <= 32'hdeadbeef;
      while (!done) @(posedge clk);
      lat = ($time - t0) / 10;
      if (scale !== vr[i] || shift !== vh[i][5:0]) begin
        errs = errs + 1;
        if (errs < 10) $display("sum %h: got %h %0d want %h %0d", vs[i], scale, shift, vr[i], vh[i]);
      end
    end
    $display("tb_sm_recip: %0d vectors, latency %0d cycles, errors %0d -> %s", N, lat, errs,
             errs == 0 ? "PASS" : "FAIL");
    $finish;
  end
endmodule
