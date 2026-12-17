`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// tb_gemm_core: NPU_GemmCore (buffers + sequencer + 16 x 16 WS array + C
// accumulation + 4 PPU lanes) against int8 FC layers whose expected outputs
// come from TFLM's requantization (sim/vectors/gen_gemm_vectors.cc).
// Cases with several runs split K: the first run writes C, the last drains.
// out_ready is random (about 70%) to exercise the FIFO credits.
//
//   cd Platform/hw && iverilog -g2012 -s tb_gemm_core -o /tmp/tb_gemm_core sim/tb_gemm_core.v \
//     srcs/NPU_GemmCore.v srcs/NPU_GemmSeq.v srcs/NPU_PEArray.v srcs/NPU_PE.v srcs/NPU_PPU.v
//   vvp -n /tmp/tb_gemm_core +vec=sim/vectors/gemm_vectors.txt
//////////////////////////////////////////////////////////////////////////////////
module tb_gemm_core #(parameter ROWS = 16);
  reg clk = 0, rst_n = 0;
  always #5 clk = ~clk;

  reg               start = 0;
  reg  [9:0]        cfg_m = 0;
  reg  [7:0]        cfg_kb = 0, cfg_nb = 0;
  reg               cfg_init = 0, cfg_drain = 0;
  reg signed [7:0]  cfg_out_zp = 0, cfg_act_min = -128, cfg_act_max = 127;
  wire              busy, done;
  reg               a_we = 0, q_we = 0;
  reg  [3:0]        b_we = 0;
  reg  [14:0]       a_waddr = 0;
  reg  [9:0]        b_waddr = 0;               // {bank, word}: bank 0
  reg  [15:0]       b_wbe = 0;
  reg  [511:0]      b_wdata = 0;
  reg  [10:0]       q_waddr = 0;
  reg  [31:0]       a_wdata = 0;
  reg  [31:0]       q_wdata = 0;
  reg signed [31:0] cfg_mult = 0;
  reg signed [5:0]  cfg_shift = 0;
  wire              out_valid;
  reg               out_ready = 0;
  wire [31:0]       out_data;

  NPU_GemmCore #(.ROWS(ROWS)) dut (
    .clk         (clk),
    .rst_n       (rst_n),
    .start       (start),
    .cfg_m       (cfg_m),
    .cfg_abase   (13'd0),
    .cfg_kb      (cfg_kb),
    .cfg_nb      (cfg_nb),
    .cfg_init    (cfg_init),
    .cfg_drain   (cfg_drain),
    .cfg_bbank   (1'b0),                         // B bank 0, CT slot 0, C / Q half 0
    .cfg_ctslot  (2'd0),
    .cfg_db      (1'b0),                         // drain in the job (no drain behind)
    .cfg_half    (1'b0),
    .cfg_rbank   (1'b0),
    .dr_free     (1'b1),                         // nothing else drains
    .hand        (),
    .d_active    (),
    .cfg_out_zp  (cfg_out_zp),
    .cfg_act_min (cfg_act_min),
    .cfg_act_max (cfg_act_max),
    .cfg_q_bias  (1'b1),
    .cfg_mult    (cfg_mult),                     // one pair per case (the file repeats it)
    .cfg_shift   (cfg_shift),
    .cfg_zp      (1'b0),
    .busy        (busy),
    .done        (done),
    .a_we        (a_we),
    .a_waddr     (a_waddr),
    .a_wdata     (a_wdata),
    .a_we2       (1'b0),
    .a_wdata2    (32'd0),
    .l_we        (1'b0),
    .l_waddr     (15'd0),
    .l_wdata     (32'd0),
    .b_we        (b_we),
    .b_waddr     (b_waddr),
    .b_wbe       (b_wbe),
    .b_wdata     (b_wdata),
    .q_we        (q_we),
    .q_waddr     (q_waddr),
    .q_wdata     (q_wdata),
    .ct_we       (4'd0),
    .ct_waddr    (9'd0),
    .ct_wdata    (128'd0),
    .r_we        (1'b0),
    .r_waddr     (10'd0),
    .r_wdata     (32'd0),
    .ew_rd_en    (1'b0),
    .ew_rd_gnt   (),
    .ew_rd_addr  (13'd0),
    .ew_rdata    (),
    .out_valid   (out_valid),
    .out_ready   (out_ready),
    .out_data    (out_data)
  );

  localparam MAXM = 128, MAXK = 512, MAXN = 128;
  integer A [0:MAXM*MAXK-1];
  integer B [0:MAXK*MAXN-1];
  integer E [0:MAXM*MAXN-1];
  integer fd, ncases, cs, M, KB, NB, runs, zp, lo, hi, run, init, drain;
  integer m, k, n, j, i, word, b, r, nb, kb, g, bias, mult, sh;
  integer K, N, got, errors, total_err, total_out, cycles, t0;
  reg [8*256-1:0] path;

  always @(posedge clk) out_ready <= ($random & 7) < 5;

  // output checker: order m, nb, g; byte i = C[m][16nb + 4g + i]
  integer om, onb, og;
  always @(posedge clk) if (rst_n && out_valid && out_ready && cfg_drain) begin
    for (i = 0; i < 4; i = i + 1) begin
      if ($signed(out_data[8*i +: 8]) !== E[om * N + 16 * onb + 4 * og + i]) begin
        errors = errors + 1;
        if (errors <= 8)
          $display("  MISMATCH case %0d m %0d n %0d: got %0d want %0d", cs, om,
                   16 * onb + 4 * og + i, $signed(out_data[8*i +: 8]), E[om * N + 16 * onb + 4 * og + i]);
      end
    end
    got = got + 1;
    og = og + 1;
    if (og == 4) begin
      og = 0; onb = onb + 1;
      if (onb == NB) begin onb = 0; om = om + 1; end
    end
  end

  task automatic wr_a(input integer addr, input [31:0] d);
    begin @(negedge clk); a_we = 1; a_waddr = addr; a_wdata = d; @(negedge clk); a_we = 0; end
  endtask

  initial begin
    if (!$value$plusargs("vec=%s", path)) path = "sim/vectors/gemm_vectors.txt";
    fd = $fopen(path, "r");
    if (fd == 0) begin $display("cannot open %0s", path); $finish; end
    total_err = 0; total_out = 0;
    repeat (3) @(negedge clk);
    rst_n = 1;
    r = $fscanf(fd, "%d", ncases);
    for (cs = 0; cs < ncases; cs = cs + 1) begin
      r = $fscanf(fd, "%d %d %d %d %d %d %d", M, KB, NB, runs, zp, lo, hi);
      K = 16 * KB; N = 16 * NB;
      errors = 0; got = 0; om = 0; onb = 0; og = 0;
      for (run = 0; run < runs; run = run + 1) begin
        r = $fscanf(fd, "%d %d", init, drain);
        for (i = 0; i < M * K; i = i + 1) r = $fscanf(fd, "%d", A[i]);
        for (i = 0; i < K * N; i = i + 1) r = $fscanf(fd, "%d", B[i]);
        if (run == runs - 1) begin
          // quant params (they follow the last run's data in the file)
          for (n = 0; n < N; n = n + 1) begin
            r = $fscanf(fd, "%d %d %d", bias, mult, sh);
            @(negedge clk);
            q_we = 1; q_waddr = n; q_wdata = bias;
            cfg_mult = mult; cfg_shift = sh;
          end
          @(negedge clk); q_we = 0;
          for (i = 0; i < M * N; i = i + 1) r = $fscanf(fd, "%d", E[i]);
        end
        // A: word m * KB + kb, bank j, byte i = A[m][16kb + 4j + i]
        for (m = 0; m < M; m = m + 1)
          for (kb = 0; kb < KB; kb = kb + 1)
            for (j = 0; j < 4; j = j + 1) begin
              @(negedge clk);
              a_we = 1;
              a_waddr = ((m * KB + kb) << 2) | j;
              for (i = 0; i < 4; i = i + 1) a_wdata[8*i +: 8] = A[m * K + 16 * kb + 4 * j + i];
            end
        @(negedge clk); a_we = 0;
        // B: row t = (nb * KB + kb) * 16 + r in bank t % 4, word t / 4;
        // byte 4j + i = B[16kb + r][16nb + 4j + i]
        for (nb = 0; nb < NB; nb = nb + 1)
          for (kb = 0; kb < KB; kb = kb + 1)
            for (k = 0; k < 16; k = k + 1)
              for (j = 0; j < 4; j = j + 1) begin
                @(negedge clk);
                t0 = (nb * KB + kb) * 16 + k;
                b_we = 4'b0001 << (t0 % 4);
                b_waddr = t0 / 4;
                b_wbe = 16'h000f << (4 * j);
                for (i = 0; i < 4; i = i + 1)
                  b_wdata[128 * (t0 % 4) + 8 * (4 * j + i) +: 8] = B[(16 * kb + k) * N + 16 * nb + 4 * j + i];
              end
        @(negedge clk); b_we = 4'd0;
        // run
        cfg_m = M; cfg_kb = KB; cfg_nb = NB; cfg_init = init; cfg_drain = drain;
        cfg_out_zp = zp; cfg_act_min = lo; cfg_act_max = hi;
        @(negedge clk); start = 1; t0 = $time;
        @(negedge clk); start = 0;
        wait (done);
        cycles = ($time - t0) / 10;
        @(negedge clk);
        if (!drain) $display("case %0d run %0d (M %0d, K %0d, N %0d): accumulate only, %0d cycles",
                             cs, run, M, K, N, cycles);
      end
      $display("case %0d: M %0d K %0d N %0d runs %0d: %0d / %0d words, %0d errors, last run %0d cycles",
               cs, M, K * runs, N, runs, got, M * NB * 4, errors, cycles);
      if (got != M * NB * 4) errors = errors + 1;
      total_err = total_err + errors;
      total_out = total_out + got * 4;
    end
    $display("tb_gemm_core: %0d cases, %0d int8 outputs, %0d errors -> %s", ncases, total_out,
             total_err, total_err ? "FAIL" : "PASS");
    $finish;
  end

  initial begin
    #200000000;
    $display("tb_gemm_core: TIMEOUT");
    $finish;
  end
endmodule
