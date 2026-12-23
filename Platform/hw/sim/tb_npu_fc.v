`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// tb_npu_fc: whole FULLY_CONNECTED layers on the NPU, tiled the way the
// driver (sw/project/npu_final.cc, npu::Gemm) tiles them, in two modes:
//   sync   per tile: [LOAD_A] LOAD_B LOAD_Q RUN, one bank (the old driver)
//   async  LOAD_B of tile t + 1 (other bank, asynchronous) overlaps RUN of
//          tile t; LOAD_Q and LOAD_A wait for it in the NPU
//   behind as async, and the drain of tile t runs behind tile t + 1 (RUN
//          rs2[4]; C / Q half t % 2, CT slot t % 4; tiles with M * NB <= 512);
//          the last tile is a plain RUN, so the layer ends with C written
//   K split  two K chunks per tile, tiles t and t + 1 side by side in the C
//          halves, the last chunk's drain behind (npu::GemmKSplit; ob = 0)
// Each case of sim/vectors/fc_vectors.txt (gen_fc_vectors.cc, TFLM reference
// outputs) runs in both modes; every C byte and the bytes around C are
// checked, and the cycles of the whole layer are printed. AXI memory: read
// latency 40, write response latency 30, random stalls (axi_mem_model).
//
//   cd Platform/hw && iverilog -g2012 -s tb_npu_fc -o /tmp/tb_npu_fc sim/tb_npu_fc.v \
//     sim/axi_mem_model.v srcs/NPU*.v srcs/AXI4_Master_Interface.v
//   vvp -n /tmp/tb_npu_fc +vec=sim/vectors/fc_vectors.txt
//////////////////////////////////////////////////////////////////////////////////
module tb_npu_fc;
  localparam [31:0] BASE  = 32'h6000_0000;
  localparam        MEMB  = 1 << 23;
  localparam [31:0] A_AT  = 32'h0000_0000;
  localparam [31:0] B_AT  = 32'h0010_0000;
  localparam [31:0] Q_AT  = 32'h002f_0000;
  localparam [31:0] QS_AT = 32'h002f_4000;     // bias + oa * sum(B) (mode 5)
  localparam [31:0] C_AT  = 32'h0030_0000;
  localparam [31:0] B2_AT = 32'h0040_0000;     // B as K x N (mode 4)

  reg clk = 0, rst_n = 0;
  always #5 clk = ~clk;

  // ---------------- CPU side ----------------
  reg  [31:0] rs1 = 0, rs2 = 0, funct7 = 0;
  reg  [3:0]  funct3 = 0;
  reg         npu_start = 0;
  wire        npu_done;
  wire [31:0] npu_out;
  wire        coh_req_valid, coh_req_flush;
  wire [31:0] coh_req_addr;
  reg         coh_req_ack = 0;

  wire [31:0] AWADDR, WDATA, ARADDR, RDATA;
  wire [7:0]  AWLEN, ARLEN;
  wire        AWVALID, AWREADY, WLAST, WVALID, WREADY, BVALID, BREADY;
  wire        ARVALID, ARREADY, RLAST, RVALID, RREADY;
  wire [3:0]  WSTRB;
  wire [1:0]  BRESP, RRESP;

  NPU dut (
    .clk (clk), .rst_n (rst_n),
    .rs1_i (rs1), .rs2_i (rs2), .NPU_out (npu_out), .NPU_start (npu_start), .NPU_done (npu_done),
    .funct3_i (funct3), .funct7_i (funct7),
    .coh_req_valid (coh_req_valid), .coh_req_flush (coh_req_flush),
    .coh_req_addr (coh_req_addr), .coh_req_ack (coh_req_ack),
    .M_AXI_AWADDR (AWADDR), .M_AXI_AWLEN (AWLEN), .M_AXI_AWSIZE (), .M_AXI_AWBURST (),
    .M_AXI_AWLOCK (), .M_AXI_AWCACHE (), .M_AXI_AWPROT (), .M_AXI_AWQOS (), .M_AXI_AWUSER (),
    .M_AXI_AWVALID (AWVALID), .M_AXI_AWREADY (AWREADY),
    .M_AXI_WDATA (WDATA), .M_AXI_WSTRB (WSTRB), .M_AXI_WLAST (WLAST), .M_AXI_WVALID (WVALID),
    .M_AXI_WREADY (WREADY),
    .M_AXI_BRESP (BRESP), .M_AXI_BVALID (BVALID), .M_AXI_BREADY (BREADY),
    .M_AXI_ARADDR (ARADDR), .M_AXI_ARLEN (ARLEN), .M_AXI_ARSIZE (), .M_AXI_ARBURST (),
    .M_AXI_ARLOCK (), .M_AXI_ARCACHE (), .M_AXI_ARPROT (), .M_AXI_ARQOS (), .M_AXI_ARUSER (),
    .M_AXI_ARVALID (ARVALID), .M_AXI_ARREADY (ARREADY),
    .M_AXI_RID (4'd0), .M_AXI_RDATA (RDATA), .M_AXI_RRESP (RRESP), .M_AXI_RLAST (RLAST),
    .M_AXI_RVALID (RVALID), .M_AXI_RREADY (RREADY)
  );

  axi_mem_model #(.BYTES (MEMB), .BASE (BASE), .LAT (40), .WLAT (30)) u_mem (
    .clk (clk), .rst_n (rst_n),
    .AWADDR (AWADDR), .AWLEN (AWLEN), .AWVALID (AWVALID), .AWREADY (AWREADY),
    .WDATA (WDATA), .WSTRB (WSTRB), .WLAST (WLAST), .WVALID (WVALID), .WREADY (WREADY),
    .BRESP (BRESP), .BVALID (BVALID), .BREADY (BREADY),
    .ARADDR (ARADDR), .ARLEN (ARLEN), .ARVALID (ARVALID), .ARREADY (ARREADY),
    .RDATA (RDATA), .RRESP (RRESP), .RLAST (RLAST), .RVALID (RVALID), .RREADY (RREADY)
  );

  // timeout: a command that never completes
  integer max_cycles = 20000000;
  initial begin
    if ($value$plusargs("max_cycles=%d", max_cycles)) ;
    wait (u_mem.cycle >= max_cycles);
    $display("ERROR: timeout at cycle %0d (case %0d mode %0d tile %0d, cmd %h)", u_mem.cycle, cs, md, t, funct7);
    $finish;
  end

  // no coherence requests in these jobs (all rs2[0] = 0)
  integer errors = 0;
  always @(posedge clk) begin
    if (coh_req_valid) begin
      errors = errors + 1;
      $display("ERROR: unexpected coherence request");
    end
  end

  // overlap statistics: cycles with read and write traffic at once
  integer both_cyc = 0;
  always @(posedge clk) if ((RVALID && RREADY) && (WVALID && WREADY)) both_cyc = both_cyc + 1;

  // ---------------- command driver ----------------
  task cmd(input [6:0] f7, input [31:0] a, input [31:0] b);
    begin
      @(negedge clk);
      funct3 = 3'd1; funct7 = f7; rs1 = a; rs2 = b; npu_start = 1;
      @(negedge clk);
      npu_start = 0;
      while (!npu_done) @(negedge clk);
      if (npu_out !== 32'd0) begin
        errors = errors + 1;
        $display("ERROR: command %h (%h, %h) returned %h", f7, a, b, npu_out);
      end
    end
  endtask

  // ---------------- case data ----------------
  reg [8*256-1:0] path;
  integer fd, ncases, cs, r, i, m, n, v, md;
  integer typ, M, K, N, kxn, has_bias, a_zp, b_zp, out_zp, act_min, act_max, mult, shift;
  integer a_off, b_off, c_off, c_stride, a_stride, oa, ob;
  integer exp_c [0:262143];
  reg [7:0] guard;
  integer ks_cases = 0;

  // tiling (npu::Gemm)
  integer kb, mt_max, nb_max, nt_max, zp, nt_tiles, T, t, bank, cyc0, cyc_mode [0:5], case_err, abank, kxn_md;
  integer tm0 [0:1023], tn0 [0:1023], tmt [0:1023], tnt [0:1023];

  task set_shape(input integer ti);
    cmd(7'h00, tmt[ti], (tnt[ti] << 16) | K);
  endtask

  task load_a(input integer ti);
    begin
      cmd(7'h05, a_stride, c_stride);
      cmd(7'h10, BASE + A_AT + a_off + tm0[ti] * a_stride, abank << 3);   // R bank (mode 3)
    end
  endtask

  task load_b(input integer ti, input integer bk, input integer async);
    begin
      if (kxn_md) begin                         // K rows of N (column sums in the loader)
        cmd(7'h05, N, c_stride);
        cmd(7'h11, BASE + B2_AT + tn0[ti], 32'd2 | (async ? 32'd4 : 32'd0) | (bk << 3) |
            (((ti / 2) % 2) << 4));
      end
      else begin
        cmd(7'h05, K, c_stride);
        cmd(7'h11, BASE + B_AT + b_off + tn0[ti] * K, (async ? 32'd4 : 32'd0) | (bk << 3) |
            (((ti / 2) % 2) << 4));                // CT slot ti % 4
      end
    end
  endtask

  task load_q(input integer ti);
    if (has_bias) cmd(7'h12, BASE + Q_AT + 4 * tn0[ti], 32'd2 | ((ti % 2) << 3));
  endtask

  // behind: drain behind the next tile (rs2[4]), half ti % 2, CT slot ti % 4
  // wt: complete when its own drain is out (rs2[7]); R bank abank (rs2[8])
  task run_dbw(input integer ti, input integer bk, input integer behind, input integer wt);
    cmd(7'h13, BASE + C_AT + c_off + tm0[ti] * c_stride + tn0[ti],
        32'd6 | (bk << 3) | (behind << 4) | ((ti % 2) << 5) | (((ti / 2) % 2) << 6) |
        (wt << 7) | (abank << 8));
  endtask

  task run_db(input integer ti, input integer bk, input integer behind);
    run_dbw(ti, bk, behind, 0);
  endtask

  task run(input integer ti, input integer bk);
    run_db(ti, bk, 0);
  endtask

  // tiles as npu::Gemm, N tiles of at most nbcap * 16 (0: no cap)
  task tile(input integer nbcap);
    begin
      nb_max = 128 / kb;
      if (1024 / mt_max < nb_max) nb_max = 1024 / mt_max;
      if (zp && nb_max > 32) nb_max = 32;
      if (nbcap > 0 && nb_max > nbcap) nb_max = nbcap;
      nt_max = (N < nb_max * 16) ? N : nb_max * 16;
      T = 0;
      for (m = 0; m < M; m = m + mt_max)
        for (n = 0; n < N; n = n + nt_max) begin
          tm0[T] = m; tn0[T] = n;
          tmt[T] = (M - m < mt_max) ? M - m : mt_max;
          tnt[T] = (N - n < nt_max) ? N - n : nt_max;
          T = T + 1;
        end
    end
  endtask

  task check(input integer mode);
    begin
      case_err = 0;
      for (i = 0; i < M * c_stride + 16; i = i + 1) begin
        m = (i - c_off) / c_stride;
        n = (i - c_off) % c_stride;
        guard = i * 37 + 5;
        if (i >= c_off && m < M && n < N) begin
          if ($signed(u_mem.mem[C_AT + i]) !== exp_c[m * N + n]) begin
            case_err = case_err + 1;
            if (case_err <= 5)
              $display("  MISMATCH case %0d mode %0d C[%0d][%0d]: got %0d want %0d", cs, mode, m, n,
                       $signed(u_mem.mem[C_AT + i]), exp_c[m * N + n]);
          end
        end
        else if (u_mem.mem[C_AT + i] !== guard) begin
          case_err = case_err + 1;
          if (case_err <= 5) $display("  GUARD case %0d mode %0d byte %0d overwritten", cs, mode, i);
        end
      end
      errors = errors + case_err;
    end
  endtask

  // mode 5: K split in two chunks (npu::GemmKSplit): tiles t and t + 1
  // accumulate side by side, one per C half (rs2[11]); each last chunk drains
  // behind (rs2[4] without rs2[1]) in the background while the other half
  // runs. No zero-point terms (CT / R hold one K tile): ob = 0, and oa *
  // sum(B) goes into the bias (QS_AT).
  integer kc, ch, u, k0, kl, stp, sbn;
  task ks_run(input integer ti, input integer c, input integer last);
    begin
      k0 = c ? kc : 0;
      kl = c ? K - kc : kc;
      cmd(7'h00, tmt[ti], (tnt[ti] << 16) | kl);
      cmd(7'h05, a_stride, c_stride);
      cmd(7'h10, BASE + A_AT + a_off + tm0[ti] * a_stride + k0, 32'd0);
      cmd(7'h05, K, c_stride);
      cmd(7'h11, BASE + B_AT + b_off + tn0[ti] * K + k0,
          ((stp % 2) << 3) | (((stp / 2) % 2) << 4));
      if (c == 0) cmd(7'h12, BASE + QS_AT + 4 * tn0[ti], 32'd2 | ((ti % 2) << 3));
      cmd(7'h13, BASE + C_AT + c_off + tm0[ti] * c_stride + tn0[ti],
          ((stp % 2) << 3) | ((ti % 2) << 5) |
          (c == 0 ? 32'h0a02 :                                  // INIT, background, C half
                    (32'h0114 | (((stp / 2) % 2) << 6) | (last ? 32'h80 : 32'h200))));
      stp = stp + 1;
    end
  endtask
  task ks_all;
    begin
      for (n = 0; n < N; n = n + 1) begin
        v = has_bias ? {u_mem.mem[Q_AT + 4*n + 3], u_mem.mem[Q_AT + 4*n + 2],
                        u_mem.mem[Q_AT + 4*n + 1], u_mem.mem[Q_AT + 4*n]} : 0;
        for (i = 0; i < K; i = i + 1) begin
          sbn = $signed(u_mem.mem[B_AT + b_off + n * K + i]);
          v = v + oa * sbn;
        end
        {u_mem.mem[QS_AT + 4*n + 3], u_mem.mem[QS_AT + 4*n + 2], u_mem.mem[QS_AT + 4*n + 1],
         u_mem.mem[QS_AT + 4*n]} = v;
      end
      cyc0 = u_mem.cycle;
      cmd(7'h01, ((act_max & 255) << 16) | ((act_min & 255) << 8) | (out_zp & 255), 32'd5);
      cmd(7'h02, mult, shift);
      stp = 0;
      for (t = 0; t < T; t = t + 2)
        for (ch = 0; ch < 2; ch = ch + 1)
          for (u = t; u < t + 2 && u < T; u = u + 1)
            ks_run(u, ch, ch == 1 && u + 1 == T);
    end
  endtask

  initial begin
    if (!$value$plusargs("vec=%s", path)) path = "sim/vectors/fc_vectors.txt";
    fd = $fopen(path, "r");
    if (fd == 0) begin $display("cannot open %0s", path); $finish; end
    repeat (3) @(negedge clk);
    rst_n = 1;

    r = $fscanf(fd, "%d", ncases);
    for (cs = 0; cs < ncases; cs = cs + 1) begin
      r = $fscanf(fd, "%d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d", typ, M, K, N, kxn,
                  has_bias, a_zp, b_zp, out_zp, act_min, act_max, mult, shift, a_off, b_off,
                  c_off, c_stride, a_stride);
      for (m = 0; m < M; m = m + 1)
        for (i = 0; i < a_stride; i = i + 1) begin
          if (i < K) r = $fscanf(fd, "%d", v); else v = $urandom;
          u_mem.mem[A_AT + a_off + m * a_stride + i] = v;
        end
      for (i = 0; i < N * K; i = i + 1) begin
        r = $fscanf(fd, "%d", v);
        u_mem.mem[B_AT + b_off + i] = v;
      end
      if (has_bias)
        for (n = 0; n < N; n = n + 1) begin
          r = $fscanf(fd, "%d", v);
          {u_mem.mem[Q_AT + 4*n + 3], u_mem.mem[Q_AT + 4*n + 2], u_mem.mem[Q_AT + 4*n + 1],
           u_mem.mem[Q_AT + 4*n]} = v;
        end
      for (i = 0; i < M * N; i = i + 1) r = $fscanf(fd, "%d", exp_c[i]);
      u_mem.stall_pct = 10 + (cs * 7) % 20;

      // tiling, as npu::Gemm
      oa = -a_zp; ob = -b_zp;
      zp = (oa != 0) || (ob != 0);
      kb = (K + 15) / 16;
      mt_max = (M < 1023) ? M : 1023;
      if (8192 / kb < mt_max) mt_max = 8192 / kb;
      tile(0);

      $display("case %0d: M %0d K %0d N %0d, %0d tiles of %0d x %0d", cs, M, K, N, T, mt_max, nt_max);
      // mode 3: as 2, the last tile behind with wait (decoupling A), the R
      // bank switched at each LOAD_A (decoupling C: a LOAD_A beside the drain)
      // mode 4: as 3 with B k-major (async, beside the drain: BATCH_MATMUL AV)
      for (i = 0; i < K * N; i = i + 1)
        u_mem.mem[B2_AT + (i % K) * N + i / K] = u_mem.mem[B_AT + b_off + i];
      for (md = 0; md < 5; md = md + 1) begin
        abank = 0;
        kxn_md = (md == 4);
        if (md == 2) tile((512 / mt_max < 64) ? 512 / mt_max : 64);
        for (i = 0; i < M * c_stride + 16; i = i + 1) u_mem.mem[C_AT + i] = i * 37 + 5;
        both_cyc = 0;
        cyc0 = u_mem.cycle;
        cmd(7'h01, ((act_max & 255) << 16) | ((act_min & 255) << 8) | (out_zp & 255),
            32'd1 | (zp ? 32'd2 : 32'd0) | (has_bias ? 32'd4 : 32'd0));
        cmd(7'h02, mult, shift);
        cmd(7'h03, oa, ob);
        cmd(7'h04, K * oa * ob, 0);
        if (md == 0) begin
          for (t = 0; t < T; t = t + 1) begin
            set_shape(t);
            if (tn0[t] == 0) load_a(t);
            load_b(t, 0, 0);
            load_q(t);
            run(t, 0);
          end
        end
        else begin
          bank = 0;
          set_shape(0);
          load_a(0);
          load_b(0, 0, 0);
          for (t = 0; t < T; t = t + 1) begin
            set_shape(t);
            if (t > 0 && tm0[t] != tm0[t-1]) begin
            if (md >= 3) abank = 1 - abank;
            load_a(t);
          end
            load_q(t);
            if (t + 1 < T) begin
              set_shape(t + 1);
              load_b(t + 1, 1 - bank, 1);
              set_shape(t);
            end
            if (md >= 3) run_dbw(t, bank, 1, t + 1 == T);
            else         run_db(t, bank, (md == 2) && (t + 1 < T));
            bank = 1 - bank;
          end
        end
        cyc_mode[md] = u_mem.cycle - cyc0;
        check(md);
        $display("case %0d FC M %0d K %0d N %0d (%0d tiles) %s: %0d cycles, rd+wr overlap %0d, %0d errors",
                 cs, M, K, N, T, md == 4 ? "KxN AC" : md == 3 ? "A + C " : md == 2 ? "behind" : md ? "async " : "sync  ", cyc_mode[md],
                 both_cyc, case_err);
      end
      // mode 5: M <= 512 (the drains name R bank 1)
      kc = ((K / 2 + 15) / 16) * 16;
      if (ob == 0 && kc < K && mt_max <= 512) begin
        tile((1024 / mt_max < 64) ? 1024 / mt_max : 64);
        for (i = 0; i < M * c_stride + 16; i = i + 1) u_mem.mem[C_AT + i] = i * 37 + 5;
        ks_all;
        cyc_mode[5] = u_mem.cycle - cyc0;
        check(5);
        ks_cases = ks_cases + 1;
        $display("case %0d FC M %0d K %0d N %0d (%0d tiles) K split: %0d cycles, %0d errors",
                 cs, M, K, N, T, cyc_mode[5], case_err);
      end
      $display("case %0d: async / sync = %0d %%, behind / async = %0d %%, A+C / behind = %0d %%, KxN / A+C = %0d %%", cs,
               cyc_mode[1] * 100 / cyc_mode[0], cyc_mode[2] * 100 / cyc_mode[1],
               cyc_mode[3] * 100 / cyc_mode[2], cyc_mode[4] * 100 / cyc_mode[3]);
    end
    if (ks_cases == 0) begin errors = errors + 1; $display("ERROR: no K split case"); end
    $display("tb_npu_fc: %0d cases, model errors %0d, errors %0d -> %s", ncases, u_mem.errors, errors,
             (errors == 0 && u_mem.errors == 0) ? "PASS" : "FAIL");
    $finish;
  end
endmodule
