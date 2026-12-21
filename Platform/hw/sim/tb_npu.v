`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// tb_npu: the final project NPU (NPU.v) end to end, as the CPU drives it:
// custom-instruction commands (NPU_start / NPU_done), an AXI memory with
// latency 40 and random stalls (axi_mem_model), and a coherence-port stub
// that acks line requests after a random delay. Each case of
// sim/vectors/npu_vectors.txt (TFLM FULLY_CONNECTED / BATCH_MATMUL reference
// outputs, gen_npu_vectors.cc) places A, B and the bias at the given byte
// offsets, runs SET_* / LOAD_A / LOAD_B / LOAD_Q / RUN and checks
//   - every C byte, and that the bytes between C rows / around C are untouched
//   - command results, a refused shape, no AXI traffic during coherence
//
//   cd Platform/hw && iverilog -g2012 -s tb_npu -o /tmp/tb_npu sim/tb_npu.v \
//     sim/axi_mem_model.v srcs/NPU*.v srcs/AXI4_Master_Interface.v
//   vvp -n /tmp/tb_npu +vec=sim/vectors/npu_vectors.txt
//////////////////////////////////////////////////////////////////////////////////
module tb_npu;
  localparam [31:0] BASE  = 32'h6000_0000;
  localparam        MEMB  = 1 << 22;
  localparam [31:0] A_AT  = 32'h0000_0000;
  localparam [31:0] B_AT  = 32'h0010_0000;
  localparam [31:0] Q_AT  = 32'h001f_0000;
  localparam [31:0] C_AT  = 32'h0020_0000;
  localparam [31:0] ERR   = 32'hffff_fffd;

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

  axi_mem_model #(.BYTES (MEMB), .BASE (BASE), .LAT (40)) u_mem (
    .clk (clk), .rst_n (rst_n),
    .AWADDR (AWADDR), .AWLEN (AWLEN), .AWVALID (AWVALID), .AWREADY (AWREADY),
    .WDATA (WDATA), .WSTRB (WSTRB), .WLAST (WLAST), .WVALID (WVALID), .WREADY (WREADY),
    .BRESP (BRESP), .BVALID (BVALID), .BREADY (BREADY),
    .ARADDR (ARADDR), .ARLEN (ARLEN), .ARVALID (ARVALID), .ARREADY (ARREADY),
    .RDATA (RDATA), .RRESP (RRESP), .RLAST (RLAST), .RVALID (RVALID), .RREADY (RREADY)
  );

  // ---------------- coherence stub ----------------
  integer coh_lines = 0, coh_wait = 0, errors = 0;
  always @(posedge clk) begin
    coh_req_ack <= 0;
    if (coh_req_valid && !coh_req_ack) begin
      if (coh_wait == 0) coh_wait = 1 + ($urandom % 4);
      coh_wait = coh_wait - 1;
      if (coh_wait == 0) begin
        coh_lines = coh_lines + 1;
        coh_req_ack <= 1;
      end
    end
    if (coh_req_valid && (ARVALID || AWVALID || RVALID || WVALID)) begin
      errors = errors + 1;
      $display("ERROR: AXI traffic during a coherence walk");
    end
  end

  // ---------------- PERF scoreboard: what the counters must show ----------------
  // job cycles: edges after the accept edge up to the finish edge (NPU_done
  // rises two edges after it: a direct command's completion goes through one
  // more register, NPU.v dd_r, so the edge before NPU_done is not counted);
  // a direct command is accepted one edge after NPU_start
  // (it goes through the command register, NPU.v "Command queue"); AXI
  // beats and bursts as the memory sees them
  integer sb_cmds = 0, sb_jobs = 0, sb_busy = 0, sb_rbeat = 0, sb_wbeat = 0, sb_ar = 0;
  reg     sb_inflight = 0, sb_taken = 0;
  always @(posedge clk) begin
    if (sb_inflight && !npu_done) sb_busy = sb_busy + 1;
    if (npu_done && sb_inflight) sb_busy = sb_busy - 1;   // the dd_r edge
    if (npu_done) sb_inflight = 0;
    if (sb_taken) begin
      sb_inflight = 1;
      sb_taken = 0;
    end
    if (npu_start && rst_n) begin
      sb_cmds = sb_cmds + 1;
      if (funct3 == 3'd1 && (funct7[6:0] >= 7'h10 && funct7[6:0] <= 7'h16)) begin
        sb_jobs = sb_jobs + 1;
        sb_taken = 1;
      end
    end
    if (RVALID && RREADY) sb_rbeat = sb_rbeat + 1;
    if (WVALID && WREADY) sb_wbeat = sb_wbeat + 1;
    if (ARVALID && ARREADY) sb_ar = sb_ar + 1;
  end

  // ---------------- command driver ----------------
  integer cyc0;
  task cmd(input [2:0] f3, input [6:0] f7, input [31:0] a, input [31:0] b, output [31:0] res,
           output integer cycles);
    begin
      @(negedge clk);
      funct3 = f3; funct7 = f7; rs1 = a; rs2 = b; npu_start = 1;
      cyc0 = u_mem.cycle;
      @(negedge clk);
      npu_start = 0;
      while (!npu_done) @(negedge clk);
      res = npu_out;
      cycles = u_mem.cycle - cyc0;
    end
  endtask

  task cmd_ok(input [6:0] f7, input [31:0] a, input [31:0] b, output integer cycles);
    reg [31:0] r;
    begin
      cmd(3'd1, f7, a, b, r, cycles);
      if (r !== 32'd0) begin
        errors = errors + 1;
        $display("ERROR: command %h returned %h", f7, r);
      end
    end
  endtask

  // SET_SHAPE (M, K, N), then RUN (first | last | behind, no coherence) to
  // C_AT; the RUN must return want
  task db_check(input integer dm, input integer dk, input integer dn, input [31:0] want);
    reg [31:0] r;
    integer t;
    begin
      cmd_ok(7'h00, dm, (dn << 16) | dk, t);
      cmd(3'd1, 7'h13, BASE + C_AT, 32'd6 | 32'h10, r, t);
      if (r !== want) begin
        errors = errors + 1;
        $display("ERROR: behind RUN M %0d K %0d N %0d returned %h, want %h", dm, dk, dn, r, want);
      end
    end
  endtask

  // clear the counters and the scoreboard (the clearing PERF is not counted)
  task perf_clear;
    reg [31:0] r;
    integer t;
    begin
      cmd(3'd1, 7'h09, 32'd0, 32'd1, r, t);
      sb_cmds = 0; sb_jobs = 0; sb_busy = 0; sb_rbeat = 0; sb_wbeat = 0; sb_ar = 0;
    end
  endtask

  // read all 16 counters; check the exact ones against the scoreboard and
  // the relations of the others. Reads 0 first: it counts the commands
  // before the first read.
  reg [31:0] pc [0:15];
  task perf_check(input integer cs, input integer async);
    integer i, t, e0;
    begin
      e0 = errors;
      for (i = 0; i < 16; i = i + 1) cmd(3'd1, 7'h09, i, 32'd0, pc[i], t);
      if (pc[0] !== sb_cmds - 16) begin errors = errors + 1; $display("ERROR: PERF case %0d commands %0d, want %0d", cs, pc[0], sb_cmds - 16); end
      if (pc[1] !== sb_jobs)  begin errors = errors + 1; $display("ERROR: PERF case %0d jobs %0d, want %0d", cs, pc[1], sb_jobs); end
      if (pc[2] !== sb_busy)  begin errors = errors + 1; $display("ERROR: PERF case %0d job cycles %0d, want %0d", cs, pc[2], sb_busy); end
      if (pc[12] !== sb_rbeat) begin errors = errors + 1; $display("ERROR: PERF case %0d R beats %0d, want %0d", cs, pc[12], sb_rbeat); end
      if (pc[14] !== sb_wbeat) begin errors = errors + 1; $display("ERROR: PERF case %0d W beats %0d, want %0d", cs, pc[14], sb_wbeat); end
      if (pc[15] !== sb_ar)    begin errors = errors + 1; $display("ERROR: PERF case %0d AR bursts %0d, want %0d", cs, pc[15], sb_ar); end
      if (!async && (pc[3] !== 0 || pc[6] !== 0)) begin
        errors = errors + 1; $display("ERROR: PERF case %0d async counters %0d %0d", cs, pc[3], pc[6]);
      end
      if (pc[4] > pc[2] || pc[10] > pc[5] || pc[10] > pc[7] + pc[8] || pc[12] > pc[11] ||
          pc[14] > pc[13] || pc[5] == 0 || pc[7] == 0 || pc[9] == 0) begin
        errors = errors + 1; $display("ERROR: PERF case %0d counter relations", cs);
      end
      if (errors != e0 || cs == 0)
        $display("  PERF case %0d: cmds %0d jobs %0d job %0d hold %0d coh %0d rd %0d async %0d core %0d ew %0d ow %0d ovl %0d rout %0d R %0d wout %0d W %0d AR %0d",
                 cs, pc[0], pc[1], pc[2], pc[3], pc[4], pc[5], pc[6], pc[7], pc[8], pc[9],
                 pc[10], pc[11], pc[12], pc[13], pc[14], pc[15]);
    end
  endtask

  // ---------------- cases ----------------
  reg [8*256-1:0] path;
  integer fd, ncases, cs, r, i, m, n, v;
  integer typ, M, K, N, kxn, has_bias, a_zp, b_zp, out_zp, act_min, act_max, mult, shift;
  integer a_off, b_off, c_off, c_stride, a_stride, oa, ob;
  integer t_a, t_b, t_q, t_run, t_set, case_err;
  integer exp_c [0:262143];
  reg [7:0] guard;
  reg [31:0] res;

  initial begin
    if (!$value$plusargs("vec=%s", path)) path = "sim/vectors/npu_vectors.txt";
    fd = $fopen(path, "r");
    if (fd == 0) begin $display("cannot open %0s", path); $finish; end
    repeat (3) @(negedge clk);
    rst_n = 1;

    // bring-up: COMP and a refused shape
    cmd(3'd0, 7'd3, 32'd10, 32'd20, res, t_set);
    if (res !== 32'd33) begin errors = errors + 1; $display("ERROR: COMP %0d", res); end
    cmd(3'd1, 7'h00, 32'd125, {16'd2048, 16'd2048}, res, t_set);
    if (res !== ERR) begin errors = errors + 1; $display("ERROR: big shape accepted"); end
    cmd(3'd1, 7'h10, BASE, 32'd1, res, t_set);
    if (res !== ERR) begin errors = errors + 1; $display("ERROR: LOAD_A after a bad shape: %h", res); end

    r = $fscanf(fd, "%d", ncases);
    for (cs = 0; cs < ncases; cs = cs + 1) begin
      r = $fscanf(fd, "%d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d", typ, M, K, N, kxn,
                  has_bias, a_zp, b_zp, out_zp, act_min, act_max, mult, shift, a_off, b_off,
                  c_off, c_stride, a_stride);
      // A rows (stride a_stride; the gap bytes are random)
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
      // C area: a known pattern (checked for the bytes the NPU must not write)
      for (i = 0; i < M * c_stride + 16; i = i + 1) u_mem.mem[C_AT + i] = i * 37 + 5;
      u_mem.stall_pct = (cs * 13) % 45;

      oa = -a_zp; ob = -b_zp;
      perf_clear;
      cmd_ok(7'h00, M, (N << 16) | K, t_set);
      cmd_ok(7'h01, ((act_max & 255) << 16) | ((act_min & 255) << 8) | (out_zp & 255),
             32'd3 | (has_bias ? 32'd4 : 32'd0), t_set);
      cmd_ok(7'h02, mult, shift, t_set);
      cmd_ok(7'h03, oa, ob, t_set);
      cmd_ok(7'h04, K * oa * ob, 0, t_set);
      cmd_ok(7'h05, a_stride, c_stride, t_set);
      cmd_ok(7'h10, BASE + A_AT + a_off, 32'd1, t_a);
      cmd_ok(7'h05, 0, c_stride, t_set);
      cmd_ok(7'h11, BASE + B_AT + b_off, 32'd1 | (kxn << 1), t_b);
      t_q = 0;
      if (has_bias) cmd_ok(7'h12, BASE + Q_AT, 32'd3, t_q);
      cmd_ok(7'h13, BASE + C_AT + c_off, 32'd7, t_run);
      perf_check(cs, 0);

      // check C and the untouched bytes
      case_err = 0;
      for (i = 0; i < M * c_stride + 16; i = i + 1) begin
        m = (i - c_off) / c_stride;
        n = (i - c_off) % c_stride;
        guard = i * 37 + 5;
        if (i >= c_off && m < M && n < N) begin
          if ($signed(u_mem.mem[C_AT + i]) !== exp_c[m * N + n]) begin
            case_err = case_err + 1;
            if (case_err <= 5)
              $display("  MISMATCH case %0d C[%0d][%0d]: got %0d want %0d", cs, m, n,
                       $signed(u_mem.mem[C_AT + i]), exp_c[m * N + n]);
          end
        end
        else if (u_mem.mem[C_AT + i] !== guard) begin
          case_err = case_err + 1;
          if (case_err <= 5) $display("  GUARD case %0d byte %0d overwritten", cs, i);
        end
      end
      errors = errors + case_err;
      $display("case %0d %s M %0d K %0d N %0d %s: LOAD_A %0d, LOAD_B %0d, LOAD_Q %0d, RUN %0d cycles, %0d errors",
               cs, typ ? "BMM" : "FC ", M, K, N, kxn ? "KxN" : "NxK", t_a, t_b, t_q, t_run, case_err);
    end
    // drain behind needs the shape to fit half a C (M * NB <= 1024) and half a
    // Q (NB <= 64); else the RUN is refused and nothing starts. Data are the
    // last case's buffers (only the return codes and later commands matter).
    cmd_ok(7'h05, 32'd16, 32'd1040, t_set);
    db_check(64, 16, 256, 32'd0);               // 1024 words: accepted
    db_check(65, 16, 256, ERR);                 // 1040 words: refused
    db_check(1, 16, 1024, 32'd0);               // NB 64: accepted
    db_check(1, 16, 1040, ERR);                 // NB 65: refused
    cmd_ok(7'h00, 32'd65, (32'd256 << 16) | 32'd16, t_set);
    cmd_ok(7'h13, BASE + C_AT, 32'd6, t_run);   // the same shape as a plain RUN: fine
    $display("drain behind capacity: 4 checks, %0d errors so far", errors);

    // the whole C holds M * NB <= 2048 words
    cmd_ok(7'h00, 32'd128, (32'd256 << 16) | 32'd16, t_set);
    cmd(3'd1, 7'h00, 32'd129, (32'd256 << 16) | 32'd16, res, t_set);
    if (res !== ERR) begin errors = errors + 1; $display("ERROR: shape of 2064 C words accepted"); end
    $display("C capacity: 2 checks, %0d errors so far", errors);

    // an illegal output range: NPU_BUS, and the NPU takes the next job
    cmd_ok(7'h05, 32'd16, 32'd16, t_set);
    cmd_ok(7'h00, 32'd40, (32'd16 << 16) | 32'd16, t_set);
    cmd(3'd1, 7'h13, 32'h5000_0000, 32'd6, res, t_run);
    if (res !== 32'hffff_fffe) begin errors = errors + 1; $display("ERROR: RUN to an illegal C: %h", res); end
    cmd_ok(7'h13, BASE + C_AT, 32'd6, t_run);
    $display("illegal C: 2 checks, %0d errors so far", errors);

    // per-channel quantization is gone: SET_QUANT without rs2[0], LOAD_Q of
    // records and a drain RUN after it are refused
    cmd(3'd1, 7'h01, 32'h007f_8000, 32'd0, res, t_set);
    if (res !== ERR) begin errors = errors + 1; $display("ERROR: per-channel SET_QUANT accepted"); end
    cmd(3'd1, 7'h13, BASE + C_AT, 32'd6, res, t_run);
    if (res !== ERR) begin errors = errors + 1; $display("ERROR: drain RUN after it: %h", res); end
    cmd(3'd1, 7'h12, BASE + Q_AT, 32'd0, res, t_set);
    if (res !== ERR) begin errors = errors + 1; $display("ERROR: LOAD_Q of records accepted"); end
    cmd_ok(7'h01, 32'h007f_8000, 32'd1, t_set);
    cmd_ok(7'h13, BASE + C_AT, 32'd6, t_run);
    // queued: the error comes back at QDRAIN
    cmd(3'd3, 7'h01, 32'h007f_8000, 32'd0, res, t_set);
    cmd(3'd1, 7'h19, 32'd0, 32'd0, res, t_set);
    if (res !== ERR) begin errors = errors + 1; $display("ERROR: queued per-channel SET_QUANT: QDRAIN %h", res); end
    cmd_ok(7'h01, 32'h007f_8000, 32'd1, t_set);
    $display("per-channel refused: 4 checks, %0d errors so far", errors);

    // Q half 1 holds N <= 1024: with N = 1040 LOAD_Q and a drain RUN on half 1
    // are refused, LOAD_Q on half 0 (both halves) is taken
    cmd_ok(7'h00, 32'd1, (32'd1040 << 16) | 32'd16, t_set);
    cmd(3'd1, 7'h12, BASE + Q_AT, 32'h0a, res, t_set);
    if (res !== ERR) begin errors = errors + 1; $display("ERROR: LOAD_Q N 1040 to half 1: %h", res); end
    cmd(3'd1, 7'h13, BASE + C_AT, 32'h26, res, t_run);
    if (res !== ERR) begin errors = errors + 1; $display("ERROR: RUN N 1040 on Q half 1: %h", res); end
    cmd_ok(7'h12, BASE + Q_AT, 32'h02, t_set);
    $display("Q half: 3 checks, %0d errors so far", errors);

    // two K-split GEMMs side by side (RUN rs2[11]: C half rs2[5], Q half
    // rs2[5]) against the same two run one after the other: M 125, K 512 in
    // chunks of 256, two N groups of 128; operands dense per chunk / tile
    begin : hs_test
      integer g, k, m, n, i, hs_bad, t;
      reg [31:0] rs;
      localparam [31:0] HA = 32'h0030_0000, HB = 32'h0031_0000, HQ = 32'h0033_0000,
                        HC0 = 32'h0034_0000, HC1 = 32'h0035_0000;
      for (i = 0; i < 2 * 125 * 256; i = i + 1) u_mem.mem[HA + i] = $urandom;
      for (i = 0; i < 4 * 128 * 256; i = i + 1) u_mem.mem[HB + i] = $urandom;
      for (i = 0; i < 4 * 256; i = i + 1) u_mem.mem[HQ + i] = (i % 4 == 3) ? (($urandom % 2) ? 8'hff : 8'h00) : $urandom;
      for (i = 0; i < 125 * 256; i = i + 1) begin u_mem.mem[HC0 + i] = 8'h11; u_mem.mem[HC1 + i] = 8'h22; end
      cmd_ok(7'h00, 32'd125, (32'd128 << 16) | 32'd256, t);
      cmd_ok(7'h01, (32'd127 << 16) | (32'h80 << 8) | 32'd5, 32'd5, t);
      cmd_ok(7'h02, 32'd1518500250, 32'hffff_fff4, t);
      cmd_ok(7'h03, 0, 0, t);
      cmd_ok(7'h04, 0, 0, t);
      cmd_ok(7'h05, 0, 32'd256, t);
      // chunk k in A words 2000 k ..
      for (k = 0; k < 2; k = k + 1) cmd_ok(7'h10, BASE + HA + k * 125 * 256, (k * 2000) << 16, t);
      // one after the other: group g, chunks 0, 1 (C addressed as a whole)
      for (g = 0; g < 2; g = g + 1) begin
        cmd_ok(7'h12, BASE + HQ + g * 512, 32'd2, t);
        for (k = 0; k < 2; k = k + 1) begin
          cmd_ok(7'h11, BASE + HB + (g * 2 + k) * 32768, (k & 1) << 3, t);
          cmd_ok(7'h13, BASE + HC0 + g * 128, (k == 0 ? 32'd2 : 32'd4) | ((k & 1) << 3) | ((k * 2000) << 16), t);
        end
      end
      // side by side: chunk 0 of both groups, then chunk 1 of both (drains)
      for (g = 0; g < 2; g = g + 1) cmd_ok(7'h12, BASE + HQ + g * 512, 32'd2 | (g << 3), t);
      for (k = 0; k < 2; k = k + 1)
        for (g = 0; g < 2; g = g + 1) begin
          cmd_ok(7'h11, BASE + HB + (g * 2 + k) * 32768, g << 3, t);
          cmd_ok(7'h13, BASE + HC1 + g * 128, (k == 0 ? 32'd2 : 32'd4) | (g << 3) | (g << 5) | (32'd1 << 11) |
                 ((k * 2000) << 16), t);
        end
      hs_bad = 0;
      for (i = 0; i < 125 * 256; i = i + 1)
        if (u_mem.mem[HC1 + i] !== u_mem.mem[HC0 + i]) begin
          hs_bad = hs_bad + 1;
          if (hs_bad <= 3) $display("  C half byte %0d: %h, want %h", i, u_mem.mem[HC1 + i], u_mem.mem[HC0 + i]);
        end
      errors = errors + hs_bad;
      // refused: rs2[11] with drain behind, or a shape over half a C
      cmd(3'd1, 7'h13, BASE + HC1, 32'h0816, rs, t);
      if (rs !== ERR) begin errors = errors + 1; $display("ERROR: rs2[11] with drain behind: %h", rs); end
      cmd_ok(7'h00, 32'd125, (32'd256 << 16) | 32'd16, t);
      cmd(3'd1, 7'h13, BASE + HC1, 32'h0802, rs, t);
      if (rs !== ERR) begin errors = errors + 1; $display("ERROR: rs2[11] over half a C: %h", rs); end
      $display("C halves side by side: %0d bytes differ, %0d errors so far", hs_bad, errors);
    end

    $display("tb_npu: %0d cases, coherence lines %0d, model errors %0d, errors %0d -> %s",
             ncases, coh_lines, u_mem.errors, errors,
             (errors == 0 && u_mem.errors == 0) ? "PASS" : "FAIL");
    $finish;
  end
endmodule
