`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// tb_npu_ew: the NPU's elementwise path (NPU_EwCore) end to end, as the
// driver uses it: LOAD_A of a random 256 x 256 table (rs2[1]), LOAD_A of the
// two operands into the A buffer (rs2[28:16] = first word), SET_EWSHAPE /
// SET_EWX / SET_EWY, EW_RUN. AXI memory with latency 40 and random stalls,
// a coherence stub. Every broadcast pattern of the BERT model (full, row,
// column, scalar operands), unaligned operands and outputs, source and
// output row strides; checks every output byte against T[x][y] and that the
// bytes around / between output rows are untouched. A second table is
// loaded halfway. Then the other modes against models in this testbench:
// COPY (both TRANSPOSE 0,2,1,3 walks and a RESHAPE-like copy), RSUM (int32
// row sums), STAT + OUT (the two halves of the int8 softmax, with random
// exp / acc tables, random per-row scale / shift, 64-bit SRDHM here), and
// ARITH (ADD / MUL / SQD: random H0 / H1 tables and sorted thresholds,
// LOAD_A of the 768-word parameter block, the same broadcast cases).
//
//   cd Platform/hw && iverilog -g2012 -s tb_npu_ew -o /tmp/tb_npu_ew sim/tb_npu_ew.v \
//     sim/axi_mem_model.v srcs/NPU*.v srcs/AXI4_Master_Interface.v
//   vvp -n /tmp/tb_npu_ew
//////////////////////////////////////////////////////////////////////////////////
module tb_npu_ew;
  localparam [31:0] BASE  = 32'h6000_0000;
  localparam        MEMB  = 1 << 22;
  localparam [31:0] T_AT  = 32'h0000_0000;
  localparam [31:0] X_AT  = 32'h0010_0000;
  localparam [31:0] Y_AT  = 32'h0018_0000;
  localparam [31:0] O_AT  = 32'h0020_0000;
  localparam [31:0] S_AT  = 32'h0030_0000;     // STAT records
  localparam [31:0] T2_AT = 32'h0008_0000;     // a second ARITH block (table set 1)
  localparam [31:0] Z_AT  = 32'h0038_0000;     // data loaded beside a job
  localparam [31:0] GA_AT = 32'h0039_0000;     // GEMM beside a background EW_RUN
  localparam [31:0] GB_AT = 32'h003a_0000;
  localparam [31:0] GC_AT = 32'h003b_0000;     // alone, then beside (+ 0x8000)
  localparam [31:0] ERR   = 32'hffff_fffd;

  localparam FULL = 0, ROW = 1, COL = 2, SCAL = 3;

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
  integer coh_reqs = 0, coh_wait = 0, errors = 0;
  always @(posedge clk) begin
    coh_req_ack <= 0;
    if (coh_req_valid && !coh_req_ack) begin
      if (coh_wait == 0) coh_wait = 1 + ($urandom % 4);
      coh_wait = coh_wait - 1;
      if (coh_wait == 0) begin
        coh_reqs = coh_reqs + 1;
        coh_req_ack <= 1;
      end
    end
  end

  // ---------------- command driver ----------------
  integer cyc0;
  task cmd(input [6:0] f7, input [31:0] a, input [31:0] b, output [31:0] res,
           output integer cycles);
    begin
      @(negedge clk);
      funct3 = 3'd1; funct7 = f7; rs1 = a; rs2 = b; npu_start = 1;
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
      cmd(f7, a, b, r, cycles);
      if (r !== 32'd0) begin
        errors = errors + 1;
        $display("ERROR: command %h (%h, %h) returned %h", f7, a, b, r);
      end
    end
  endtask

  integer t_tab;                                // table LOAD_A cycles

  // ---------------- operands ----------------
  // operand of mode md for an R x C output: source rows / length (bytes)
  function integer op_rows(input integer md, input integer R);
    op_rows = (md == FULL || md == ROW) ? R : 1;
  endfunction
  function integer op_len(input integer md, input integer C);
    op_len = (md == FULL || md == COL) ? C : 1;
  endfunction
  // A words the operand takes
  function integer op_words(input integer md, input integer R, input integer C);
    op_words = op_rows(md, R) * ((op_len(md, C) + 15) / 16);
  endfunction

  // operand value at (m, c) in memory (source row stride ld; 0 = dense)
  function [7:0] op_val(input [31:0] at, input integer md, input integer m, input integer c,
                        input integer ld, input integer C);
    integer rr, cc, st;
    begin
      rr = (md == FULL || md == ROW) ? m : 0;
      cc = (md == FULL || md == COL) ? c : 0;
      st = (ld != 0) ? ld : op_len(md, C);
      op_val = u_mem.mem[at + rr * st + cc];
    end
  endfunction

  task load_op(input [31:0] at, input integer md, input integer R, input integer C,
               input integer ld, input integer base, output integer cycles);
    integer i, rows, len, st;
    begin
      rows = op_rows(md, R);
      len  = op_len(md, C);
      st   = (ld != 0) ? ld : len;
      for (i = 0; i < rows * st + 8; i = i + 1) u_mem.mem[at + i] = $urandom;
      cmd_ok(7'h00, rows, (16 << 16) | len, cycles);
      cmd_ok(7'h05, ld, 0, cycles);
      cmd_ok(7'h10, BASE + at, (base << 16) | 32'd1, cycles);
    end
  endtask

  task set_op(input [6:0] f7, input integer md, input integer C, input integer base);
    integer rstep, cstep, t;
    begin
      rstep = (md == FULL) ? (C + 15) / 16 : (md == ROW) ? 1 : 0;
      cstep = (md == FULL || md == COL) ? 1 : 0;
      cmd_ok(f7, base, (cstep << 16) | rstep, t);
    end
  endtask

  // ---------------- ARITH parameters ----------------
  integer ew_mode = 5;                          // 5 / 6 / 7 ARITH
  integer ah0 [0:255], ah1 [0:255], ath [0:254];

  function integer ar_v(input integer op, input [7:0] x, input [7:0] y);
    integer a, b;
    begin
      a = ah0[x ^ 8'h80];
      b = ah1[y ^ 8'h80];
      ar_v = (op == 6) ? a * b : (op == 7) ? (a - b) * (a - b) : a + b;
    end
  endfunction

  function [7:0] ar_out(input integer op, input [7:0] x, input [7:0] y);
    integer v, j, n;
    begin
      v = ar_v(op, x, y);
      n = 0;
      for (j = 0; j < 255; j = j + 1) if (ath[j] <= v) n = n + 1;
      ar_out = n - 128;
    end
  endfunction

  task load_arith(input integer op);
    integer i, j, t, lo, hi;
    begin
      lo = (op == 6) ? -255 : (op == 7) ? -32640 : -(1 << 20);
      hi = -lo;
      for (i = 0; i < 256; i = i + 1) begin
        ah0[i] = lo + ($urandom % (hi - lo + 1));
        ah1[i] = lo + ($urandom % (hi - lo + 1));
      end
      // thresholds: values that occur, sorted; some repeated, the last ones
      // out of reach, the first one below everything
      for (j = 0; j < 255; j = j + 1) ath[j] = ar_v(op, $urandom, $urandom);
      for (j = 0; j < 255; j = j + 1)
        for (i = 0; i < 254 - j; i = i + 1)
          if (ath[i] > ath[i+1]) begin t = ath[i]; ath[i] = ath[i+1]; ath[i+1] = t; end
      ath[0] = 32'h8000_0000;
      ath[100] = ath[99];
      ath[101] = ath[99];
      for (j = 250; j < 255; j = j + 1) ath[j] = 32'h7fff_ffff;
      for (i = 0; i < 768; i = i + 1) begin
        t = (i < 256) ? ah0[i] : (i < 512) ? ah1[i - 256] : (i < 767) ? ath[i - 512] : 0;
        {u_mem.mem[T_AT + 4*i + 3], u_mem.mem[T_AT + 4*i + 2], u_mem.mem[T_AT + 4*i + 1],
         u_mem.mem[T_AT + 4*i]} = t;
      end
      cmd_ok(7'h00, 3, (16 << 16) | 1024, t_tab);
      cmd_ok(7'h05, 0, 0, t_tab);
      cmd_ok(7'h10, BASE + T_AT, 32'd3, t_tab);      // table, coherence
      ew_mode = op;
    end
  endtask

  // ---------------- one case ----------------
  integer t_x, t_y, t_run, t_set, case_err, ncases = 0;

  task run_case(input integer R, input integer C, input integer mx, input integer my,
                input integer x_off, input integer y_off, input integer o_off,
                input integer ldx, input integer ldo);
    integer i, m, c, xw, os, pos;
    reg [7:0] x, y, want, guard;
    begin
      xw = op_words(mx, R, C);
      load_op(X_AT + x_off, mx, R, C, (mx == FULL) ? ldx : 0, 0, t_x);
      load_op(Y_AT + y_off, my, R, C, 0, xw, t_y);
      set_op(7'h07, mx, C, 0);
      set_op(7'h08, my, C, xw);
      os = (ldo != 0) ? ldo : C;
      for (i = 0; i < R * os + o_off + 16; i = i + 1) u_mem.mem[O_AT + i] = i * 37 + 5;
      cmd_ok(7'h06, R, (ew_mode << 16) | C, t_set);
      cmd_ok(7'h05, 0, ldo, t_set);
      cmd_ok(7'h16, BASE + O_AT + o_off, 32'd1, t_run);

      case_err = 0;
      for (i = 0; i < R * os + o_off + 16; i = i + 1) begin
        pos   = i - o_off;
        m     = pos / os;
        c     = pos % os;
        guard = i * 37 + 5;
        if (pos >= 0 && m < R && c < C) begin
          x    = op_val(X_AT + x_off, mx, m, c, (mx == FULL) ? ldx : 0, C);
          y    = op_val(Y_AT + y_off, my, m, c, 0, C);
          want = ar_out(ew_mode, x, y);
          if (u_mem.mem[O_AT + i] !== want) begin
            case_err = case_err + 1;
            if (case_err <= 5)
              $display("  MISMATCH case %0d out[%0d][%0d]: got %0d want %0d (x %0d y %0d)",
                       ncases, m, c, u_mem.mem[O_AT + i], want, x, y);
          end
        end
        else if (u_mem.mem[O_AT + i] !== guard) begin
          case_err = case_err + 1;
          if (case_err <= 5) $display("  GUARD case %0d byte %0d overwritten", ncases, i);
        end
      end
      errors = errors + case_err;
      $display("case %0d mode %0d R %0d C %0d x %0d y %0d: LOAD x %0d, y %0d, EW_RUN %0d cycles (%0d elements), %0d errors",
               ncases, ew_mode, R, C, mx, my, t_x, t_y, t_run, R * C, case_err);
      ncases = ncases + 1;
    end
  endtask

  // ---------------- chunked full x full, async LOAD_A beside EW_RUN ----------------
  // as the driver: rows in chunks of rc, chunk i in A region i % 2 (X then Y);
  // ov = 1: the next chunk's loads are async (LOAD_A rs2[2]) and each EW_RUN
  // but the last overlaps them (EW_RUN rs2[2]); ov = 0: all synchronous
  task run_chunked(input integer R, input integer C, input integer rc, input integer ov);
    integer i, m, c, cb, nch, ch, r0, rt, reg_b, t, t0, n_bad;
    reg [7:0] x, y, want;
    begin
      cb  = (C + 15) / 16;
      nch = (R + rc - 1) / rc;
      for (i = 0; i < R * C + 8; i = i + 1) begin
        u_mem.mem[X_AT + i] = $urandom;
        u_mem.mem[Y_AT + i] = $urandom;
      end
      for (i = 0; i < R * C + 16; i = i + 1) u_mem.mem[O_AT + i] = i * 37 + 5;
      t0 = u_mem.cycle;
      // chunk 0, synchronous
      rt = (rc < R) ? rc : R;
      cmd_ok(7'h00, rt, (16 << 16) | C, t);
      cmd_ok(7'h05, 0, 0, t);
      cmd_ok(7'h10, BASE + X_AT, 32'd1, t);
      cmd_ok(7'h10, BASE + Y_AT, ((rt * cb) << 16) | 32'd1, t);
      for (ch = 0; ch < nch; ch = ch + 1) begin
        r0    = ch * rc;
        rt    = (R - r0 < rc) ? R - r0 : rc;
        reg_b = (ch % 2) ? 4096 : 0;
        // next chunk's X (async), this chunk's run, next chunk's Y (async)
        if (ch + 1 < nch) begin
          m = (R - r0 - rt < rc) ? R - r0 - rt : rc;
          cmd_ok(7'h00, m, (16 << 16) | C, t);
          cmd_ok(7'h05, 0, 0, t);
          cmd_ok(7'h10, BASE + X_AT + (r0 + rt) * C, (((4096 - reg_b)) << 16) | (ov ? 32'd5 : 32'd1), t);
          if (!ov) cmd_ok(7'h10, BASE + Y_AT + (r0 + rt) * C, (((4096 - reg_b) + m * cb) << 16) | 32'd1, t);
        end
        cmd_ok(7'h07, reg_b, (1 << 16) | cb, t);
        cmd_ok(7'h08, reg_b + rt * cb, (1 << 16) | cb, t);
        cmd_ok(7'h06, rt, (ew_mode << 16) | C, t);
        cmd_ok(7'h05, 0, 0, t);
        cmd_ok(7'h16, BASE + O_AT + r0 * C, (ov && ch + 1 < nch) ? 32'd5 : 32'd1, t);
        if (ov && ch + 1 < nch) begin
          cmd_ok(7'h00, m, (16 << 16) | C, t);
          cmd_ok(7'h05, 0, 0, t);
          cmd_ok(7'h10, BASE + Y_AT + (r0 + rt) * C, (((4096 - reg_b) + m * cb) << 16) | 32'd5, t);
        end
      end
      t = u_mem.cycle - t0;
      n_bad = 0;
      for (i = 0; i < R * C + 16; i = i + 1) begin
        if (i < R * C) begin
          x    = u_mem.mem[X_AT + i];
          y    = u_mem.mem[Y_AT + i];
          want = ar_out(ew_mode, x, y);
        end
        else begin
          want = i * 37 + 5;
        end
        if (u_mem.mem[O_AT + i] !== want) begin
          n_bad = n_bad + 1;
          if (n_bad <= 5) $display("  MISMATCH chunked byte %0d: got %0d want %0d", i, u_mem.mem[O_AT + i], want);
        end
      end
      errors = errors + n_bad;
      $display("chunk%s R %0d C %0d rows/chunk %0d (%0d chunks): %0d cycles in all, %0d errors",
               ov ? "+a" : "  ", R, C, rc, nch, t, n_bad);
    end
  endtask

  // ---------------- EW_RUN output to the A buffer (rs2[3]) ----------------
  // z = f(x, y) to A (in place over x, or at word dst with row step cb + pad),
  // then z2 = f(z, y) in place over z, then COPY z2 out: out = f(f(x, y), y)
  task run_toa(input integer R, input integer C, input integer my, input integer inplace,
               input integer pad);
    integer i, m, c, cb, xw, yw, dst, rs, t, t0, n_bad;
    reg [7:0] x, y, z, want;
    begin
      cb  = (C + 15) / 16;
      xw  = R * cb;
      yw  = op_words(my, R, C);
      rs  = cb + pad;
      dst = inplace ? 0 : xw + yw + 3;
      t0 = u_mem.cycle;
      load_op(X_AT, FULL, R, C, 0, 0, t);
      load_op(Y_AT, my, R, C, 0, xw, t);
      for (i = 0; i < R * C + 16; i = i + 1) u_mem.mem[O_AT + i] = i * 37 + 5;
      // pass 1: f(x, y) -> A[dst]
      set_op(7'h07, FULL, C, 0);
      set_op(7'h08, my, C, xw);
      cmd_ok(7'h06, R, (ew_mode << 16) | C, t);
      cmd_ok(7'h16, (rs << 16) | dst, 32'd9, t);            // to A (rs2[0] ignored)
      // pass 2: f(z, y) -> in place
      cmd_ok(7'h07, dst, (1 << 16) | rs, t);
      cmd_ok(7'h16, (rs << 16) | dst, 32'd8, t);
      // COPY out
      cmd_ok(7'h07, dst, (1 << 16) | rs, t);
      cmd_ok(7'h06, R, (1 << 16) | C, t);
      cmd_ok(7'h05, 0, 0, t);
      cmd_ok(7'h16, BASE + O_AT, 32'd1, t);
      t = u_mem.cycle - t0;
      n_bad = 0;
      for (i = 0; i < R * C + 16; i = i + 1) begin
        m = i / C;
        c = i % C;
        if (i < R * C) begin
          x    = op_val(X_AT, FULL, m, c, 0, C);
          y    = op_val(Y_AT, my, m, c, 0, C);
          z    = ar_out(ew_mode, x, y);
          want = ar_out(ew_mode, z, y);
        end
        else begin
          want = i * 37 + 5;
        end
        if (u_mem.mem[O_AT + i] !== want) begin
          n_bad = n_bad + 1;
          if (n_bad <= 5) $display("  MISMATCH to-A byte %0d: got %0d want %0d", i, u_mem.mem[O_AT + i], want);
        end
      end
      errors = errors + n_bad;
      $display("to-A mode %0d R %0d C %0d y %0d %s row step %0d: %0d cycles in all, %0d errors",
               ew_mode, R, C, my, inplace ? "in place" : "apart   ", rs, t, n_bad);
      ncases = ncases + 1;
    end
  endtask

  // ---------------- COPY: TRANSPOSE (0, 2, 1, 3) of [A][B][D] ----------------
  // input loaded as A * B rows of D; out[b][a][d] = in[a][b][d]
  task run_transpose(input integer A, input integer B, input integer D, input integer by_b,
                     input integer x_off, input integer o_off);
    integer i, a, b, d, dw, t, cyc, n_bad;
    reg [7:0] want;
    begin
      dw = (D + 15) / 16;
      for (i = 0; i < A * B * D; i = i + 1) u_mem.mem[X_AT + x_off + i] = $urandom;
      for (i = 0; i < A * B * D + o_off + 16; i = i + 1) u_mem.mem[O_AT + i] = i * 37 + 5;
      cmd_ok(7'h00, A * B, (16 << 16) | D, t);
      cmd_ok(7'h05, 0, 0, t);
      cmd_ok(7'h10, BASE + X_AT + x_off, 32'd1, t_x);
      cyc = 0;
      if (by_b) begin
        for (b = 0; b < B; b = b + 1) begin
          cmd_ok(7'h07, b * dw, (1 << 16) | (B * dw), t);
          cmd_ok(7'h06, A, (1 << 16) | D, t);
          cmd_ok(7'h05, 0, 0, t);
          cmd_ok(7'h16, BASE + O_AT + o_off + b * A * D, 32'd1, t);
          cyc = cyc + t;
        end
      end
      else begin
        for (a = 0; a < A; a = a + 1) begin
          cmd_ok(7'h07, a * B * dw, (1 << 16) | dw, t);
          cmd_ok(7'h06, B, (1 << 16) | D, t);
          cmd_ok(7'h05, 0, A * D, t);
          cmd_ok(7'h16, BASE + O_AT + o_off + a * D, 32'd1, t);
          cyc = cyc + t;
        end
      end
      n_bad = 0;
      for (i = 0; i < A * B * D + o_off + 16; i = i + 1) begin
        if (i >= o_off && i < o_off + A * B * D) begin
          b = (i - o_off) / (A * D);  a = ((i - o_off) / D) % A;  d = (i - o_off) % D;
          want = u_mem.mem[X_AT + x_off + (a * B + b) * D + d];
        end
        else want = i * 37 + 5;
        if (u_mem.mem[O_AT + i] !== want) begin
          n_bad = n_bad + 1;
          if (n_bad <= 5) $display("  MISMATCH transpose byte %0d: got %0d want %0d", i, u_mem.mem[O_AT + i], want);
        end
      end
      errors = errors + n_bad;
      $display("copy  transpose [%0d][%0d][%0d] by_%s: LOAD %0d, EW_RUNs %0d cycles, %0d errors",
               A, B, D, by_b ? "b" : "a", t_x, cyc, n_bad);
    end
  endtask

  // ---------------- RSUM ----------------
  task run_rsum(input integer R, input integer C, input integer x_off);
    integer i, m, c, t, n_bad, cb;
    reg signed [31:0] want, got;
    begin
      cb = (C + 15) / 16;
      load_op(X_AT + x_off, FULL, R, C, 0, 0, t_x);
      for (i = 0; i < R * 4 + 16; i = i + 1) u_mem.mem[O_AT + i] = i * 37 + 5;
      cmd_ok(7'h07, 0, (1 << 16) | cb, t);
      cmd_ok(7'h06, R, (2 << 16) | C, t);
      cmd_ok(7'h05, 0, 0, t);
      cmd_ok(7'h16, BASE + O_AT, 32'd1, t_run);
      n_bad = 0;
      for (m = 0; m < R; m = m + 1) begin
        want = 0;
        for (c = 0; c < C; c = c + 1) want = want + $signed(u_mem.mem[X_AT + x_off + m * C + c]);
        got = {u_mem.mem[O_AT + 4*m + 3], u_mem.mem[O_AT + 4*m + 2], u_mem.mem[O_AT + 4*m + 1], u_mem.mem[O_AT + 4*m]};
        if (got !== want) begin
          n_bad = n_bad + 1;
          if (n_bad <= 5) $display("  MISMATCH rsum row %0d: got %0d want %0d", m, got, want);
        end
      end
      for (i = R * 4; i < R * 4 + 16; i = i + 1)
        if (u_mem.mem[O_AT + i] !== ((i * 37 + 5) & 255)) n_bad = n_bad + 1;
      errors = errors + n_bad;
      $display("rsum  R %0d C %0d: LOAD %0d, EW_RUN %0d cycles, %0d errors", R, C, t_x, t_run, n_bad);
    end
  endtask

  // ---------------- loads beside EW_RUNs to A (table sets) ----------------
  // op q (set 1) after op p (set 0): q's block loads async into set 1 while
  // p runs to A in place; then an async LOAD_A of Z while q runs to A in
  // place. Checks q(p(x, y), y) and Z (COPY out).
  integer bh0 [0:255], bh1 [0:255], bth [0:254];
  integer pq_op;

  function [7:0] ar_out_b(input integer op, input [7:0] x, input [7:0] y);
    integer a, b, v, j, n;
    begin
      a = bh0[x ^ 8'h80];
      b = bh1[y ^ 8'h80];
      v = (op == 6) ? a * b : (op == 7) ? (a - b) * (a - b) : a + b;
      n = 0;
      for (j = 0; j < 255; j = j + 1) if (bth[j] <= v) n = n + 1;
      ar_out_b = n - 128;
    end
  endfunction

  task run_pipe(input integer R, input integer C, input integer p, input integer q);
    integer i, m, c, cb, xw, yw, zw, t, t0, n_bad, zoff;
    reg [7:0] x, y, want;
    begin
      cb = (C + 15) / 16;
      xw = R * cb;
      yw = R;                                   // Y: a row operand
      zw = xw + yw + 4;                         // Z words
      // q's block into memory (set 1 later), then p into set 0 (sync)
      load_arith(q);
      for (i = 0; i < 256; i = i + 1) begin bh0[i] = ah0[i]; bh1[i] = ah1[i]; end
      for (i = 0; i < 255; i = i + 1) bth[i] = ath[i];
      for (i = 0; i < 768; i = i + 1)
        {u_mem.mem[T2_AT + 4*i + 3], u_mem.mem[T2_AT + 4*i + 2], u_mem.mem[T2_AT + 4*i + 1],
         u_mem.mem[T2_AT + 4*i]} = {u_mem.mem[T_AT + 4*i + 3], u_mem.mem[T_AT + 4*i + 2],
                                   u_mem.mem[T_AT + 4*i + 1], u_mem.mem[T_AT + 4*i]};
      load_arith(p);
      pq_op = q;
      t0 = u_mem.cycle;
      load_op(X_AT, FULL, R, C, 0, 0, t);
      load_op(Y_AT, ROW, R, C, 0, xw, t);
      for (i = 0; i < R * C; i = i + 1) u_mem.mem[Z_AT + i] = $urandom;
      // q's block -> set 1, async
      cmd_ok(7'h00, 3, (16 << 16) | 1024, t);
      cmd_ok(7'h05, 0, 0, t);
      cmd_ok(7'h10, BASE + T2_AT, 32'h17, t);           // table, async, set 1, coherence
      // p (set 0) beside it, to A in place over X
      set_op(7'h07, FULL, C, 0);
      set_op(7'h08, ROW, C, xw);
      cmd_ok(7'h06, R, (p << 16) | C, t);
      cmd_ok(7'h16, (cb << 16) | 0, 32'h0c, t);          // to A, beside
      // Z -> A[zw], async; q (set 1) beside it, to A in place
      cmd_ok(7'h00, R, (16 << 16) | C, t);
      cmd_ok(7'h05, 0, 0, t);
      cmd_ok(7'h10, BASE + Z_AT, (zw << 16) | 32'h5, t); // async, coherence
      cmd_ok(7'h06, R, (q << 16) | C, t);
      cmd_ok(7'h16, (cb << 16) | 0, 32'h2c, t);          // to A, beside, set 1
      // COPY out the result and Z
      cmd_ok(7'h07, 0, (1 << 16) | cb, t);
      cmd_ok(7'h06, R, (1 << 16) | C, t);
      cmd_ok(7'h05, 0, 0, t);
      cmd_ok(7'h16, BASE + O_AT, 32'd1, t);
      cmd_ok(7'h07, zw, (1 << 16) | cb, t);
      cmd_ok(7'h16, BASE + O_AT + R * C, 32'd1, t);
      t = u_mem.cycle - t0;
      n_bad = 0;
      for (m = 0; m < R; m = m + 1)
        for (c = 0; c < C; c = c + 1) begin
          x = op_val(X_AT, FULL, m, c, 0, C);
          y = op_val(Y_AT, ROW, m, c, 0, C);
          want = ar_out_b(q, ar_out(p, x, y), y);
          if (u_mem.mem[O_AT + m * C + c] !== want) begin
            n_bad = n_bad + 1;
            if (n_bad <= 5) $display("  MISMATCH pipe (%0d, %0d): got %0d want %0d", m, c,
                                     u_mem.mem[O_AT + m * C + c], want);
          end
          if (u_mem.mem[O_AT + R * C + m * C + c] !== u_mem.mem[Z_AT + m * C + c]) begin
            n_bad = n_bad + 1;
            if (n_bad <= 5) $display("  MISMATCH pipe Z (%0d, %0d)", m, c);
          end
        end
      errors = errors + n_bad;
      $display("pipe  ops %0d then %0d R %0d C %0d (async table / A loads beside EW to A): %0d cycles, %0d errors",
               p, q, R, C, t, n_bad);
      ncases = ncases + 1;
    end
  endtask

  // ---------------- EW_RUN in the background beside a GEMM ----------------
  // the GEMM alone (C1), then the same GEMM while an EW_RUN (ARITH, to
  // memory) runs in the background (rs2[6]); SYNC at the end. C2 == C1, the
  // EW output as the model.
  task gemm(input [31:0] c_at);
    integer t;
    begin
      cmd_ok(7'h00, 64, (64 << 16) | 64, t);
      cmd_ok(7'h01, (127 << 16) | (8'h80 << 8) | 3, 32'd1, t);   // act -128..127, zp 3
      cmd_ok(7'h02, 32'h4000_0000, 32'h3a, t);                    // mult 0.5, shift -6
      cmd_ok(7'h03, 0, 0, t);
      cmd_ok(7'h04, 0, 0, t);
      cmd_ok(7'h05, 64, 64, t);
      cmd_ok(7'h10, BASE + GA_AT, 32'd1, t);
      cmd_ok(7'h11, BASE + GB_AT, 32'd1, t);
      cmd_ok(7'h13, BASE + c_at, 32'd7, t);
    end
  endtask

  task run_bg(input integer R, input integer C);
    integer i, m, c, cb, xw, ewb, t, t0, t1, n_bad, n_diff;
    reg [31:0] res;
    reg [7:0] x, y, want;
    begin
      cb  = (C + 15) / 16;
      ewb = 512;                                 // EW operands above the GEMM's A words (256)
      xw  = R * cb;
      for (i = 0; i < 64 * 64; i = i + 1) begin
        u_mem.mem[GA_AT + i] = $urandom;
        u_mem.mem[GB_AT + i] = $urandom;
      end
      for (i = 0; i < 2 * 64 * 64 + 16; i = i + 1) u_mem.mem[GC_AT + i] = i * 37 + 5;
      gemm(GC_AT);                               // alone
      load_op(X_AT, FULL, R, C, 0, ewb, t);
      load_op(Y_AT, ROW, R, C, 0, ewb + xw, t);
      for (i = 0; i < R * C + 16; i = i + 1) u_mem.mem[O_AT + i] = i * 37 + 5;
      t0 = u_mem.cycle;
      set_op(7'h07, FULL, C, ewb);
      set_op(7'h08, ROW, C, ewb + xw);
      cmd_ok(7'h06, R, (ew_mode << 16) | C, t);
      cmd_ok(7'h05, 0, 0, t);
      cmd_ok(7'h16, BASE + O_AT, 32'h45, t);     // background, beside, coherence
      gemm(GC_AT + 32'h8000);                    // beside it
      t1 = u_mem.cycle - t0;
      cmd(7'h17, 0, 0, res, t);                  // SYNC
      if (res !== 32'd0) begin
        errors = errors + 1;
        $display("ERROR: SYNC returned %h", res);
      end
      t = u_mem.cycle - t0;
      n_bad = 0;
      n_diff = 0;
      for (i = 0; i < 64 * 64; i = i + 1) begin
        if (u_mem.mem[GC_AT + 32'h8000 + i] !== u_mem.mem[GC_AT + i]) begin
          n_bad = n_bad + 1;
          if (n_bad <= 5) $display("  MISMATCH bg GEMM byte %0d: got %0d want %0d", i,
                                   u_mem.mem[GC_AT + 32'h8000 + i], u_mem.mem[GC_AT + i]);
        end
        if (u_mem.mem[GC_AT + i] !== u_mem.mem[GC_AT + 1]) n_diff = n_diff + 1;
      end
      for (m = 0; m < R; m = m + 1)
        for (c = 0; c < C; c = c + 1) begin
          x = op_val(X_AT, FULL, m, c, 0, C);
          y = op_val(Y_AT, ROW, m, c, 0, C);
          want = ar_out(ew_mode, x, y);
          if (u_mem.mem[O_AT + m * C + c] !== want) begin
            n_bad = n_bad + 1;
            if (n_bad <= 5) $display("  MISMATCH bg EW (%0d, %0d): got %0d want %0d", m, c,
                                     u_mem.mem[O_AT + m * C + c], want);
          end
        end
      for (i = R * C; i < R * C + 16; i = i + 1)
        if (u_mem.mem[O_AT + i] !== ((i * 37 + 5) & 255)) n_bad = n_bad + 1;
      errors = errors + n_bad;
      $display("bg EW mode %0d R %0d C %0d beside a 64^3 GEMM: GEMM back after %0d, SYNC at %0d cycles (%0d varied C bytes), %0d errors",
               ew_mode, R, C, t1, t, n_diff, n_bad);
      ncases = ncases + 1;
    end
  endtask

  // an EW_RUN to the A buffer in the background, then one to A in the
  // foreground (it waits in S_PREP for EwCore): when the second returns, its
  // output must be in A (the first one's done must not complete it); read
  // back at once by COPY
  task run_ew2(input integer R, input integer C);
    integer i, m, c, cb, xw, ewb, da, db, t, n_bad;
    reg [31:0] res;
    reg [7:0] want;
    begin
      cb  = (C + 15) / 16;
      ewb = 512;
      xw  = R * cb;
      da  = ewb + 2 * xw;
      db  = da + xw;
      load_op(X_AT, FULL, R, C, 0, ewb, t);
      load_op(Y_AT, ROW, R, C, 0, ewb + xw, t);
      set_op(7'h07, FULL, C, ewb);
      set_op(7'h08, ROW, C, ewb + xw);
      cmd_ok(7'h06, R, (ew_mode << 16) | C, t);
      cmd_ok(7'h05, 0, 0, t);
      cmd_ok(7'h16, (cb << 16) | da, 32'h4c, t);   // background, beside, to A
      cmd_ok(7'h16, (cb << 16) | db, 32'h08, t);   // foreground to A: waits for EwCore
      if (dut.ew_busy) begin                       // its own job must be over
        errors = errors + 1;
        $display("ERROR: the 2nd EW_RUN returned while EwCore is busy");
      end
      for (i = 0; i < R * C + 16; i = i + 1) u_mem.mem[O_AT + i] = i * 37 + 5;
      cmd_ok(7'h07, db, (1 << 16) | cb, t);        // COPY it out
      cmd_ok(7'h06, R, (1 << 16) | C, t);
      cmd_ok(7'h05, 0, 0, t);
      cmd_ok(7'h16, BASE + O_AT, 32'd1, t);
      cmd(7'h17, 0, 0, res, t);
      if (res !== 32'd0) begin
        errors = errors + 1;
        $display("ERROR: SYNC returned %h", res);
      end
      n_bad = 0;
      for (m = 0; m < R; m = m + 1)
        for (c = 0; c < C; c = c + 1) begin
          want = ar_out(ew_mode, op_val(X_AT, FULL, m, c, 0, C), op_val(Y_AT, ROW, m, c, 0, C));
          if (u_mem.mem[O_AT + m * C + c] !== want) begin
            n_bad = n_bad + 1;
            if (n_bad <= 5) $display("  MISMATCH 2nd EW (%0d, %0d): got %0d want %0d", m, c,
                                     u_mem.mem[O_AT + m * C + c], want);
          end
        end
      errors = errors + n_bad;
      $display("bg EW to A then fg EW to A mode %0d R %0d C %0d: %0d errors", ew_mode, R, C, n_bad);
      ncases = ncases + 1;
    end
  endtask

  // the same with the EW_RUN to the A buffer in place (its reads and writes
  // share port A while the GEMM streams on port B), read back by COPY
  task run_bg_toa(input integer R, input integer C);
    integer i, m, c, cb, xw, ewb, t, t0, n_bad;
    reg [31:0] res;
    reg [7:0] x, y, want;
    begin
      cb  = (C + 15) / 16;
      ewb = 512;
      xw  = R * cb;
      for (i = 0; i < 64 * 64; i = i + 1) begin
        u_mem.mem[GA_AT + i] = $urandom;
        u_mem.mem[GB_AT + i] = $urandom;
      end
      for (i = 0; i < 2 * 64 * 64 + 16; i = i + 1) u_mem.mem[GC_AT + i] = i * 37 + 5;
      gemm(GC_AT);
      load_op(X_AT, FULL, R, C, 0, ewb, t);
      load_op(Y_AT, ROW, R, C, 0, ewb + xw, t);
      t0 = u_mem.cycle;
      set_op(7'h07, FULL, C, ewb);
      set_op(7'h08, ROW, C, ewb + xw);
      cmd_ok(7'h06, R, (ew_mode << 16) | C, t);
      cmd_ok(7'h16, (cb << 16) | ewb, 32'h4c, t);     // background, beside, to A in place
      gemm(GC_AT + 32'h8000);
      cmd(7'h17, 0, 0, res, t);
      if (res !== 32'd0) begin
        errors = errors + 1;
        $display("ERROR: SYNC returned %h", res);
      end
      t = u_mem.cycle - t0;
      for (i = 0; i < R * C + 16; i = i + 1) u_mem.mem[O_AT + i] = i * 37 + 5;
      cmd_ok(7'h07, ewb, (1 << 16) | cb, t0);
      cmd_ok(7'h06, R, (1 << 16) | C, t0);
      cmd_ok(7'h05, 0, 0, t0);
      cmd_ok(7'h16, BASE + O_AT, 32'd1, t0);
      n_bad = 0;
      for (i = 0; i < 64 * 64; i = i + 1)
        if (u_mem.mem[GC_AT + 32'h8000 + i] !== u_mem.mem[GC_AT + i]) n_bad = n_bad + 1;
      for (m = 0; m < R; m = m + 1)
        for (c = 0; c < C; c = c + 1) begin
          x = op_val(X_AT, FULL, m, c, 0, C);
          y = op_val(Y_AT, ROW, m, c, 0, C);
          want = ar_out(ew_mode, x, y);
          if (u_mem.mem[O_AT + m * C + c] !== want) begin
            n_bad = n_bad + 1;
            if (n_bad <= 5) $display("  MISMATCH bg to-A (%0d, %0d): got %0d want %0d", m, c,
                                     u_mem.mem[O_AT + m * C + c], want);
          end
        end
      errors = errors + n_bad;
      $display("bg EW to A mode %0d R %0d C %0d beside a 64^3 GEMM: SYNC at %0d cycles, %0d errors",
               ew_mode, R, C, t, n_bad);
      ncases = ncases + 1;
    end
  endtask

  // ---------------- RSUM through the thresholds, to the A buffer ----------------
  // (LayerNorm row parameters) the thresholds alone go to table words
  // 512..766 (table load at A word 128); the row's count - 128 lands in byte
  // 0 of A word dst + m (a row operand), bytes 1..15 zero; read back by COPY
  task run_rsum_thr(input integer R, input integer C, input integer x_off);
    integer i, j, m, c, t, n_bad, cb, dst, sum, n, lo, hi, tmp;
    reg [7:0] want;
    begin
      cb  = (C + 15) / 16;
      dst = R * cb + 2;
      lo  = -128 * C;
      hi  = 127 * C;
      load_op(X_AT + x_off, FULL, R, C, 0, 0, t_x);
      // thresholds: sorted values of the sum range, some repeated, ends out of reach
      for (j = 0; j < 255; j = j + 1) ath[j] = lo / 8 + ($urandom % ((hi - lo) / 4 + 1));
      for (j = 0; j < 255; j = j + 1)
        for (i = 0; i < 254 - j; i = i + 1)
          if (ath[i] > ath[i+1]) begin tmp = ath[i]; ath[i] = ath[i+1]; ath[i+1] = tmp; end
      ath[0] = 32'h8000_0000;
      ath[60] = ath[59];
      for (j = 252; j < 255; j = j + 1) ath[j] = 32'h7fff_ffff;
      for (i = 0; i < 256; i = i + 1) begin
        tmp = (i < 255) ? ath[i] : 0;
        {u_mem.mem[T_AT + 4*i + 3], u_mem.mem[T_AT + 4*i + 2], u_mem.mem[T_AT + 4*i + 1],
         u_mem.mem[T_AT + 4*i]} = tmp;
      end
      cmd_ok(7'h00, 1, (16 << 16) | 1020, t);
      cmd_ok(7'h05, 0, 0, t);
      cmd_ok(7'h10, BASE + T_AT, (128 << 16) | 32'd3, t_tab);   // table from word 512
      // RSUM with thresholds -> A[dst + m]
      cmd_ok(7'h07, 0, (1 << 16) | cb, t);
      cmd_ok(7'h06, R, (2 << 16) | C, t);
      cmd_ok(7'h16, (1 << 16) | dst, 32'h18, t_run);             // to A, thresholds
      // COPY the R words out: rows of 16 bytes
      for (i = 0; i < R * 16 + 16; i = i + 1) u_mem.mem[O_AT + i] = i * 37 + 5;
      cmd_ok(7'h07, dst, (1 << 16) | 1, t);
      cmd_ok(7'h06, R, (1 << 16) | 16, t);
      cmd_ok(7'h05, 0, 0, t);
      cmd_ok(7'h16, BASE + O_AT, 32'd1, t);
      n_bad = 0;
      for (m = 0; m < R; m = m + 1) begin
        sum = 0;
        for (c = 0; c < C; c = c + 1) sum = sum + $signed(u_mem.mem[X_AT + x_off + m * C + c]);
        n = 0;
        for (j = 0; j < 255; j = j + 1) if (ath[j] <= sum) n = n + 1;
        want = n - 128;
        for (i = 0; i < 16; i = i + 1)
          if (u_mem.mem[O_AT + 16 * m + i] !== (i == 0 ? want : 8'd0)) begin
            n_bad = n_bad + 1;
            if (n_bad <= 5) $display("  MISMATCH rsum-thr row %0d byte %0d: got %0d want %0d (sum %0d)",
                                     m, i, u_mem.mem[O_AT + 16 * m + i], i == 0 ? want : 0, sum);
          end
      end
      for (i = R * 16; i < R * 16 + 16; i = i + 1)
        if (u_mem.mem[O_AT + i] !== ((i * 37 + 5) & 255)) n_bad = n_bad + 1;
      errors = errors + n_bad;
      $display("rsum-thr R %0d C %0d: EW_RUN to A %0d cycles, %0d errors", R, C, t_run, n_bad);
      ncases = ncases + 1;
    end
  endtask


  // ---------------- fused row sums: EW_RUN to A rs2[9], then RSUM rs2[10] ----------------
  // pass 1: f(x, y) -> A[dst] (row step rs), its row sums to the EW core's
  // row-sum RAM; pass 2: RSUM through new thresholds from that RAM (no A
  // reads) -> A[dst2]; COPY out; reference: the sums of the pass-1 bytes
  reg signed [31:0] fr_sum [0:1023];
  task run_frs(input integer R, input integer C, input integer my, input integer pad);
    integer i, j, m, c, cb, xw, yw, rs, dst, dst2, t, t1, t2, n_bad, lo, hi, tmp, n;
    reg [7:0] x, y, want;
    begin
      cb   = (C + 15) / 16;
      xw   = R * cb;
      yw   = op_words(my, R, C);
      rs   = cb + pad;
      dst  = xw + yw + 3;
      dst2 = dst + R * rs + 1;
      load_op(X_AT, FULL, R, C, 0, 0, t);
      load_op(Y_AT, my, R, C, 0, xw, t);
      set_op(7'h07, FULL, C, 0);
      set_op(7'h08, my, C, xw);
      cmd_ok(7'h06, R, (ew_mode << 16) | C, t);
      cmd_ok(7'h16, (rs << 16) | dst, 32'h208, t1);         // to A, row sums
      for (m = 0; m < R; m = m + 1) begin
        fr_sum[m] = 0;
        for (c = 0; c < C; c = c + 1) begin
          x = op_val(X_AT, FULL, m, c, 0, C);
          y = op_val(Y_AT, my, m, c, 0, C);
          fr_sum[m] = fr_sum[m] + $signed(ar_out(ew_mode, x, y));
        end
      end
      // new thresholds at table word 512 (the ARITH ones are gone after this)
      lo = -128 * C;
      hi = 127 * C;
      for (j = 0; j < 255; j = j + 1) ath[j] = lo / 8 + ($urandom % ((hi - lo) / 4 + 1));
      for (j = 0; j < 255; j = j + 1)
        for (i = 0; i < 254 - j; i = i + 1)
          if (ath[i] > ath[i+1]) begin tmp = ath[i]; ath[i] = ath[i+1]; ath[i+1] = tmp; end
      ath[0] = 32'h8000_0000;
      ath[60] = ath[59];
      for (j = 252; j < 255; j = j + 1) ath[j] = 32'h7fff_ffff;
      for (m = 0; m < R; m = m + 3) ath[100 + (m % 100)] = fr_sum[m];   // ties: t == sum counts
      for (j = 0; j < 255; j = j + 1)
        for (i = 0; i < 254 - j; i = i + 1)
          if ($signed(ath[i]) > $signed(ath[i+1])) begin tmp = ath[i]; ath[i] = ath[i+1]; ath[i+1] = tmp; end
      for (i = 0; i < 256; i = i + 1) begin
        tmp = (i < 255) ? ath[i] : 0;
        {u_mem.mem[T_AT + 4*i + 3], u_mem.mem[T_AT + 4*i + 2], u_mem.mem[T_AT + 4*i + 1],
         u_mem.mem[T_AT + 4*i]} = tmp;
      end
      cmd_ok(7'h00, 1, (16 << 16) | 1020, t);
      cmd_ok(7'h05, 0, 0, t);
      cmd_ok(7'h10, BASE + T_AT, (128 << 16) | 32'd3, t_tab);
      // RSUM from the row-sum RAM (the X operand points at garbage: unread)
      cmd_ok(7'h07, 4000, (1 << 16) | cb, t);
      cmd_ok(7'h06, R, (2 << 16) | C, t);
      cmd_ok(7'h16, (1 << 16) | dst2, 32'h418, t2);
      for (i = 0; i < R * 16 + 16; i = i + 1) u_mem.mem[O_AT + i] = i * 37 + 5;
      cmd_ok(7'h07, dst2, (1 << 16) | 1, t);
      cmd_ok(7'h06, R, (1 << 16) | 16, t);
      cmd_ok(7'h05, 0, 0, t);
      cmd_ok(7'h16, BASE + O_AT, 32'd1, t);
      n_bad = 0;
      for (m = 0; m < R; m = m + 1) begin
        n = 0;
        for (j = 0; j < 255; j = j + 1) if ($signed(ath[j]) <= fr_sum[m]) n = n + 1;
        want = n - 128;
        for (i = 0; i < 16; i = i + 1)
          if (u_mem.mem[O_AT + 16 * m + i] !== (i == 0 ? want : 8'd0)) begin
            n_bad = n_bad + 1;
            if (n_bad <= 5) $display("  MISMATCH frs row %0d byte %0d: got %0d want %0d (sum %0d)",
                                     m, i, u_mem.mem[O_AT + 16 * m + i], i == 0 ? want : 0, fr_sum[m]);
          end
      end
      for (i = R * 16; i < R * 16 + 16; i = i + 1)
        if (u_mem.mem[O_AT + i] !== ((i * 37 + 5) & 255)) n_bad = n_bad + 1;
      errors = errors + n_bad;
      $display("fused rsum mode %0d R %0d C %0d y %0d row step %0d: to A %0d, RSUM from RAM %0d cycles, %0d errors",
               ew_mode, R, C, my, rs, t1, t2, n_bad);
      ncases = ncases + 1;
    end
  endtask

  // ---------------- softmax: STAT then OUT ----------------
  reg [31:0] sm_exp [0:255];
  reg [31:0] sm_acc [0:255];

  task load_sm_tables(input integer kvalid);
    integer k, s;
    begin
      s = 77;
      for (k = 0; k < 256; k = k + 1) begin
        sm_exp[k] = (k <= kvalid) ? ($urandom(s) & 32'h7fffffff) : 32'd0;
        sm_acc[k] = (k <= kvalid) ? ($urandom(s) & 32'h0007ffff) : 32'd0;
        {u_mem.mem[T_AT + 4*k + 3], u_mem.mem[T_AT + 4*k + 2], u_mem.mem[T_AT + 4*k + 1],
         u_mem.mem[T_AT + 4*k]} = sm_exp[k];
        {u_mem.mem[T_AT + 1024 + 4*k + 3], u_mem.mem[T_AT + 1024 + 4*k + 2],
         u_mem.mem[T_AT + 1024 + 4*k + 1], u_mem.mem[T_AT + 1024 + 4*k]} = sm_acc[k];
      end
      cmd_ok(7'h00, 2, (16 << 16) | 1024, t_tab);
      cmd_ok(7'h05, 0, 0, t_tab);
      cmd_ok(7'h10, BASE + T_AT, 32'd3, t_tab);
    end
  endtask

  // GetReciprocal(sum, 12) and 35 - clz(sum): the NPU_SmRecip steps (the
  // same steps as vectors/gen_recip_vectors.cc, checked against TFLM)
  function signed [31:0] t_srdhm(input signed [31:0] a, input signed [31:0] b);
    reg signed [63:0] p;
    begin
      p = a * b;
      p = p + 64'sd1073741824;
      t_srdhm = (a == 32'sh80000000 && b == 32'sh80000000) ? 32'sh7fffffff : p[62:31];
    end
  endfunction
  function signed [31:0] t_satshl(input signed [31:0] x, input integer e);
    reg signed [31:0] th;
    begin
      th = (32'sd1 <<< (31 - e)) - 1;
      t_satshl = (x > th) ? 32'sh7fffffff : (x < -th) ? 32'sh80000000 : (x <<< e);
    end
  endfunction
  task recip_model(input [31:0] sum, output [31:0] scale, output integer sh);
    integer c, it;
    reg [31:0] nrm;
    reg signed [31:0] hd, xx, q;
    begin
      c = 0;
      while (c < 32 && !sum[31 - c]) c = c + 1;
      sh  = 35 - c;
      nrm = sum << c;
      hd  = {1'b0, nrm[31:1]};
      xx  = 32'sd1515870810 + t_srdhm(hd, -32'sd1010580540);
      for (it = 0; it < 3; it = it + 1) begin
        q  = 32'sd536870912 - t_srdhm(hd, xx);
        xx = xx + t_satshl(t_srdhm(xx, q), 2);
      end
      scale = t_satshl(xx, 1);
    end
  endtask


  // ---------------- a RUN in the background (rs2[9]) ----------------
  // a 64 x 64 x 64 GEMM with zero points in 4 N tiles of 16, drain behind,
  // tiles 0..2 computing in the background (the last one waits, rs2[7]);
  // beside tile 0: an async LOAD_A of R x C rows to A word 4096 (rs2[5]
  // other words, R bank 1) and, once it is in, a COPY in the background to
  // memory. C == the same GEMM as one plain RUN; the copy == X.
  task gemm_zp_setup;
    integer t;
    begin
      cmd_ok(7'h01, (127 << 16) | (8'h80 << 8) | 3, 32'd3, t);   // uniform, zero points
      cmd_ok(7'h02, 32'h4000_0000, 32'h3a, t);
      cmd_ok(7'h03, 5, 10'h3f9, t);                               // oa 5, ob -7
      cmd_ok(7'h04, 64 * 5 * (-7), 0, t);
    end
  endtask

  task run_rbg(input integer R, input integer C);
    integer i, m, c, cb, t, g, n_bad, saw;
    reg [31:0] res, rs2;
    begin
      cb = (C + 15) / 16;
      for (i = 0; i < 64 * 64; i = i + 1) begin
        u_mem.mem[GA_AT + i] = $urandom;
        u_mem.mem[GB_AT + i] = $urandom;
      end
      for (i = 0; i < R * C; i = i + 1) u_mem.mem[X_AT + i] = $urandom;
      for (i = 0; i < 2 * 64 * 64 + 16; i = i + 1) u_mem.mem[GC_AT + i] = i * 37 + 5;
      for (i = 0; i < R * C + 16; i = i + 1) u_mem.mem[O_AT + i] = i * 37 + 5;
      // alone: one plain RUN
      gemm_zp_setup;
      cmd_ok(7'h00, 64, (64 << 16) | 64, t);
      cmd_ok(7'h05, 64, 64, t);
      cmd_ok(7'h10, BASE + GA_AT, 32'd1, t);
      cmd_ok(7'h11, BASE + GB_AT, 32'd1, t);
      cmd_ok(7'h13, BASE + GC_AT, 32'd7, t);
      // tiles
      saw = 0;
      cmd_ok(7'h00, 64, (16 << 16) | 64, t);
      cmd_ok(7'h05, 64, 64, t);
      cmd_ok(7'h10, BASE + GA_AT, 32'd1, t);                      // R bank 0
      cmd_ok(7'h11, BASE + GB_AT, 32'd1, t);                      // tile 0: bank 0, CT slot 0
      for (g = 0; g < 4; g = g + 1) begin
        cmd_ok(7'h00, 64, (16 << 16) | 64, t);
        cmd_ok(7'h05, 64, 64, t);
        if (g < 3)
          cmd_ok(7'h11, BASE + GB_AT + (g + 1) * 16 * 64,
                 32'd5 | (((g + 1) % 2) << 3) | ((((g + 1) >> 1) & 1) << 4), t);
        rs2 = 32'd7 | ((g % 2) << 3) | (1 << 4) | ((g % 2) << 5) | (((g >> 1) & 1) << 6) |
              (g == 3 ? (1 << 7) : (1 << 9));
        cmd_ok(7'h13, BASE + GC_AT + 32'h8000 + g * 16, rs2, t);
        cmd(7'h18, 0, 0, res, t);
        if (res[3]) saw = saw + 1;
        if (g == 0) begin
          // beside the compute: rows to A word 4096 (other words, R bank 1)
          cmd_ok(7'h00, R, (16 << 16) | C, t);
          cmd_ok(7'h05, 0, 0, t);
          cmd_ok(7'h10, BASE + X_AT, (4096 << 16) | 32'h2d, t);     // async, R bank 1, other words
          res = 1;
          while (res[0]) cmd(7'h18, 0, 0, res, t);
          cmd_ok(7'h07, 4096, (1 << 16) | cb, t);
          cmd_ok(7'h06, R, (1 << 16) | C, t);                      // COPY
          cmd_ok(7'h05, 0, 0, t);
          cmd_ok(7'h16, BASE + O_AT, 32'h45, t);                   // background, beside
        end
      end
      cmd(7'h17, 0, 0, res, t);
      if (res !== 32'd0) begin
        errors = errors + 1;
        $display("ERROR: SYNC returned %h", res);
      end
      n_bad = 0;
      for (m = 0; m < 64; m = m + 1)
        for (c = 0; c < 64; c = c + 1)
          if (u_mem.mem[GC_AT + 32'h8000 + m * 64 + c] !== u_mem.mem[GC_AT + m * 64 + c]) begin
            n_bad = n_bad + 1;
            if (n_bad <= 5) $display("  MISMATCH bg RUN C[%0d][%0d]: got %0d want %0d", m, c,
                                     u_mem.mem[GC_AT + 32'h8000 + m * 64 + c], u_mem.mem[GC_AT + m * 64 + c]);
          end
      for (i = 0; i < R * C; i = i + 1)
        if (u_mem.mem[O_AT + i] !== u_mem.mem[X_AT + i]) begin
          n_bad = n_bad + 1;
          if (n_bad <= 5) $display("  MISMATCH bg RUN copy byte %0d", i);
        end
      if (saw < 2) begin
        n_bad = n_bad + 1;
        $display("  ERROR: RUN not seen in the background (%0d)", saw);
      end
      errors = errors + n_bad;
      $display("bg RUN 64^3 in 4 tiles, LOAD_A beside + COPY R %0d C %0d: STATUS saw it %0d times, %0d errors",
               R, C, saw, n_bad);
      ncases = ncases + 1;
    end
  endtask


  // ---------------- attention on chip ----------------
  // QK: C rows to A (RUN rs2[10]) == the same RUN to memory; a COPY to A
  // with row terms (EW_RUN rs2[7], R bank 0, ob of the next GEMM); AV with
  // its A at that copy (RUN rs2[28:16]) == LOAD_A of the same bytes from
  // memory. Zero points on both GEMMs; K of AV (= N of QK) not a multiple
  // of 16 (the A rows' padding columns hold QK's padding outputs).
  integer att_bg = 0;                           // run_att: the COPY with row terms in the
                                                //   background, a SET_EWSHAPE beside it
  task run_att(input integer M, input integer N, input integer K, input integer N2);
    integer i, m, c, t, nb, n_bad;
    reg [31:0] res;
    begin
      nb = (N + 15) / 16;
      for (i = 0; i < M * K; i = i + 1) u_mem.mem[GA_AT + i] = $urandom;
      for (i = 0; i < N * K; i = i + 1) u_mem.mem[GB_AT + i] = $urandom;
      for (i = 0; i < N * N2; i = i + 1) u_mem.mem[GB_AT + 32'h4000 + i] = $urandom;
      for (i = 0; i < 32'h10000; i = i + 1) u_mem.mem[GC_AT + i] = i * 37 + 5;
      // QK, zero points 5 / -7
      cmd_ok(7'h01, (127 << 16) | (8'h80 << 8) | 3, 32'd3, t);
      cmd_ok(7'h02, 32'h4000_0000, 32'h3a, t);
      cmd_ok(7'h03, 5, 10'h3f9, t);
      cmd_ok(7'h04, K * 5 * (-7), 0, t);
      cmd_ok(7'h00, M, (N << 16) | K, t);
      cmd_ok(7'h05, K, N, t);
      cmd_ok(7'h10, BASE + GA_AT, 32'd1 | (1 << 3), t);          // R bank 1
      cmd_ok(7'h11, BASE + GB_AT, 32'd1, t);
      cmd_ok(7'h13, BASE + GC_AT, 32'd7 | (1 << 8), t);          // to memory
      cmd_ok(7'h13, (nb << 16) | 2048, 32'd6 | (1 << 8) | (1 << 10), t);   // to A word 2048
      // read the A rows back: COPY to memory
      cmd_ok(7'h07, 2048, (1 << 16) | nb, t);
      cmd_ok(7'h06, M, (1 << 16) | N, t);
      cmd_ok(7'h05, 0, 0, t);
      cmd_ok(7'h16, BASE + GC_AT + 32'h4000, 32'd1, t);
      n_bad = 0;
      for (m = 0; m < M; m = m + 1)
        for (c = 0; c < N; c = c + 1)
          if (u_mem.mem[GC_AT + 32'h4000 + m * N + c] !== u_mem.mem[GC_AT + m * N + c]) begin
            n_bad = n_bad + 1;
            if (n_bad <= 5) $display("  MISMATCH att QK to A [%0d][%0d]: got %0d want %0d", m, c,
                                     u_mem.mem[GC_AT + 32'h4000 + m * N + c], u_mem.mem[GC_AT + m * N + c]);
          end
      // AV's zero points (-3 / 9) first: the row terms use ob
      cmd_ok(7'h03, 10'h3fd, 9, t);
      cmd_ok(7'h04, N * (-3) * 9, 0, t);
      // COPY the scores to A word 4096 with row terms to R bank 0
      cmd_ok(7'h07, 2048, (1 << 16) | nb, t);
      cmd_ok(7'h06, M, (1 << 16) | N, t);
      if (att_bg) begin
        cmd_ok(7'h16, (nb << 16) | 4096, 32'hc8, t);            // the same, in the background
        cmd_ok(7'h06, 1, (1 << 16) | 16, t);                    // C = 16 while it runs
      end
      else
        cmd_ok(7'h16, (nb << 16) | 4096, 32'h88, t);            // to A, row terms, bank 0
      // AV from A word 4096
      cmd_ok(7'h00, M, (N2 << 16) | N, t);
      cmd_ok(7'h05, N2, N2, t);
      cmd_ok(7'h11, BASE + GB_AT + 32'h4000, 32'd3, t);          // K x N
      cmd_ok(7'h13, BASE + GC_AT + 32'hc000, 32'd7 | (4096 << 16), t);
      // reference: the same bytes through memory and LOAD_A
      cmd_ok(7'h07, 4096, (1 << 16) | nb, t);
      cmd_ok(7'h06, M, (1 << 16) | N, t);
      cmd_ok(7'h05, 0, 0, t);
      cmd_ok(7'h16, BASE + GC_AT + 32'h8000, 32'd1, t);
      cmd_ok(7'h00, M, (N2 << 16) | N, t);
      cmd_ok(7'h05, N, N2, t);
      cmd_ok(7'h10, BASE + GC_AT + 32'h8000, 32'd1, t);          // R bank 0, word 0
      cmd_ok(7'h05, N2, N2, t);                                   // B rows N2 apart
      cmd_ok(7'h11, BASE + GB_AT + 32'h4000, 32'd3, t);
      cmd_ok(7'h13, BASE + GC_AT + 32'he000, 32'd7, t);
      for (m = 0; m < M; m = m + 1)
        for (c = 0; c < N2; c = c + 1)
          if (u_mem.mem[GC_AT + 32'hc000 + m * N2 + c] !== u_mem.mem[GC_AT + 32'he000 + m * N2 + c]) begin
            n_bad = n_bad + 1;
            if (n_bad <= 5) $display("  MISMATCH att AV [%0d][%0d]: got %0d want %0d", m, c,
                                     u_mem.mem[GC_AT + 32'hc000 + m * N2 + c], u_mem.mem[GC_AT + 32'he000 + m * N2 + c]);
          end
      errors = errors + n_bad;
      $display("att   QK %0dx%0dx%0d to A, row terms, AV x%0d from A base: %0d errors", M, N, K, N2, n_bad);
      ncases = ncases + 1;
    end
  endtask

  // hw = 1: OUT takes the row parameters from STAT's reciprocal (SET_EWY
  // rs2[17]); hw = 0: random parameters loaded as the Y operand
  task run_softmax(input integer R, input integer C, input integer x_off, input integer hw);
    integer i, m, c, t, t_st, t_p, t_out, n_bad, cb, sh, k;
    reg signed [7:0]  mx, x;
    reg signed [31:0] sum, got;
    reg [31:0] scale, dq, mask;
    reg [63:0] prod, hm;
    reg [7:0]  want;
    integer u;
    begin
      cb = (C + 15) / 16;
      load_op(X_AT + x_off, FULL, R, C, 0, 0, t_x);
      for (i = 0; i < R * 8 + 16; i = i + 1) u_mem.mem[S_AT + i] = i * 37 + 5;
      cmd_ok(7'h07, 0, (1 << 16) | cb, t);
      cmd_ok(7'h06, R, (3 << 16) | C, t);
      cmd_ok(7'h05, 0, 0, t);
      cmd_ok(7'h16, BASE + S_AT, 32'd1, t_st);
      n_bad = 0;
      // STAT check, and the per-row parameters {scale, shift, mx} (as the CPU would)
      for (m = 0; m < R; m = m + 1) begin
        mx = -128;
        for (c = 0; c < C; c = c + 1) begin
          x = u_mem.mem[X_AT + x_off + m * C + c];
          if (x > mx) mx = x;
        end
        sum = 0;
        for (c = 0; c < C; c = c + 1) begin
          x = u_mem.mem[X_AT + x_off + m * C + c];
          sum = sum + sm_acc[(mx - x) & 255];
        end
        got = {u_mem.mem[S_AT + 8*m + 3], u_mem.mem[S_AT + 8*m + 2], u_mem.mem[S_AT + 8*m + 1], u_mem.mem[S_AT + 8*m]};
        if (got !== sum || u_mem.mem[S_AT + 8*m + 4] !== mx) begin
          n_bad = n_bad + 1;
          if (n_bad <= 5) $display("  MISMATCH stat row %0d: sum %0d / %0d, max %0d / %0d", m, got, sum,
                                   $signed(u_mem.mem[S_AT + 8*m + 4]), mx);
        end
        if (hw) begin
          recip_model(sum, scale, sh);
        end
        else begin
          scale = ($urandom & 32'h7fffffff) | 32'h40000000;
          sh = (m % 5 == 0) ? (m % 7) : 23 + (m % 9);
        end
        {u_mem.mem[Y_AT + 8*m + 3], u_mem.mem[Y_AT + 8*m + 2], u_mem.mem[Y_AT + 8*m + 1], u_mem.mem[Y_AT + 8*m]} = scale;
        u_mem.mem[Y_AT + 8*m + 4] = sh;
        u_mem.mem[Y_AT + 8*m + 5] = mx;
        u_mem.mem[Y_AT + 8*m + 6] = 0;
        u_mem.mem[Y_AT + 8*m + 7] = 0;
      end
      for (i = R * 8; i < R * 8 + 16; i = i + 1)
        if (u_mem.mem[S_AT + i] !== ((i * 37 + 5) & 255)) n_bad = n_bad + 1;
      // OUT
      if (hw) begin
        t_p = 0;
        cmd_ok(7'h08, 0, 32'd1 << 17, t);
      end
      else begin
        cmd_ok(7'h00, R, (16 << 16) | 8, t);
        cmd_ok(7'h05, 0, 0, t);
        cmd_ok(7'h10, BASE + Y_AT, ((R * cb) << 16) | 32'd1, t_p);
        cmd_ok(7'h08, R * cb, 32'd1, t);
      end
      cmd_ok(7'h06, R, (4 << 16) | C, t);
      cmd_ok(7'h05, 0, 0, t);
      for (i = 0; i < R * C + 16; i = i + 1) u_mem.mem[O_AT + i] = i * 37 + 5;
      cmd_ok(7'h16, BASE + O_AT, 32'd1, t_out);
      for (m = 0; m < R; m = m + 1) begin
        scale = {u_mem.mem[Y_AT + 8*m + 3], u_mem.mem[Y_AT + 8*m + 2], u_mem.mem[Y_AT + 8*m + 1], u_mem.mem[Y_AT + 8*m]};
        sh = u_mem.mem[Y_AT + 8*m + 4];
        mx = u_mem.mem[Y_AT + 8*m + 5];
        mask = (32'd1 << sh) - 1;
        for (c = 0; c < C; c = c + 1) begin
          x = u_mem.mem[X_AT + x_off + m * C + c];
          k = (mx - x) & 255;
          prod = {32'd0, scale} * {32'd0, sm_exp[k]};
          hm = (prod + 64'd1073741824) >> 31;
          dq = (hm[31:0] >> sh) + (((hm[31:0] & mask) > (mask >> 1)) ? 1 : 0);
          u = dq - 128;
          want = (u > 127) ? 8'd127 : u;
          if (u_mem.mem[O_AT + m * C + c] !== want) begin
            n_bad = n_bad + 1;
            if (n_bad <= 5) $display("  MISMATCH softmax out[%0d][%0d]: got %0d want %0d", m, c,
                                     $signed(u_mem.mem[O_AT + m * C + c]), $signed(want));
          end
        end
      end
      for (i = R * C; i < R * C + 16; i = i + 1)
        if (u_mem.mem[O_AT + i] !== ((i * 37 + 5) & 255)) n_bad = n_bad + 1;
      errors = errors + n_bad;
      $display("smax%s R %0d C %0d: LOAD %0d, STAT %0d, LOAD params %0d, OUT %0d cycles, %0d errors",
               hw ? "+r" : "  ", R, C, t_x, t_st, t_p, t_out, n_bad);
    end
  endtask

  reg [31:0] res;
  initial begin
    repeat (3) @(negedge clk);
    rst_n = 1;

    if ($test$plusargs("rbg_only")) begin     // quick: the background RUN alone
      run_att(40, 40, 64, 32);
      run_att(125, 125, 64, 64);
      att_bg = 1;
      run_att(125, 125, 64, 64);
      run_att(41, 41, 64, 32);
      att_bg = 0;
      run_rbg(40, 125);
      run_rbg(7, 19);
      load_arith(5);
      run_ew2(60, 125);
      run_ew2(7, 19);
      $display("tb_npu_ew rbg_only: errors %0d -> %s", errors, errors == 0 ? "PASS" : "FAIL");
      $finish;
    end

    // a refused EW shape
    cmd(7'h06, 0, 16, res, t_set);
    if (res !== ERR) begin errors = errors + 1; $display("ERROR: EW shape 0 accepted"); end
    cmd(7'h16, BASE + O_AT, 0, res, t_set);
    if (res !== ERR) begin errors = errors + 1; $display("ERROR: EW_RUN after a bad shape: %h", res); end
    // mode 0 (the LUT mode, removed) is refused
    cmd(7'h06, 1, 16, res, t_set);
    if (res !== ERR) begin errors = errors + 1; $display("ERROR: EW mode 0 accepted"); end
    cmd(7'h16, BASE + O_AT, 0, res, t_set);
    if (res !== ERR) begin errors = errors + 1; $display("ERROR: EW_RUN in mode 0: %h", res); end
    // row terms to R bank 1 hold R <= 512 rows
    cmd(7'h06, 513, (1 << 16) | 16, res, t_set);
    cmd(7'h16, (1 << 16) | 4096, 32'h188, res, t_set);
    if (res !== ERR) begin errors = errors + 1; $display("ERROR: EW row terms of 513 rows to R bank 1: %h", res); end

    // operand addressing (ARITH ADD, then MUL)
    load_arith(5);
    //       R    C    x     y     x_off y_off o_off ldx ldo
    run_case(125, 512, FULL, FULL, 0,    0,    0,    0,   0);     // residual ADD
    // an illegal output range: NPU_BUS, then the same job runs
    cmd(7'h16, 32'h5000_0000, 0, res, t_set);
    if (res !== 32'hffff_fffe) begin errors = errors + 1; $display("ERROR: EW_RUN to an illegal out: %h", res); end
    run_case(125, 512, FULL, ROW,  3,    1,    5,    0,   0);     // x - mean
    run_case(125, 512, ROW,  COL,  0,    2,    0,    0,   0);     // rsqrt * gamma
    run_case(125, 512, COL,  FULL, 7,    0,    3,    0,   0);     // beta - x
    run_case(60,  125, FULL, COL,  1,    3,    2,    0,   0);     // + attention mask
    u_mem.stall_pct = 30;
    run_case(60,  125, FULL, SCAL, 0,    5,    1,    0,   0);     // * scalar
    run_case(1,   125, SCAL, COL,  2,    0,    0,    0,   0);     // scalar - mask
    run_case(37,  19,  SCAL, FULL, 0,    9,    6,    0,   0);
    load_arith(6);
    run_case(33,  100, FULL, ROW,  5,    0,    0,    130, 120);   // strided source and output
    run_case(9,   16,  FULL, FULL, 1,    1,    1,    0,   0);
    run_case(1,   1,   SCAL, SCAL, 0,    0,    3,    0,   0);
    u_mem.stall_pct = 0;
    run_case(1000, 125, FULL, SCAL, 0,   0,    0,    0,   0);     // attention size

    // ARITH
    u_mem.stall_pct = 10;
    load_arith(5);
    run_case(125, 512, FULL, FULL, 0,    0,    0,    0,   0);
    run_case(125, 512, FULL, ROW,  3,    1,    5,    0,   0);
    run_case(37,  19,  SCAL, FULL, 0,    9,    6,    0,   0);
    load_arith(6);
    run_case(125, 512, ROW,  COL,  0,    2,    0,    0,   0);
    run_case(60,  125, FULL, SCAL, 0,    5,    1,    0,   0);
    run_case(33,  100, FULL, ROW,  5,    0,    0,    130, 120);
    load_arith(7);
    run_case(125, 512, FULL, ROW,  1,    2,    3,    0,   0);
    run_case(1,   1,   SCAL, SCAL, 0,    0,    3,    0,   0);
    run_case(9,   16,  FULL, FULL, 1,    1,    1,    0,   0);
    load_arith(5);
    u_mem.stall_pct = 0;
    run_chunked(125, 512, 125, 0);            // one chunk (as now)
    run_chunked(125, 512, 32, 0);             // 4 chunks, synchronous
    run_chunked(125, 512, 32, 1);             // 4 chunks, async loads
    run_chunked(125, 512, 16, 1);             // 8 chunks
    u_mem.stall_pct = 20;
    run_chunked(37, 100, 10, 1);
    run_chunked(5, 19, 1, 1);
    // output to the A buffer, chained passes
    load_arith(6);
    run_toa(63, 512, ROW,  1, 0);             // LayerNorm chunk, in place
    run_toa(63, 512, FULL, 0, 0);
    run_toa(13, 100, FULL, 0, 3);             // padded columns, wider row step
    run_toa(7, 19, COL,  1, 0);
    u_mem.stall_pct = 0;
    load_arith(5);
    run_toa(1, 2048, FULL, 1, 0);

    // COPY / RSUM / STAT + OUT
    u_mem.stall_pct = 20;
    run_transpose(125, 8, 64, 1, 0, 0);       // [1,125,8,64] -> [1,8,125,64]
    run_transpose(8, 125, 64, 0, 3, 5);       // [1,8,125,64] -> [1,125,8,64]
    run_transpose(6, 5, 21, 1, 1, 2);         // odd sizes
    run_transpose(5, 7, 33, 0, 2, 1);
    run_transpose(1, 31, 2048, 1, 0, 3);      // RESHAPE-like: one wide row per b
    run_rsum(125, 512, 0);
    run_rsum(13, 37, 3);
    run_rsum(1, 2048, 1);
    load_arith(6);
    run_bg(125, 512);                        // EW in the background beside a GEMM
    u_mem.stall_pct = 0;
    load_arith(5);
    run_bg(60, 125);
    run_bg_toa(125, 125);                    // the attention tail's chain step
    run_ew2(60, 125);                        // a foreground EW behind a background one
    run_ew2(7, 19);
    run_rbg(40, 125);                        // the attention tail beside FC(V)
    run_att(125, 125, 64, 64);               // attention on chip (one head)
    run_att(40, 40, 64, 32);                 // row terms past the row's end (C = 40, 41)
    run_att(41, 41, 64, 32);
    att_bg = 1;
    run_att(125, 125, 64, 64);               // a SET_EWSHAPE beside the row terms
    run_att(41, 41, 64, 32);
    att_bg = 0;
    u_mem.stall_pct = 20;
    run_pipe(42, 512, 5, 6);                 // LayerNorm-like chunk
    run_pipe(7, 19, 7, 5);
    run_rsum_thr(63, 512, 0);                // LayerNorm chunk
    run_rsum_thr(13, 37, 3);
    u_mem.stall_pct = 0;
    run_rsum_thr(1, 2048, 1);
    u_mem.stall_pct = 20;
    load_arith(5); run_frs(63, 512, FULL, 0);  // LayerNorm: residual ADD, MEAN
    load_arith(7); run_frs(63, 512, ROW, 0);   //   SQD, MEAN
    load_arith(5); run_frs(5, 77, FULL, 2);    // ragged row, padded row step
    load_arith(6); run_frs(1, 2048, ROW, 0);
    u_mem.stall_pct = 0;
    load_arith(5); run_frs(125, 64, FULL, 0);
    load_sm_tables(200);
    run_softmax(40, 125, 0, 0);
    run_softmax(9, 37, 3, 0);
    run_softmax(40, 125, 0, 1);
    run_softmax(9, 37, 3, 1);
    u_mem.stall_pct = 0;
    run_softmax(1000, 125, 0, 1);             // attention size
    u_mem.stall_pct = 20;
    load_sm_tables(255);
    run_softmax(3, 300, 1, 0);
    run_softmax(3, 300, 1, 1);
    run_softmax(1, 1, 2, 1);

    $display("tb_npu_ew: %0d cases, table LOAD_A %0d cycles, coherence requests %0d, model errors %0d, errors %0d -> %s",
             ncases, t_tab, coh_reqs, u_mem.errors, errors,
             (errors == 0 && u_mem.errors == 0) ? "PASS" : "FAIL");
    $finish;
  end
endmodule
