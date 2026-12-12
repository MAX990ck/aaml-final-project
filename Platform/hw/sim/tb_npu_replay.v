`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// tb_npu_replay: replays an NPU command trace of the host model
// (hw/sim/host_npu: NPU_TRACE=<file> NPU_TRACE_<kind>=<n>) on the NPU RTL,
// back to back (no CPU time between commands), and reports where the time
// goes: per command kind the cycles the CPU would wait for it (issue to
// done), the NPU performance counters, and the total. Timing only: the
// memory holds whatever (host pointers are mapped into it), results are not
// checked; a command that returns an error is counted.
//   cd Platform/hw && iverilog -g2012 -s tb_npu_replay -o /tmp/tb_replay sim/tb_npu_replay.v \
//     sim/axi_mem_model.v srcs/NPU*.v srcs/AXI4_Master_Interface.v
//   vvp -n /tmp/tb_replay +trace=<file> [+list]   (+list: one line per command)
//////////////////////////////////////////////////////////////////////////////////
module tb_npu_replay;
  localparam [31:0] BASE = 32'h6000_0000;
  localparam        MEMB = 1 << 22;
  localparam [31:0] ERR  = 32'hffff_fffd;

  reg clk = 0, rst_n = 0;
  always #5 clk = ~clk;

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

  // coherence: lines absent (ack after a few cycles)
  always @(posedge clk) begin
    coh_req_ack <= coh_req_valid && !coh_req_ack;
  end


  // +probe=<n>: signal counts while command n runs (EW_RUN analysis)
  integer probe_n = -1, cur_n = -1;
  integer p_cyc = 0, p_rd = 0, p_gnt = 0, p_iss = 0, p_cv = 0, p_toa = 0, p_toa2 = 0, p_ld = 0,
          p_full = 0, p_ov = 0, p_ov2 = 0, p_gemm = 0;
  always @(posedge clk) begin
    if (cur_n == probe_n && dut.u_ew.job_r) begin
      p_cyc  = p_cyc + 1;
      p_rd   = p_rd + dut.u_ew.a_rd_en;
      p_gnt  = p_gnt + (dut.u_ew.a_rd_en && dut.u_ew.a_rd_gnt);
      p_iss  = p_iss + dut.u_ew.ar_issue;
      p_cv   = p_cv + dut.u_ew.cvalid_r;
      p_toa  = p_toa + dut.toa_we;
      p_toa2 = p_toa2 + dut.toa_we2;
      p_ld   = p_ld + dut.ld_a_we;
      p_ov   = p_ov + dut.ew_out_valid;
      p_ov2  = p_ov2 + dut.ew_out_valid2;
      p_gemm = p_gemm + dut.u_core.job_r;
    end
  end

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

  // host pointers (0x6000_0000 | 22 bits) into the lower half of the memory
  function [31:0] map;
    input [31:0] v;
    begin
      map = ((v & 32'hf000_0000) == BASE) ? (BASE | (v & 32'h001f_fff0)) : v;
    end
  endfunction

  integer fd, n, f7i, nb, errs, cy, t0, t1, k, listing;
  reg [31:0] a, b, r;
  reg [8*256-1:0] path;
  integer wait_by [0:127];
  integer cnt_by [0:127];
  reg [31:0] pc [0:15];
  initial begin
    for (k = 0; k < 128; k = k + 1) begin wait_by[k] = 0; cnt_by[k] = 0; end
    if (!$value$plusargs("trace=%s", path)) begin
      $display("tb_npu_replay: +trace=<file> missing"); $finish;
    end
    listing = $test$plusargs("list");
    if (!$value$plusargs("probe=%d", probe_n)) probe_n = -1;
    fd = $fopen(path, "r");
    if (fd == 0) begin $display("tb_npu_replay: cannot open the trace"); $finish; end
    repeat (5) @(negedge clk);
    rst_n = 1;
    repeat (5) @(negedge clk);
    cmd(7'h09, 0, 1, r, cy);                   // PERF clear
    t0 = u_mem.cycle;
    n = 0; errs = 0;
    while (!$feof(fd)) begin
      nb = $fscanf(fd, "%h %h %h\n", f7i, a, b);
      if (nb == 3) begin
        cur_n = n;
        cmd(f7i[6:0], map(a), map(b), r, cy);
        cur_n = -1;
        if (r == ERR) errs = errs + 1;
        wait_by[f7i] = wait_by[f7i] + cy;
        cnt_by[f7i] = cnt_by[f7i] + 1;
        if (listing) $display("%5d %02h %08h %08h  wait %6d  at %8d%s", n, f7i, a, b, cy,
                              u_mem.cycle - t0, (r == ERR) ? "  ERR" : "");
        n = n + 1;
      end
    end
    t1 = u_mem.cycle;
    cmd(7'h17, 0, 0, r, cy);                   // SYNC: background work done
    for (k = 0; k < 16; k = k + 1) cmd(7'h09, k, 0, pc[k], cy);
    $display("replay %0s: %0d commands, %0d errors, issue end %0d cycles, all done %0d",
             path, n, errs, t1 - t0, u_mem.cycle - t0);
    $display("  wait by command (issue to done; the CPU blocks this long):");
    for (k = 0; k < 128; k = k + 1)
      if (cnt_by[k] > 0) $display("    %02h x %4d: %7d cycles", k, cnt_by[k], wait_by[k]);
    $display("  PERF job %0d hold %0d coh %0d rd %0d async %0d core %0d ew %0d ow %0d ovl %0d",
             pc[2], pc[3], pc[4], pc[5], pc[6], pc[7], pc[8], pc[9], pc[10]);
    $display("       rout %0d rbeat %0d wout %0d wbeat %0d ar %0d",
             pc[11], pc[12], pc[13], pc[14], pc[15]);
    if (probe_n >= 0)
      $display("  probe %0d: ew cycles %0d, rd req %0d gnt %0d, ar_issue %0d, cvalid %0d, toa_we %0d (pairs %0d), loader A writes %0d, out_valid %0d valid2 %0d, gemm job %0d",
               probe_n, p_cyc, p_rd, p_gnt, p_iss, p_cv, p_toa, p_toa2, p_ld, p_ov, p_ov2, p_gemm);
    $finish;
  end
endmodule
