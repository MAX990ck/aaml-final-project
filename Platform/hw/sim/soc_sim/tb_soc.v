`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// tb_soc: system simulation of CPU (I-/D-cache, pipeline) + NPU sharing one
// memory (final project NPU; Lab 5 originally). Models (behavioral, random latency / stalls):
//   I-bus / D-bus   the 256-bit line interfaces of icache_plus / dcache_pro
//                   (what icache/dcache_axiBus_bridge provide on the board)
//   NPU M_AXI       an AXI4 slave with bursts
//   AXI-Lite        UART at 0x4000_5000: TX prints to stdout, status = ready;
//                   writing 0x04 to TX ends the simulation
// The program (build.sh) is loaded at 0x6000_0000; the boot ROM jumps there.
//
//   cd Platform/hw/sim/soc_sim && ./build.sh && ./run.sh
//////////////////////////////////////////////////////////////////////////////////
module tb_soc;
  localparam [31:0] BASE      = 32'h6000_0000;
  localparam        MEM_WORDS = 1 << 20;           // 4 MiB

  reg clk = 0;
  reg rst_n = 0;
  always #10 clk = ~clk;                          // 50 MHz

  reg [31:0] mem [0:MEM_WORDS-1];
  integer    cycle = 0;
  always @(posedge clk) cycle <= cycle + 1;

  function [19:0] widx;
    input [31:0] a;
    begin
      if (a < BASE || a >= BASE + 4 * MEM_WORDS) begin
        $display("ERROR: access outside memory: %h (cycle %0d)", a, cycle);
        $finish;
      end
      widx = (a - BASE) >> 2;
    end
  endfunction

  // ---------------- CPU ----------------
  wire        ibus_req_rm;
  wire [31:0] ibus_rm_addr;
  reg         ibus_rm_rdy = 1, ibus_rm_success = 0, ibus_rm_complete = 0;
  reg [255:0] ibus_rm_data = 0;

  wire [31:0] dbus_rm_addr;
  wire        dbus_rm_vld, dbus_wm_vld;
  wire [255:0] dbus_wm_data;
  reg         dbus_rm_rdy = 1, dbus_rm_success = 0, dbus_rm_complete = 0;
  reg [255:0] dbus_rm_data = 0;
  reg         dbus_wm_rdy = 1, dbus_wm_success = 0, dbus_wm_complete = 0;

  wire        awvalid, wvalid, bready, arvalid, rready;
  wire [31:0] awaddr, wdata, araddr;
  wire [3:0]  wstrb;
  reg         awready = 0, wready = 0, bvalid = 0, arready = 0, rvalid = 0;
  reg  [31:0] rdata = 0;

  wire [31:0] npu_rs1, npu_rs2, npu_out, npu_funct7;
  wire [3:0]  npu_funct3;
  wire        npu_start, npu_done;
  wire        coh_valid, coh_flush, coh_ack;
  wire [31:0] coh_addr;

  CPU u_cpu (
    .clk (clk), .rst_n (rst_n),
    .ibus_rm_rdy (ibus_rm_rdy), .ibus_rm_success (ibus_rm_success),
    .ibus_rm_complete (ibus_rm_complete), .ibus_rm_data (ibus_rm_data),
    .ibus_req_rm (ibus_req_rm), .ibus_rm_addr (ibus_rm_addr),
    .dbus_rm_addr (dbus_rm_addr), .dbus_rm_rdy (dbus_rm_rdy), .dbus_rm_data (dbus_rm_data),
    .dbus_rm_success (dbus_rm_success), .dbus_rm_complete (dbus_rm_complete),
    .dbus_rm_vld (dbus_rm_vld), .dbus_wm_rdy (dbus_wm_rdy), .dbus_wm_data (dbus_wm_data),
    .dbus_wm_vld (dbus_wm_vld), .dbus_wm_success (dbus_wm_success),
    .dbus_wm_complete (dbus_wm_complete),
    .m_axi_lite_awvalid (awvalid), .m_axi_lite_awready (awready), .m_axi_lite_awaddr (awaddr),
    .m_axi_lite_wvalid (wvalid), .m_axi_lite_wready (wready), .m_axi_lite_wdata (wdata),
    .m_axi_lite_wstrb (wstrb), .m_axi_lite_bvalid (bvalid), .m_axi_lite_bready (bready),
    .m_axi_lite_bresp (2'b00), .m_axi_lite_arvalid (arvalid), .m_axi_lite_arready (arready),
    .m_axi_lite_araddr (araddr), .m_axi_lite_rvalid (rvalid), .m_axi_lite_rready (rready),
    .m_axi_lite_rdata (rdata), .m_axi_lite_rresp (2'b00),
    .npu_rs1 (npu_rs1), .npu_rs2 (npu_rs2), .npu_out (npu_out), .npu_start (npu_start),
    .npu_done (npu_done), .npu_funct3 (npu_funct3), .npu_funct7 (npu_funct7),
    .npu_coh_req_valid (coh_valid), .npu_coh_req_flush (coh_flush),
    .npu_coh_req_addr (coh_addr), .npu_coh_req_ack (coh_ack)
  );

  // ---------------- NPU ----------------
  wire [31:0] AWADDR, WDATA, ARADDR;
  wire [7:0]  AWLEN, ARLEN;
  wire        AWVALID, WLAST, WVALID, BREADY, ARVALID, RREADY;
  wire [3:0]  WSTRB;
  reg         AWREADY = 0, WREADY = 0, BVALID = 0, ARREADY = 0, RVALID = 0, RLAST = 0;
  reg  [31:0] RDATA = 0;

  NPU u_npu (
    .clk (clk), .rst_n (rst_n),
    .rs1_i (npu_rs1), .rs2_i (npu_rs2), .NPU_out (npu_out), .NPU_start (npu_start),
    .NPU_done (npu_done), .funct3_i (npu_funct3), .funct7_i (npu_funct7),
    .coh_req_valid (coh_valid), .coh_req_flush (coh_flush), .coh_req_addr (coh_addr),
    .coh_req_ack (coh_ack),
    .M_AXI_AWADDR (AWADDR), .M_AXI_AWLEN (AWLEN), .M_AXI_AWSIZE (), .M_AXI_AWBURST (),
    .M_AXI_AWLOCK (), .M_AXI_AWCACHE (), .M_AXI_AWPROT (), .M_AXI_AWQOS (), .M_AXI_AWUSER (),
    .M_AXI_AWVALID (AWVALID), .M_AXI_AWREADY (AWREADY),
    .M_AXI_WDATA (WDATA), .M_AXI_WSTRB (WSTRB), .M_AXI_WLAST (WLAST), .M_AXI_WVALID (WVALID),
    .M_AXI_WREADY (WREADY), .M_AXI_BRESP (2'b00), .M_AXI_BVALID (BVALID), .M_AXI_BREADY (BREADY),
    .M_AXI_ARADDR (ARADDR), .M_AXI_ARLEN (ARLEN), .M_AXI_ARSIZE (), .M_AXI_ARBURST (),
    .M_AXI_ARLOCK (), .M_AXI_ARCACHE (), .M_AXI_ARPROT (), .M_AXI_ARQOS (), .M_AXI_ARUSER (),
    .M_AXI_ARVALID (ARVALID), .M_AXI_ARREADY (ARREADY),
    .M_AXI_RID (4'd0), .M_AXI_RDATA (RDATA), .M_AXI_RRESP (2'b00), .M_AXI_RLAST (RLAST),
    .M_AXI_RVALID (RVALID), .M_AXI_RREADY (RREADY)
  );

  function [255:0] read_line;
    input [31:0] a;
    integer i;
    reg [19:0] w;
    begin
      w = widx({a[31:5], 5'd0});
      for (i = 0; i < 8; i = i + 1) read_line[32*i +: 32] = mem[w + i];
    end
  endfunction

  // ---------------- I-bus: line reads ----------------
  integer    i_wait = 0;
  reg [31:0] i_addr;
  reg        ibus_rdy_busy = 0;
  always @(posedge clk) begin
    ibus_rm_complete <= 0;
    ibus_rm_success  <= 0;
    if (ibus_rdy_busy) begin
      if (i_wait == 0) begin
        ibus_rm_data     <= read_line(i_addr);
        ibus_rm_complete <= 1;
        ibus_rm_success  <= 1;
        ibus_rdy_busy    = 0;
        ibus_rm_rdy      <= 1;
      end else i_wait = i_wait - 1;
    end else if (ibus_req_rm && ibus_rm_rdy) begin
      if (ibus_rm_addr >= BASE + 4 * MEM_WORDS)
        $display("ERROR: I-bus line read %h (cycle %0d, pc %h)", ibus_rm_addr, cycle, u_cpu.u_Frontend.inst_pc_o);
      i_addr = ibus_rm_addr; i_wait = 3 + ($urandom % 6);
      ibus_rdy_busy = 1;
      ibus_rm_rdy <= 0;
    end
  end

  // ---------------- D-bus: line reads and writes ----------------
  integer    d_wait = 0;
  reg [31:0] d_addr;
  reg        d_busy = 0, d_write = 0;
  reg [255:0] d_wdata;
  integer    nr_wb = 0;
  always @(posedge clk) begin
    dbus_rm_complete <= 0; dbus_rm_success <= 0;
    dbus_wm_complete <= 0; dbus_wm_success <= 0;
    if (d_busy) begin
      if (d_wait == 0) begin
        if (d_write) begin : wline
          integer i;
          reg [19:0] w;
          w = widx(d_addr);
          for (i = 0; i < 8; i = i + 1) mem[w + i] = d_wdata[32*i +: 32];
          dbus_wm_complete <= 1; dbus_wm_success <= 1;
          nr_wb = nr_wb + 1;
        end else begin
          dbus_rm_data <= read_line(d_addr);
          dbus_rm_complete <= 1; dbus_rm_success <= 1;
        end
        d_busy = 0;
        dbus_rm_rdy <= 1; dbus_wm_rdy <= 1;
      end else d_wait = d_wait - 1;
    end else if (dbus_wm_vld && dbus_wm_rdy) begin
      if (dbus_rm_addr >= BASE + 4 * MEM_WORDS)
        $display("ERROR: D-bus line write %h (cycle %0d)", dbus_rm_addr, cycle);
      d_busy = 1; d_write = 1; d_addr = dbus_rm_addr; d_wdata = dbus_wm_data;
      d_wait = 4 + ($urandom % 8);
      dbus_rm_rdy <= 0; dbus_wm_rdy <= 0;
    end else if (dbus_rm_vld && dbus_rm_rdy) begin
      if (dbus_rm_addr >= BASE + 4 * MEM_WORDS)
        $display("ERROR: D-bus line read %h (cycle %0d, pc %h)", dbus_rm_addr, cycle, u_cpu.u_Frontend.inst_pc_o);
      d_busy = 1; d_write = 0; d_addr = dbus_rm_addr;
      d_wait = 4 + ($urandom % 8);
      dbus_rm_rdy <= 0; dbus_wm_rdy <= 0;
    end
  end

  // ---------------- AXI-Lite UART ----------------
  reg        aw_got = 0, w_got = 0;
  reg [31:0] aw_a, w_d;
  always @(posedge clk) begin
    awready <= 0; wready <= 0; arready <= 0;
    if (awvalid && !aw_got && !awready) begin awready <= 1; aw_got = 1; aw_a = awaddr; end
    if (wvalid && !w_got && !wready) begin wready <= 1; w_got = 1; w_d = wdata; end
    if (bvalid && bready) bvalid <= 0;
    if (aw_got && w_got && !bvalid) begin
      if (aw_a == 32'h4000_5004) begin
        if (w_d[7:0] == 8'h04) begin
          $display("\n[tb_soc] program finished at cycle %0d, %0d D-cache write-backs, %0d coherence lines",
                   cycle, nr_wb, coh_lines);
          $finish;
        end
        $write("%c", w_d[7:0]);
        $fflush;
      end
      aw_got = 0; w_got = 0;
      bvalid <= 1;
    end
    if (rvalid && rready) rvalid <= 0;
    if (arvalid && !arready && !rvalid) begin
      arready <= 1;
      rvalid  <= 1;
      rdata   <= 32'd0;                           // status: TX not full, RX empty
    end
  end

  // ---------------- NPU AXI slave (random stalls) ----------------
  integer stall_pct = 25;
  reg [31:0] ar_q_addr [0:15];
  reg [8:0]  ar_q_len  [0:15];
  integer    ar_wp = 0, ar_rp = 0;
  reg [8:0]  r_beat = 0;
  always @(posedge clk) begin
    if (ARVALID && ARREADY) begin
      ar_q_addr[ar_wp % 16] = ARADDR; ar_q_len[ar_wp % 16] = ARLEN + 1; ar_wp = ar_wp + 1;
    end
    ARREADY <= (($urandom % 100) >= stall_pct);
    if (RVALID && RREADY) begin
      r_beat = r_beat + 1;
      if (RLAST) begin ar_rp = ar_rp + 1; r_beat = 0; end
      RVALID <= 0;
    end
    if ((!RVALID || RREADY) && (ar_rp != ar_wp) && (($urandom % 100) >= stall_pct)) begin
      RDATA <= mem[widx(ar_q_addr[ar_rp % 16] + 4 * r_beat)];
      RVALID <= 1;
      RLAST <= (r_beat + 1 == ar_q_len[ar_rp % 16]);
    end
  end

  // writes: AW queue (4 without B), B WLAT cycles after WLAST, in order
  localparam WLAT = 30;
  reg [31:0] awq_a [0:15];
  reg [8:0]  awq_l [0:15];
  integer    bq_t  [0:15];
  integer    aw_wp = 0, aw_rp = 0, b_wp = 0, b_rp = 0;
  reg [8:0]  wbeat = 0;
  always @(posedge clk) begin
    if (AWVALID && AWREADY) begin awq_a[aw_wp % 16] = AWADDR; awq_l[aw_wp % 16] = AWLEN + 1; aw_wp = aw_wp + 1; end
    AWREADY <= (aw_wp - b_rp < 4) && (($urandom % 100) >= stall_pct);
    if (WVALID && WREADY) begin : nw
      integer i;
      reg [31:0] old, wa;
      wa = awq_a[aw_rp % 16];
      old = mem[widx(wa + 4 * wbeat)];
      for (i = 0; i < 4; i = i + 1) if (WSTRB[i]) old[8*i +: 8] = WDATA[8*i +: 8];
      mem[widx(wa + 4 * wbeat)] = old;
      wbeat = wbeat + 1;
      if (WLAST) begin bq_t[b_wp % 16] = cycle; b_wp = b_wp + 1; aw_rp = aw_rp + 1; wbeat = 0; end
    end
    WREADY <= (aw_rp != aw_wp) && (($urandom % 100) >= stall_pct);
    if (BVALID && BREADY) begin BVALID <= 0; b_rp = b_rp + 1; end
    else if (!BVALID && (b_rp != b_wp) && (cycle - bq_t[b_rp % 16] >= WLAT) &&
             (($urandom % 100) >= stall_pct)) BVALID <= 1;
  end

  // ---------------- checks ----------------
  // The coherence port must only take the D-cache while MEM is idle.
  always @(posedge clk) begin
    if (rst_n && u_cpu.u_Backend.coh_sel && (u_cpu.u_Backend.mem_busy || u_cpu.u_Backend.mem_req))
      $display("ERROR: coherence port active while MEM busy (cycle %0d)", cycle);
  end

  integer coh_lines = 0;
  always @(posedge clk) if (coh_ack) coh_lines = coh_lines + 1;

  // Boot ROM: jump to the program at 0x6000_0000.
  defparam u_cpu.u_Frontend.m_ibus.m_bootrom.u_spbrom.INIT_FILE = "boot_sim.hex";

  // ---------------- run ----------------
  reg [1023:0] hexfile;
  initial begin
    if (!$value$plusargs("hex=%s", hexfile)) hexfile = "prog.hex";
    $readmemh(hexfile, mem);
    repeat (10) @(posedge clk);
    rst_n = 1;
  end

  integer max_cycles;
  initial begin
    if (!$value$plusargs("max_cycles=%d", max_cycles)) max_cycles = 20000000;
    wait (cycle >= max_cycles);
    $display("\nERROR: timeout at cycle %0d (pc stuck?)", cycle);
    $finish;
  end
endmodule
