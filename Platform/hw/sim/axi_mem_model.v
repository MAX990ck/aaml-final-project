`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// axi_mem_model: AXI4 slave memory for the NPU testbenches (32-bit data,
// INCR bursts). Byte array mem[], byte address BASE .. BASE + BYTES - 1.
//   reads   AR accepted into a queue (any number in flight); the first beat
//           of a burst comes no earlier than LAT cycles after its AR, then
//           beats with random stalls (stall_pct)
//   writes  AW queue (4 without B), W beats with WSTRB, B WLAT cycles
//           after WLAST, in order (random stalls)
// Checks: bursts inside the memory, never across a 4 KiB page, WLAST.
// The testbench reaches mem[] / stall_pct hierarchically.
//////////////////////////////////////////////////////////////////////////////////
module axi_mem_model #(
  parameter        BYTES = 1 << 20,
  parameter [31:0] BASE  = 32'h6000_0000,
  parameter        LAT   = 40,
  parameter        WLAT  = 30
) (
  input             clk,
  input             rst_n,
  input      [31:0] AWADDR,
  input      [7:0]  AWLEN,
  input             AWVALID,
  output reg        AWREADY,
  input      [31:0] WDATA,
  input      [3:0]  WSTRB,
  input             WLAST,
  input             WVALID,
  output reg        WREADY,
  output reg [1:0]  BRESP,
  output reg        BVALID,
  input             BREADY,
  input      [31:0] ARADDR,
  input      [7:0]  ARLEN,
  input             ARVALID,
  output reg        ARREADY,
  output reg [31:0] RDATA,
  output reg [1:0]  RRESP,
  output reg        RLAST,
  output reg        RVALID,
  input             RREADY
);
  reg [7:0] mem [0:BYTES-1];
  integer   stall_pct = 25;
  integer   cycle = 0;
  integer   errors = 0;
  integer   rd_bursts = 0, wr_bursts = 0;

  function rnd_stall;
    input dummy;
    begin
      rnd_stall = (($urandom % 100) < stall_pct);
    end
  endfunction

  always @(posedge clk) cycle <= cycle + 1;

  task check_burst(input [31:0] a, input integer beats, input integer is_wr);
    begin
      if (a < BASE || a + 4 * beats > BASE + BYTES) begin
        errors = errors + 1;
        $display("AXI MODEL ERROR: %s burst out of range: %h + %0d beats", is_wr ? "write" : "read", a, beats);
      end
      if ((a >> 12) != ((a + 4 * beats - 1) >> 12)) begin
        errors = errors + 1;
        $display("AXI MODEL ERROR: %s burst crosses 4 KiB: %h + %0d beats", is_wr ? "write" : "read", a, beats);
      end
      if (a[1:0] != 2'b00) begin
        errors = errors + 1;
        $display("AXI MODEL ERROR: unaligned burst %h", a);
      end
    end
  endtask

  // ---------------- reads ----------------
  reg [31:0] arq_addr [0:63];
  reg [8:0]  arq_len  [0:63];
  integer    arq_time [0:63];
  integer    ar_wp = 0, ar_rp = 0;
  reg [8:0]  r_beat = 0;

  always @(posedge clk) begin
    if (!rst_n) begin
      ARREADY <= 0; RVALID <= 0; RLAST <= 0; RRESP <= 0; RDATA <= 0;
      ar_wp = 0; ar_rp = 0; r_beat = 0;
    end
    else begin
      if (ARVALID && ARREADY) begin
        arq_addr[ar_wp % 64] = ARADDR;
        arq_len[ar_wp % 64]  = ARLEN + 1;
        arq_time[ar_wp % 64] = cycle;
        check_burst(ARADDR, ARLEN + 1, 0);
        ar_wp = ar_wp + 1;
        rd_bursts = rd_bursts + 1;
      end
      ARREADY <= !rnd_stall(0) && (ar_wp - ar_rp < 60);
      if (RVALID && RREADY) begin
        r_beat = r_beat + 1;
        if (RLAST) begin
          ar_rp = ar_rp + 1;
          r_beat = 0;
        end
        RVALID <= 0;
      end
      if ((!RVALID || RREADY) && (ar_rp != ar_wp) && (cycle - arq_time[ar_rp % 64] >= LAT) &&
          !rnd_stall(0)) begin : rbeat
        reg [31:0] a;
        a = arq_addr[ar_rp % 64] + 4 * r_beat - BASE;
        RDATA  <= {mem[a+3], mem[a+2], mem[a+1], mem[a]};
        RVALID <= 1;
        RRESP  <= 0;
        RLAST  <= (r_beat + 1 == arq_len[ar_rp % 64]);
      end
    end
  end

  // ---------------- writes ----------------
  // AW queue (up to 4 bursts without a B yet), W beats for the oldest AW
  // in order, each B no earlier than WLAT cycles after the burst's WLAST.
  reg [31:0] awq_addr [0:15];
  reg [8:0]  awq_len  [0:15];
  integer    bq_time  [0:15];
  integer    aw_wp = 0, aw_rp = 0, b_wp = 0, b_rp = 0;
  reg [8:0]  w_beat = 0;

  always @(posedge clk) begin
    if (!rst_n) begin
      AWREADY <= 0; WREADY <= 0; BVALID <= 0; BRESP <= 0;
      aw_wp = 0; aw_rp = 0; b_wp = 0; b_rp = 0; w_beat = 0;
    end
    else begin
      if (AWVALID && AWREADY) begin
        awq_addr[aw_wp % 16] = AWADDR;
        awq_len[aw_wp % 16]  = AWLEN + 1;
        check_burst(AWADDR, AWLEN + 1, 1);
        aw_wp = aw_wp + 1;
        wr_bursts = wr_bursts + 1;
      end
      AWREADY <= (aw_wp - b_rp < 4) && !rnd_stall(0);
      if (WVALID && WREADY) begin : wbeat
        reg [31:0] a;
        integer i;
        a = awq_addr[aw_rp % 16] + 4 * w_beat - BASE;
        for (i = 0; i < 4; i = i + 1)
          if (WSTRB[i]) mem[a+i] = WDATA[8*i +: 8];
        if (WLAST !== (w_beat + 1 == awq_len[aw_rp % 16])) begin
          errors = errors + 1;
          $display("AXI MODEL ERROR: WLAST mismatch");
        end
        w_beat = w_beat + 1;
        if (WLAST) begin
          bq_time[b_wp % 16] = cycle;
          b_wp = b_wp + 1;
          aw_rp = aw_rp + 1;
          w_beat = 0;
        end
      end
      WREADY <= (aw_rp != aw_wp) && !rnd_stall(0);
      if (BVALID && BREADY) begin
        BVALID <= 0;
        b_rp = b_rp + 1;
      end
      else if (!BVALID && (b_rp != b_wp) && (cycle - bq_time[b_rp % 16] >= WLAT) && !rnd_stall(0)) begin
        BVALID <= 1;
        BRESP  <= 0;
      end
    end
  end
endmodule
