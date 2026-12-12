`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// tb_tile_reader: NPU_TileReader + AXI4_Master_Interface + axi_mem_model
// (latency 40, random stalls). Random tiles: any byte alignment, dense and
// strided rows, row padding to GROUPS, zero rows up to ROWS_PAD. Every
// emitted group is checked against memory, in order, and the group count.
// g_hold rises in random bursts (+nohold: never).
//
//   cd Platform/hw && iverilog -g2012 -s tb_tile_reader -o /tmp/tb_tile_reader \
//     sim/tb_tile_reader.v sim/axi_mem_model.v srcs/NPU_TileReader.v \
//     srcs/AXI4_Master_Interface.v && vvp -n /tmp/tb_tile_reader
//////////////////////////////////////////////////////////////////////////////////
module tb_tile_reader;
  localparam [31:0] BASE = 32'h6000_0000;
  localparam        MEMB = 1 << 20;

  reg clk = 0, rst_n = 0;
  always #5 clk = ~clk;

  reg         start = 0;
  reg  [31:0] cfg_addr = 0;
  reg  [11:0] cfg_rows = 0, cfg_rows_pad = 0, cfg_len = 0;
  reg  [9:0]  cfg_groups = 0;
  reg  [23:0] cfg_stride = 0;
  wire        busy, done, error;
  wire [1:0]  resp;
  wire        g_valid, g_row_last, g_pad_row;
  // g_hold: off (+nohold), else random bursts of holds (the A write skid)
  reg         g_hold = 0;
  integer     hold_left = 0;
  always @(posedge clk) begin
    if ($test$plusargs("nohold")) g_hold <= 1'b0;
    else if (hold_left > 0) begin hold_left = hold_left - 1; g_hold <= 1'b1; end
    else if (($urandom % 16) == 0) begin hold_left = $urandom % 40; g_hold <= 1'b1; end
    else g_hold <= 1'b0;
  end
  wire [31:0] g_data;
  wire [11:0] g_row;
  wire [9:0]  g_idx;

  wire        rd_req_valid, rd_req_ready, rd_idle;
  wire [31:0] rd_req_byte_addr;
  wire [7:0]  rd_req_beat_count;
  wire        rd_payload_valid, rd_burst_done, rd_burst_error;
  wire [31:0] rd_payload_data;
  wire [1:0]  rd_burst_resp_code;

  wire [31:0] AWADDR, WDATA, ARADDR, RDATA;
  wire [7:0]  AWLEN, ARLEN;
  wire        AWVALID, AWREADY, WLAST, WVALID, WREADY, BVALID, BREADY;
  wire        ARVALID, ARREADY, RLAST, RVALID, RREADY;
  wire [3:0]  WSTRB;
  wire [1:0]  BRESP, RRESP;

  NPU_TileReader dut (
    .clk (clk), .rst_n (rst_n),
    .start (start), .cfg_addr (cfg_addr), .cfg_rows (cfg_rows), .cfg_rows_pad (cfg_rows_pad),
    .cfg_len (cfg_len), .cfg_groups (cfg_groups), .cfg_stride (cfg_stride),
    .busy (busy), .done (done), .error (error), .resp (resp),
    .g_hold (g_hold), .g_valid (g_valid), .g_data (g_data), .g_row (g_row), .g_idx (g_idx),
    .g_row_last (g_row_last), .g_pad_row (g_pad_row),
    .rd_req_valid (rd_req_valid), .rd_req_ready (rd_req_ready),
    .rd_req_byte_addr (rd_req_byte_addr), .rd_req_beat_count (rd_req_beat_count),
    .rd_payload_valid (rd_payload_valid), .rd_payload_data (rd_payload_data),
    .rd_burst_done (rd_burst_done), .rd_burst_error (rd_burst_error),
    .rd_burst_resp_code (rd_burst_resp_code), .rd_idle (rd_idle)
  );

  AXI4_Master_Interface u_axi (
    .clk (clk), .rst_n (rst_n),
    .AWID (), .AWADDR (AWADDR), .AWLEN (AWLEN), .AWSIZE (), .AWBURST (),
    .AWVALID (AWVALID), .AWREADY (AWREADY),
    .WDATA (WDATA), .WSTRB (WSTRB), .WLAST (WLAST), .WVALID (WVALID), .WREADY (WREADY),
    .BID (4'd0), .BRESP (BRESP), .BVALID (BVALID), .BREADY (BREADY),
    .ARID (), .ARADDR (ARADDR), .ARLEN (ARLEN), .ARSIZE (), .ARBURST (),
    .ARVALID (ARVALID), .ARREADY (ARREADY),
    .RID (4'd0), .RDATA (RDATA), .RRESP (RRESP), .RLAST (RLAST), .RVALID (RVALID), .RREADY (RREADY),
    .CEB (~rd_req_valid), .rd_req_byte_addr (rd_req_byte_addr),
    .rd_req_beat_count (rd_req_beat_count), .rd_req_ready (rd_req_ready), .rd_idle (rd_idle),
    .rd_payload_valid (rd_payload_valid), .rd_payload_data (rd_payload_data),
    .rd_burst_done (rd_burst_done), .rd_burst_error (rd_burst_error),
    .rd_burst_resp_code (rd_burst_resp_code),
    .BusStall (), .ResponseError (), .ResponseCode (),
    .wr_cmd_valid (1'b0), .wr_cmd_ready (), .wr_cmd_byte_addr (32'd0), .wr_cmd_beat_count (8'd0),
    .wr_data_valid (1'b0), .wr_data_ready (), .wr_data (32'd0), .wr_strb (4'd0), .wr_last (1'b0),
    .wr_rsp_valid (), .wr_rsp_error (), .wr_rsp_code (), .wr_idle ()
  );

  axi_mem_model #(.BYTES (MEMB), .BASE (BASE), .LAT (40)) u_mem (
    .clk (clk), .rst_n (rst_n),
    .AWADDR (AWADDR), .AWLEN (AWLEN), .AWVALID (AWVALID), .AWREADY (AWREADY),
    .WDATA (WDATA), .WSTRB (WSTRB), .WLAST (WLAST), .WVALID (WVALID), .WREADY (WREADY),
    .BRESP (BRESP), .BVALID (BVALID), .BREADY (BREADY),
    .ARADDR (ARADDR), .ARLEN (ARLEN), .ARVALID (ARVALID), .ARREADY (ARREADY),
    .RDATA (RDATA), .RRESP (RRESP), .RLAST (RLAST), .RVALID (RVALID), .RREADY (RREADY)
  );

  // ---------------- checker ----------------
  integer er, eg, errors = 0, ngroups = 0, i;
  integer rows, rows_pad, len, groups, stride, off;
  reg [31:0] want;
  always @(posedge clk) if (g_valid) begin
    want = 0;
    for (i = 0; i < 4; i = i + 1)
      if (er < rows && 4 * eg + i < len)
        want[8*i +: 8] = u_mem.mem[off + er * (stride ? stride : len) + 4 * eg + i];
    if (g_data !== want || g_row !== er || g_idx !== eg || g_row_last !== (eg == groups - 1) ||
        g_pad_row !== (er >= rows)) begin
      errors = errors + 1;
      if (errors <= 10)
        $display("  MISMATCH row %0d grp %0d: got %h (row %0d idx %0d last %b pad %b) want %h",
                 er, eg, g_data, g_row, g_idx, g_row_last, g_pad_row, want);
    end
    ngroups = ngroups + 1;
    eg = eg + 1;
    if (eg == groups) begin eg = 0; er = er + 1; end
  end

  integer t, ntests, cyc, t0, bytes, tot_bytes, tot_cyc;
  initial begin
    for (i = 0; i < MEMB; i = i + 1) u_mem.mem[i] = $urandom;
    ntests = 300;
    tot_bytes = 0; tot_cyc = 0;
    repeat (3) @(negedge clk);
    rst_n = 1;
    for (t = 0; t < ntests; t = t + 1) begin
      // shapes: small random, plus the BERT ones
      case ($urandom % 6)
        0: begin len = 1 + $urandom % 40;  rows = 1 + $urandom % 20; end
        1: begin len = 64;  rows = 125; end                     // Q / K head (dense)
        2: begin len = 125; rows = 125; end                     // P head
        3: begin len = 512; rows = 1 + $urandom % 70; end        // FC activations / filter rows
        4: begin len = 16;  rows = 1 + $urandom % 100; end       // Q params
        default: begin len = 1 + $urandom % 300; rows = 1 + $urandom % 30; end
      endcase
      groups   = ((len + 15) / 16) * 4 + (($urandom % 4 == 0) ? 4 : 0);
      rows_pad = rows + (($urandom % 3 == 0) ? ($urandom % 17) : 0);
      stride   = ($urandom % 2) ? 0 : len + ($urandom % 50);
      off      = $urandom % (MEMB - rows * (len + 50) - 8);
      if (t % 50 == 0) u_mem.stall_pct = $urandom % 50;
      er = 0; eg = 0; ngroups = 0;
      @(negedge clk);
      cfg_addr = BASE + off; cfg_rows = rows; cfg_rows_pad = rows_pad; cfg_len = len;
      cfg_groups = groups; cfg_stride = stride;
      start = 1; t0 = $time;
      @(negedge clk); start = 0;
      wait (done);
      cyc = ($time - t0) / 10;
      @(negedge clk);
      if (ngroups != rows_pad * groups) begin
        errors = errors + 1;
        $display("  COUNT test %0d: %0d groups, want %0d", t, ngroups, rows_pad * groups);
      end
      if (error) begin errors = errors + 1; $display("  ERROR flag test %0d", t); end
      bytes = rows * len;
      tot_bytes = tot_bytes + bytes; tot_cyc = tot_cyc + cyc;
      if (t < 12 || errors)
        $display("test %0d: rows %0d len %0d stride %0d off %0d groups %0d pad %0d: %0d cycles (%0.2f B/cyc) err %0d",
                 t, rows, len, stride, off % 4, groups, rows_pad, cyc, 1.0 * bytes / cyc, errors);
      if (errors > 10) $finish;
    end
    $display("tb_tile_reader: %0d tiles, %0d bytes, %0.2f B/cycle overall, model errors %0d, errors %0d -> %s",
             ntests, tot_bytes, 1.0 * tot_bytes / tot_cyc, u_mem.errors, errors,
             (errors == 0 && u_mem.errors == 0) ? "PASS" : "FAIL");
    $finish;
  end
endmodule
