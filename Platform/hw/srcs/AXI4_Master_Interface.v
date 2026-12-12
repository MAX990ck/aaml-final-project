`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: AXI4_Master_Interface
// Description: AXI4 master shared by every NPU command.
//
// The producers (NPU_TileReader for reads, NPU_VectorWriter for writes)
// only issue legal bursts: word-aligned, 4 bytes per beat, INCR, never
// crossing a 4 KiB page. This module runs the AXI handshakes of the bursts
// it accepts and reports their results; it does not split vectors into
// bursts or fix requests (simulation checks below).
//
// Read request:
//   presented with CEB = 0 (active low, kept from the original bridge),
//   taken when rd_req_ready = 1; rd_req_byte_addr = word-aligned byte
//   address, rd_req_beat_count = 1..255 (0 means 1).
//
// Read response:
//   rd_payload_valid / rd_payload_data   one pulse per accepted beat that
//                                        belongs to a burst; beats drained
//                                        after a missing RLAST are not
//                                        reported (not every R handshake)
//   rd_burst_done / _error / _resp_code  one pulse per burst, at its RLAST
//   rd_idle                              no accepted read is unfinished
//
// Write burst:
//   command   wr_cmd_valid / wr_cmd_ready, wr_cmd_byte_addr, wr_cmd_beat_count (1..255)
//   data      wr_data_valid / wr_data_ready, wr_data, wr_strb (active-high
//             byte enables), wr_last; one handshake per beat
//   response  wr_rsp_valid for one cycle with wr_rsp_error / wr_rsp_code, once
//             per burst, at its B handshake (bursts answer in order)
//   wr_idle   no write burst accepted and unanswered
//   valid stays up and the payload stable until ready. WLAST comes from the
//   beat count of the command; wr_last must agree with it.
//
// Reads are pipelined: the AR side issues accepted requests in order and the
// R side counts the beats of the oldest one, so up to MAX_RD_OUTSTANDING
// bursts are in flight. Writes are pipelined too: a burst's AW and W beats go
// out through a small FSM, and the next burst may start before the earlier
// B responses, up to MAX_WR_OUTSTANDING bursts without a response (the
// SmartConnect port of the NPU allows 2 of each, MMIO.bd). Reads and writes
// are independent: the NPU never reads and writes the same bytes at once
// (a load and a run overlap only on disjoint operands).
//
//   Write FSM (AW and W of one burst; B is counted separately)
//   | State          | Outputs                         | Event -> next state           |
//   |----------------|---------------------------------|-------------------------------|
//   | IDLE           | wr_cmd_ready when fewer than    | write_accept -> WRITEREQUEST  |
//   |                | MAX_WR_OUTSTANDING unanswered   |                               |
//   | WRITEREQUEST   | AWVALID, address, length        | AWREADY -> WRITEDATA          |
//   | WRITEDATA      | W channel = data stream         | w_fire && WLAST -> IDLE       |
//////////////////////////////////////////////////////////////////////////////////


module AXI4_Master_Interface(
    input clk,
    input rst_n,

    // ---------------- AXI write address channel ----------------
    output reg [3:0]  AWID,
    output reg [31:0] AWADDR,
    output reg [7:0]  AWLEN,
    output reg [2:0]  AWSIZE,
    output reg [1:0]  AWBURST,
    output reg        AWVALID,
    input             AWREADY,

    // ---------------- AXI write data channel ----------------
    output reg [31:0] WDATA,
    output reg [3:0]  WSTRB,
    output reg        WLAST,
    output reg        WVALID,
    input             WREADY,

    // ---------------- AXI write response channel ----------------
    input [3:0]       BID,
    input [1:0]       BRESP,
    input             BVALID,
    output reg        BREADY,

    // ---------------- AXI read address channel ----------------
    output reg [3:0]  ARID,
    output reg [31:0] ARADDR,
    output reg [7:0]  ARLEN,
    output reg [2:0]  ARSIZE,
    output reg [1:0]  ARBURST,
    output reg        ARVALID,
    input             ARREADY,

    // ---------------- AXI read data channel ----------------
    input [3:0]       RID,
    input [31:0]      RDATA,
    input [1:0]       RRESP,
    input             RLAST,
    input             RVALID,
    output reg        RREADY,

    // ---------------- NPU read requests ----------------
    // Busy from acceptance until every accepted request completes (writes:
    // until the last B response; reads: until the last burst ends).
    output wire        BusStall,
    input              CEB,
    input [31:0]       rd_req_byte_addr,
    input [7:0]        rd_req_beat_count,
    output wire        rd_req_ready,
    output wire        rd_idle,         // no read accepted and unfinished
    // One pulse per accepted read beat that belongs to a burst, in address
    // order; beats drained after a missing RLAST are not reported.
    output wire        rd_payload_valid,
    output wire [31:0] rd_payload_data,
    // One pulse when the oldest burst ends (its RLAST handshake), with its
    // status: non-OKAY RRESP, early RLAST, or missing RLAST.
    output wire        rd_burst_done,
    output wire        rd_burst_error,
    output wire [1:0]  rd_burst_resp_code,
    // Sticky status, mainly for writes: held until a request is accepted
    // while no read is outstanding.
    output reg         ResponseError,
    output reg [1:0]   ResponseCode,

    // ---------------- NPU write bursts ----------------
    input              wr_cmd_valid,
    output wire        wr_cmd_ready,
    input [31:0]       wr_cmd_byte_addr,
    input [7:0]        wr_cmd_beat_count,
    input              wr_data_valid,
    output wire        wr_data_ready,
    input [31:0]       wr_data,
    input [3:0]        wr_strb,
    input              wr_last,
    output wire        wr_rsp_valid,
    output wire        wr_rsp_error,
    output wire [1:0]  wr_rsp_code,
    output wire        wr_idle          // no write burst unanswered
);
    // ------------------------------------------------------------------
    // Constants
    // ------------------------------------------------------------------
    localparam [1:0] IDLE          = 2'd0,
                     WRITEREQUEST  = 2'd1,
                     WRITEDATA     = 2'd2;
    // Read queue depth of this implementation (the SmartConnect port of the
    // NPU is configured with NUM_READ_OUTSTANDING = 2 in MMIO.bd).
    localparam MAX_RD_OUTSTANDING = 2;
    localparam [1:0] MAX_WR_OUTSTANDING = 2'd2;
    localparam [1:0] AXI_RESP_OKAY = 2'h0;
    localparam [7:0] BEATS_DEFAULT = 8'd1;

    reg [1:0] wr_state_cs;
    reg [1:0] wr_state_ns;
    reg [1:0] wr_out_r;                 // write bursts accepted, B not yet

    // ------------------------------------------------------------------
    // Handshake events
    // ------------------------------------------------------------------
    wire [7:0] req_beats       = (rd_req_beat_count == 8'd0) ? BEATS_DEFAULT : rd_req_beat_count;
    wire       read_req        = !CEB;
    wire       read_accept     = read_req && rd_req_ready;          // request queued
    wire       write_accept    = wr_cmd_valid && wr_cmd_ready;  // a write burst starts
    wire       ar_fire         = ARVALID && ARREADY;
    wire       read_beat_fire  = RVALID && RREADY;
    wire       w_fire          = WVALID && WREADY;
    wire       b_fire          = BVALID && BREADY;

    // ------------------------------------------------------------------
    // Read address: one request held on AR until its handshake
    // ------------------------------------------------------------------
    reg        read_addr_pending_r;
    reg [31:0] read_addr_r;
    reg [7:0]  read_addr_beats_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            read_addr_pending_r <= 1'b0;
            read_addr_r         <= 32'd0;
            read_addr_beats_r   <= BEATS_DEFAULT;
        end else if (read_accept) begin
            read_addr_pending_r <= 1'b1;
            read_addr_r         <= rd_req_byte_addr;
            read_addr_beats_r   <= req_beats;
        end else if (ar_fire) begin
            read_addr_pending_r <= 1'b0;
        end
    end

    // ------------------------------------------------------------------
    // Read queue: beat count of each accepted burst (lengths, not data).
    // A slot is taken when the request is accepted, not at the AR
    // handshake, and freed by the burst's RLAST.
    // ------------------------------------------------------------------
    reg [7:0] read_burst_beats [0:MAX_RD_OUTSTANDING-1];
    reg       read_head_r, read_tail_r;
    reg [1:0] read_outstanding_count_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            read_burst_beats[0] <= BEATS_DEFAULT;
            read_burst_beats[1] <= BEATS_DEFAULT;
            read_tail_r         <= 1'b0;
        end else if (read_accept) begin
            read_burst_beats[read_tail_r] <= req_beats;
            read_tail_r                   <= ~read_tail_r;
        end
    end

    // Enqueue and dequeue in the same cycle leave the count unchanged.
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            read_outstanding_count_r <= 2'd0;
        else
            read_outstanding_count_r <= read_outstanding_count_r
                                        + {1'b0, read_accept} - {1'b0, rd_burst_done};
    end

    assign rd_idle       = (read_outstanding_count_r == 2'd0);
    // Reads need a free AR register and queue slot; writes a free response
    // slot (reads and writes do not wait for each other).
    assign rd_req_ready = !read_addr_pending_r &&
                          (read_outstanding_count_r != MAX_RD_OUTSTANDING);
    assign wr_cmd_ready = (wr_state_cs == IDLE) && (wr_out_r != MAX_WR_OUTSTANDING);

    // ------------------------------------------------------------------
    // Read data: beats of the oldest burst, RLAST check, error drain
    // ------------------------------------------------------------------
    reg [7:0] read_beat_count_r;        // beats of the oldest burst so far
    reg       read_discard_r;           // oldest burst missed RLAST: drop beats
    reg       read_burst_err_r;
    reg [1:0] read_burst_resp_r;

    wire [7:0] head_beats   = read_burst_beats[read_head_r];
    wire       head_last    = (read_beat_count_r == head_beats - 8'd1);
    wire       rresp_bad    = (RRESP != AXI_RESP_OKAY);
    wire       early_last   = rd_payload_valid && RLAST && !head_last;
    wire       missing_last = rd_payload_valid && !RLAST && head_last;

    assign rd_payload_valid  = read_beat_fire && !read_discard_r;
    assign rd_payload_data   = RDATA;
    assign rd_burst_done  = read_beat_fire && RLAST;
    assign rd_burst_error = rd_burst_done &&
                        (read_burst_err_r || rresp_bad || early_last || read_discard_r);
    assign rd_burst_resp_code  = read_burst_err_r ? read_burst_resp_r : RRESP;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            read_head_r       <= 1'b0;
            read_beat_count_r <= 8'd0;
            read_discard_r    <= 1'b0;
            read_burst_err_r  <= 1'b0;
            read_burst_resp_r <= AXI_RESP_OKAY;
        end else if (rd_burst_done) begin
            read_head_r       <= ~read_head_r;
            read_beat_count_r <= 8'd0;
            read_discard_r    <= 1'b0;
            read_burst_err_r  <= 1'b0;
            read_burst_resp_r <= AXI_RESP_OKAY;
        end else if (read_beat_fire) begin
            if (missing_last)
                read_discard_r <= 1'b1;
            else if (rd_payload_valid)
                read_beat_count_r <= read_beat_count_r + 8'd1;
            if (rresp_bad && !read_burst_err_r) begin
                read_burst_err_r  <= 1'b1;
                read_burst_resp_r <= RRESP;
            end
        end
    end

    // ------------------------------------------------------------------
    // Write burst: command registers, beat count, response
    // ------------------------------------------------------------------
    reg [31:0] write_addr_r;
    reg [7:0]  write_beats_r;
    reg [7:0]  write_beat_count_r;

    wire write_last_beat = (write_beat_count_r == write_beats_r - 8'd1);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            write_addr_r  <= 32'd0;
            write_beats_r <= BEATS_DEFAULT;
        end else if (write_accept) begin
            write_addr_r  <= wr_cmd_byte_addr;
            write_beats_r <= wr_cmd_beat_count;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            write_beat_count_r <= 8'd0;
        else if (write_accept)
            write_beat_count_r <= 8'd0;
        else if ((wr_state_cs == WRITEDATA) && w_fire && !WLAST)
            write_beat_count_r <= write_beat_count_r + 8'd1;
    end

    // Unanswered bursts: + accept, - B handshake (same cycle: unchanged).
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            wr_out_r <= 2'd0;
        else
            wr_out_r <= wr_out_r + {1'b0, write_accept} - {1'b0, b_fire};
    end

    // B response of the oldest burst, reported at its handshake.
    assign wr_rsp_valid  = b_fire;
    assign wr_rsp_error  = BRESP[1];
    assign wr_rsp_code   = BRESP;
    assign wr_idle       = (wr_out_r == 2'd0);
    assign wr_data_ready = (wr_state_cs == WRITEDATA) && WREADY;

    // State register
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            wr_state_cs <= IDLE;
        else
            wr_state_cs <= wr_state_ns;
    end

    // Next-state logic
    always @(*) begin
        wr_state_ns = wr_state_cs;
        case (wr_state_cs)
            IDLE:          if (write_accept)      wr_state_ns = WRITEREQUEST;
            WRITEREQUEST:  if (AWREADY)           wr_state_ns = WRITEDATA;
            WRITEDATA:     if (w_fire && WLAST)   wr_state_ns = IDLE;
            default:                              wr_state_ns = IDLE;
        endcase
    end

    // ------------------------------------------------------------------
    // Sticky status. Any non-OKAY RRESP, an early or missing RLAST, or a
    // write SLVERR/DECERR sets ResponseError; the first code is kept.
    // ------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ResponseError <= 1'b0;
            ResponseCode  <= AXI_RESP_OKAY;
        end else if ((read_accept && rd_idle && wr_idle) || (write_accept && wr_idle && rd_idle)) begin
            ResponseError <= 1'b0;
            ResponseCode  <= AXI_RESP_OKAY;
        end else if (read_beat_fire || b_fire) begin
            // a read beat and a B can now come in the same cycle
            if (!ResponseError) ResponseCode <= read_beat_fire ? RRESP : BRESP;
            ResponseError <= ResponseError |
                             (read_beat_fire && (rresp_bad || early_last || missing_last)) |
                             (b_fire && BRESP[1]);
        end
    end

    // Writes: busy from acceptance until the last B. Reads: from acceptance
    // until the last outstanding burst ends.
    assign BusStall = write_accept || (wr_state_cs != IDLE) || !wr_idle ||
                      read_accept || !rd_idle;

    // ------------------------------------------------------------------
    // AXI channel outputs
    // ------------------------------------------------------------------
    always @(*) begin
        ARID    = 4'd0;
        ARADDR  = read_addr_r;
        ARLEN   = read_addr_beats_r - 8'd1;
        ARSIZE  = 3'd2;                       // 4 bytes per beat
        ARBURST = 2'b01;                      // INCR
        ARVALID = read_addr_pending_r;
        RREADY  = !rd_idle;
    end

    always @(*) begin
        AWID    = 4'd0;
        AWADDR  = 32'd0;
        AWLEN   = 8'd0;
        AWSIZE  = 3'd0;
        AWBURST = 2'b00;
        AWVALID = 1'b0;
        WDATA   = 32'd0;
        WSTRB   = 4'd0;
        WLAST   = 1'b0;
        WVALID  = 1'b0;
        BREADY  = !wr_idle;
        case (wr_state_cs)
            WRITEREQUEST: begin
                AWADDR  = write_addr_r;
                AWLEN   = write_beats_r - 8'd1;
                AWSIZE  = 3'd2;
                AWBURST = 2'b01;
                AWVALID = 1'b1;
                WSTRB   = wr_strb;            // first beat, already presented
            end
            WRITEDATA: begin
                AWSIZE  = 3'd2;
                WDATA   = wr_data;
                WSTRB   = wr_strb;
                WLAST   = write_last_beat;
                WVALID  = wr_data_valid;
            end
            default: begin
            end
        endcase
    end

    // ------------------------------------------------------------------
    // Request contract checks (simulation only; no runtime protection)
    // ------------------------------------------------------------------
`ifndef SYNTHESIS
    // 1 <= beats <= 255, word aligned, inside one 4 KiB page.
    function burst_legal;
        input [31:0] addr;
        input [7:0]  beats;
        begin
            burst_legal = (beats != 8'd0) && (addr[1:0] == 2'b00) &&
                          ({1'b0, addr[11:0]} + {3'b000, beats, 2'b00} <= 13'd4096);
        end
    endfunction

    reg        wr_cmd_wait_r, wr_data_wait_r;
    reg [39:0] wr_cmd_prev_r;
    reg [36:0] wr_data_prev_r;

    always @(posedge clk) begin
        if (rst_n) begin
            if (read_accept && !burst_legal(rd_req_byte_addr, req_beats))
                $error("AXI master: illegal read burst %h, %0d beats", rd_req_byte_addr, req_beats);
            if (write_accept && !burst_legal(wr_cmd_byte_addr, wr_cmd_beat_count))
                $error("AXI master: illegal write burst %h, %0d beats", wr_cmd_byte_addr, wr_cmd_beat_count);
            if (wr_cmd_wait_r && !(wr_cmd_valid && {wr_cmd_byte_addr, wr_cmd_beat_count} == wr_cmd_prev_r))
                $error("AXI master: write command changed while stalled");
            if (wr_data_wait_r && !(wr_data_valid && {wr_data, wr_strb, wr_last} == wr_data_prev_r))
                $error("AXI master: write data changed while stalled");
            if (wr_data_valid && wr_data_ready && (wr_last != write_last_beat))
                $error("AXI master: wr_last disagrees with the command length");
        end
        wr_cmd_wait_r  <= rst_n && wr_cmd_valid && !wr_cmd_ready;
        wr_cmd_prev_r  <= {wr_cmd_byte_addr, wr_cmd_beat_count};
        wr_data_wait_r <= rst_n && wr_data_valid && !wr_data_ready && (wr_state_cs == WRITEDATA);
        wr_data_prev_r <= {wr_data, wr_strb, wr_last};
    end
`endif
endmodule
