`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: NPU_TileReader
// Description: 2-D read DMA of the final project NPU. Reads ROWS rows of LEN
// bytes (row r at addr + r * STRIDE, any byte alignment) through the shared
// AXI master and emits them as 4-byte groups, row by row:
//   row r < ROWS        groups 0 .. GROUPS - 1: bytes 4g .. 4g + 3 of the
//                       row, zero past LEN (pads a row to the buffer's k / n
//                       multiple of 16)
//   ROWS <= r < ROWS_PAD all-zero groups (zero padding rows)
//
//   issue    segments: the whole tile when STRIDE = 0 or LEN (dense, one
//            contiguous range), else one per row. A segment is read in
//            aligned bursts that never cross a 256-byte boundary (so never a
//            4 KiB page), at most 64 beats; a burst is requested only when
//            the beat FIFO has room for it (credits), so up to two bursts
//            stay in flight (AXI master) and the response side never drops a
//            beat (RREADY is always high there).
//   receive  beats -> FIFO -> trim (head bytes before the segment, tail bytes
//            after it) -> byte gearbox (8 bytes) -> groups. The receive side
//            walks the same segment sequence as the issue side.
//
//   addr --> [issue: segment / burst split, credits] --> AXI master (AR)
//                                                           |
//   group <-- [gearbox] <-- [trim] <-- [beat FIFO] <-- R beats
//
// Contract
//   1. Work: 1 <= ROWS <= ROWS_PAD, 1 <= LEN <= 4 * GROUPS; STRIDE = 0 means
//      dense (LEN). The caller checks the address range.
//   2. Acceptance: start is a one-cycle pulse while busy is low; it samples
//      every cfg_* input.
//   3. Stability: rd_req_byte_addr / rd_req_beat_count hold while
//      rd_req_valid && !rd_req_ready.
//   4. Timing: at most one group per cycle; g_hold stops the groups (the
//      gearbox and the beat FIFO fill, then the credits stop the bursts;
//      no beat is dropped). A group emitted before g_hold rose still comes.
//   5. Done: done pulses once, after the last group and once every burst has
//      ended; error / resp (sticky until the next start) report a burst with
//      a non-OKAY response or a wrong RLAST (its beats are still used).
//   6. Reset: back to idle.
//
// Author: final project NPU
// History: 2026-12-10  first version
//          2026-12-13  g_hold (the A write skid of NPU.v)
//////////////////////////////////////////////////////////////////////////////////


module NPU_TileReader #(
  parameter ROW_W   = 12,                       // rows / rows_pad width
  parameter LEN_W   = 12,                       // row length (bytes) width
  parameter G_W     = 10,                       // groups per row width
  parameter STR_W   = 24,                       // stride width
  parameter FIFO_AW = 7                         // beat FIFO: 128 words
) (
  // Global
  input                      clk,               // Rising-edge clock
  input                      rst_n,             // Active-low reset

  // Job
  input                      start,             // Pulse: read one tile
  input      [31:0]          cfg_addr,          // row 0, any alignment
  input      [ROW_W-1:0]     cfg_rows,          // ROWS
  input      [ROW_W-1:0]     cfg_rows_pad,      // ROWS_PAD
  input      [LEN_W-1:0]     cfg_len,           // LEN bytes per row
  input      [G_W-1:0]       cfg_groups,        // GROUPS per row
  input      [STR_W-1:0]     cfg_stride,        // bytes between rows, 0 = dense
  output                     busy,              // a tile is being read
  output reg                 done,              // Pulse: tile finished
  output reg                 error,             // sticky: a burst failed
  output reg [1:0]           resp,              // sticky: its RRESP

  // Group stream
  input                      g_hold,            // no group this cycle (the consumer is full)
  output reg                 g_valid,           // one group
  output reg [31:0]          g_data,            // bytes 4g .. 4g + 3 of the row
  output reg [ROW_W-1:0]     g_row,             // row r
  output reg [G_W-1:0]       g_idx,             // group g
  output reg                 g_row_last,        // g = GROUPS - 1
  output reg                 g_pad_row,         // r >= ROWS

  // AXI master: read requests
  output                     rd_req_valid,      // a burst is offered
  input                      rd_req_ready,      // the master takes it
  output     [31:0]          rd_req_byte_addr,  // aligned byte address
  output     [7:0]           rd_req_beat_count, // 1..64

  // AXI master: read responses
  input                      rd_payload_valid,  // one beat
  input      [31:0]          rd_payload_data,   // beat data
  input                      rd_burst_done,     // Pulse: a burst ended
  input                      rd_burst_error,    // with rd_burst_done
  input      [1:0]           rd_burst_resp_code,// with rd_burst_done
  input                      rd_idle            // no burst in flight
);
  localparam DEPTH    = 1 << FIFO_AW;
  localparam SEG_W    = ROW_W + LEN_W;          // dense segment bytes
  localparam [6:0] MAX_BEATS = 7'd64;

  // ---------------- job registers ----------------
  reg                  busy_r;
  reg [31:0]           addr_r;
  reg [ROW_W-1:0]      rows_r, rows_pad_r;
  reg [LEN_W-1:0]      len_r;
  reg [G_W-1:0]        groups_r;
  reg [STR_W-1:0]      stride_r;
  reg                  dense_r;
  reg [SEG_W-1:0]      seg_len_r;               // bytes of one segment

  assign busy = busy_r;

  // ---------------- issue side ----------------
  reg [31:0]           is_seg_addr_r;           // byte address of the segment
  reg [ROW_W-1:0]      is_segs_left_r;          // segments after the current one
  reg [29:0]           is_word_r;               // next word to request
  reg [SEG_W-1:0]      is_words_left_r;         // words of the segment left
  reg                  is_seg_load_r;           // set up the next segment
  reg [FIFO_AW+1:0]    reserved_r;              // FIFO words requested, not popped

  wire [6:0]           to_boundary  = MAX_BEATS - {1'b0, is_word_r[5:0]};
  wire [6:0]           burst_c      = (is_words_left_r < {{(SEG_W-7){1'b0}}, to_boundary}) ?
                                      is_words_left_r[6:0] : to_boundary;
  wire                 credit_c     = (reserved_r + {{(FIFO_AW-5){1'b0}}, burst_c}) <= DEPTH;
  // The burst length and the FIFO credit are registered (burst_r, credit_r)
  // and a request goes out the cycle after they are computed (calc_v_r), so
  // the boundary / length / credit arithmetic is off the request handshake
  // and the address registers' enables. calc_v_r is 1 only after a cycle
  // without a request and without a segment set-up: is_word_r and
  // is_words_left_r have not changed since, so burst_r is this cycle's
  // value, and reserved_r has only gone down (pops), so credit_r is safe.
  // A burst is up to 64 beats: the extra cycle per request costs ~nothing.
  reg  [6:0]           burst_r;
  reg                  credit_r, calc_v_r;
  wire [6:0]           burst_beats  = burst_r;
  wire                 credit_ok    = credit_r;
  wire [31:0]          is_seg_end   = is_seg_addr_r + {{(32-SEG_W){1'b0}}, seg_len_r} - 32'd1;

  assign rd_req_valid      = busy_r && !is_seg_load_r && calc_v_r && (is_words_left_r != 0) && credit_ok;
  assign rd_req_byte_addr  = {is_word_r, 2'b00};
  assign rd_req_beat_count = {1'b0, burst_beats};

  wire                 req_fire = rd_req_valid && rd_req_ready;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      burst_r  <= 7'd0;
      credit_r <= 1'b0;
      calc_v_r <= 1'b0;
    end
    else begin
      burst_r  <= burst_c;
      credit_r <= credit_c;
      calc_v_r <= busy_r && !is_seg_load_r && !req_fire;
    end
  end
`ifndef SYNTHESIS
  // simulation: a request's registered length / credit equal the live ones
  always @(posedge clk) if (rst_n && rd_req_valid && (burst_r !== burst_c || !credit_c))
    $display("TILEREADER REG MISMATCH t=%0t burst %0d/%0d credit %b", $time, burst_r, burst_c, credit_c);
`endif

  // ---------------- beat FIFO ----------------
  reg [31:0]           fifo [0:DEPTH-1];
  reg [FIFO_AW:0]      wp_r, rp_r;
  wire                 fifo_empty = (wp_r == rp_r);
  wire [31:0]          fifo_head  = fifo[rp_r[FIFO_AW-1:0]];
  wire                 pop;

  always @(posedge clk) begin
    if (rd_payload_valid) fifo[wp_r[FIFO_AW-1:0]] <= rd_payload_data;
  end

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      wp_r       <= {(FIFO_AW+1){1'b0}};
      rp_r       <= {(FIFO_AW+1){1'b0}};
      reserved_r <= {(FIFO_AW+2){1'b0}};
    end
    else begin
      if (rd_payload_valid) wp_r <= wp_r + 1'b1;
      if (pop)              rp_r <= rp_r + 1'b1;
      reserved_r <= reserved_r + (req_fire ? {{(FIFO_AW-5){1'b0}}, burst_beats} : {(FIFO_AW+2){1'b0}})
                               - {{(FIFO_AW+1){1'b0}}, pop};
    end
  end

  // ---------------- receive side: segment walk and trim ----------------
  reg [31:0]           rs_seg_addr_r;           // byte address of the segment
  reg [SEG_W-1:0]      rs_words_left_r;         // beats of the segment left
  reg                  rs_first_r;              // next beat is the segment's first
  reg [1:0]            rs_end_r;                // (segment end - 1) % 4
  reg                  rs_seg_load_r;

  wire [31:0]          rs_seg_end  = rs_seg_addr_r + {{(32-SEG_W){1'b0}}, seg_len_r} - 32'd1;
  wire [1:0]           trim_head   = rs_first_r ? rs_seg_addr_r[1:0] : 2'd0;
  wire                 trim_last   = (rs_words_left_r == {{(SEG_W-1){1'b0}}, 1'b1});
  wire [2:0]           trim_top    = trim_last ? ({1'b0, rs_end_r} + 3'd1) : 3'd4;   // bytes up to here
  wire [2:0]           chunk_n     = trim_top - {1'b0, trim_head};
  wire [31:0]          chunk_sh    = fifo_head >> (8 * trim_head);
  wire [31:0]          chunk_mask  = (chunk_n == 3'd4) ? 32'hffff_ffff : ((32'd1 << (8 * chunk_n)) - 32'd1);
  wire [31:0]          chunk       = chunk_sh & chunk_mask;
  wire                 chunk_ok    = !fifo_empty && !rs_seg_load_r && (rs_words_left_r != 0);

  // ---------------- gearbox and group emission ----------------
  reg [63:0]           gb_r;                    // bytes 0 .. cnt - 1 valid, rest zero
  reg [3:0]            cnt_r;
  reg [ROW_W-1:0]      row_r;
  reg [G_W-1:0]        idx_r;
  reg [LEN_W-1:0]      row_rem_r;               // data bytes of the row not emitted
  reg                  emit_done_r;             // every group emitted

  wire                 data_row  = (row_r < rows_r);
  wire [2:0]           need      = (row_rem_r >= 4) ? 3'd4 : row_rem_r[2:0];
  wire                 emit_data = busy_r && !emit_done_r && !g_hold && data_row && (row_rem_r != 0) &&
                                   ({1'b0, cnt_r} >= {2'b0, need});
  wire                 emit_zero = busy_r && !emit_done_r && !g_hold && (!data_row || (row_rem_r == 0));
  wire                 emit      = emit_data || emit_zero;
  wire [3:0]           drop      = emit_data ? {1'b0, need} : 4'd0;
  wire [3:0]           kept      = cnt_r - drop;
  assign               pop       = chunk_ok && (kept <= 4'd4);
  wire [31:0]          need_mask = (need == 3'd4) ? 32'hffff_ffff : ((32'd1 << (8 * need)) - 32'd1);
  wire                 last_grp  = (idx_r == groups_r - 1'b1);
  wire                 last_row  = (row_r == rows_pad_r - 1'b1);

  // ---------------- control ----------------
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      busy_r          <= 1'b0;
      done            <= 1'b0;
      error           <= 1'b0;
      resp            <= 2'd0;
      addr_r          <= 32'd0;
      rows_r          <= {ROW_W{1'b0}};
      rows_pad_r      <= {ROW_W{1'b0}};
      len_r           <= {LEN_W{1'b0}};
      groups_r        <= {G_W{1'b0}};
      stride_r        <= {STR_W{1'b0}};
      dense_r         <= 1'b0;
      seg_len_r       <= {SEG_W{1'b0}};
      is_seg_addr_r   <= 32'd0;
      is_segs_left_r  <= {ROW_W{1'b0}};
      is_word_r       <= 30'd0;
      is_words_left_r <= {SEG_W{1'b0}};
      is_seg_load_r   <= 1'b0;
      rs_seg_addr_r   <= 32'd0;
      rs_words_left_r <= {SEG_W{1'b0}};
      rs_first_r      <= 1'b0;
      rs_end_r        <= 2'd0;
      rs_seg_load_r   <= 1'b0;
      gb_r            <= 64'd0;
      cnt_r           <= 4'd0;
      row_r           <= {ROW_W{1'b0}};
      idx_r           <= {G_W{1'b0}};
      row_rem_r       <= {LEN_W{1'b0}};
      emit_done_r     <= 1'b0;
      g_valid         <= 1'b0;
      g_data          <= 32'd0;
      g_row           <= {ROW_W{1'b0}};
      g_idx           <= {G_W{1'b0}};
      g_row_last      <= 1'b0;
      g_pad_row       <= 1'b0;
    end
    else begin
      done    <= 1'b0;
      g_valid <= 1'b0;

      if (start && !busy_r) begin
        busy_r          <= 1'b1;
        error           <= 1'b0;
        resp            <= 2'd0;
        addr_r          <= cfg_addr;
        rows_r          <= cfg_rows;
        rows_pad_r      <= cfg_rows_pad;
        len_r           <= cfg_len;
        groups_r        <= cfg_groups;
        stride_r        <= cfg_stride;
        dense_r         <= (cfg_stride == 0) || (cfg_stride == {{(STR_W-LEN_W){1'b0}}, cfg_len});
        seg_len_r       <= ((cfg_stride == 0) || (cfg_stride == {{(STR_W-LEN_W){1'b0}}, cfg_len})) ?
                           cfg_rows * cfg_len : {{ROW_W{1'b0}}, cfg_len};
        is_seg_addr_r   <= cfg_addr;
        is_segs_left_r  <= ((cfg_stride == 0) || (cfg_stride == {{(STR_W-LEN_W){1'b0}}, cfg_len})) ?
                           {ROW_W{1'b0}} : cfg_rows - 1'b1;
        is_words_left_r <= {SEG_W{1'b0}};
        is_seg_load_r   <= 1'b1;
        rs_seg_addr_r   <= cfg_addr;
        rs_words_left_r <= {SEG_W{1'b0}};
        rs_seg_load_r   <= 1'b1;
        gb_r            <= 64'd0;
        cnt_r           <= 4'd0;
        row_r           <= {ROW_W{1'b0}};
        idx_r           <= {G_W{1'b0}};
        row_rem_r       <= cfg_len;
        emit_done_r     <= 1'b0;
      end
      else if (busy_r) begin
        // ---- issue: segment set-up, then bursts ----
        if (is_seg_load_r) begin
          is_seg_load_r   <= 1'b0;
          is_word_r       <= is_seg_addr_r[31:2];
          is_words_left_r <= is_seg_end[31:2] - is_seg_addr_r[31:2] + 1'b1;
        end
        else if (req_fire) begin
          is_word_r       <= is_word_r + {23'd0, burst_beats};
          is_words_left_r <= is_words_left_r - {{(SEG_W-7){1'b0}}, burst_beats};
          if ((is_words_left_r == {{(SEG_W-7){1'b0}}, burst_beats}) && (is_segs_left_r != 0)) begin
            is_seg_addr_r  <= is_seg_addr_r + {{(32-STR_W){1'b0}}, stride_r};
            is_seg_load_r  <= 1'b1;
            is_segs_left_r <= is_segs_left_r - 1'b1;
          end
        end

        // ---- receive: segment walk ----
        if (rs_seg_load_r) begin
          rs_seg_load_r   <= 1'b0;
          rs_words_left_r <= rs_seg_end[31:2] - rs_seg_addr_r[31:2] + 1'b1;
          rs_first_r      <= 1'b1;
          rs_end_r        <= rs_seg_end[1:0];
        end
        else if (pop) begin
          rs_first_r      <= 1'b0;
          rs_words_left_r <= rs_words_left_r - 1'b1;
          if (trim_last && !dense_r) begin
            rs_seg_addr_r <= rs_seg_addr_r + {{(32-STR_W){1'b0}}, stride_r};
            rs_seg_load_r <= 1'b1;
          end
        end

        // ---- gearbox: drop the emitted bytes, append the trimmed beat ----
        gb_r  <= (gb_r >> (8 * drop)) | (pop ? ({32'd0, chunk} << (8 * kept)) : 64'd0);
        cnt_r <= kept + (pop ? {1'b0, chunk_n} : 4'd0);

        // ---- groups ----
        if (emit) begin
          g_valid    <= 1'b1;
          g_data     <= emit_data ? (gb_r[31:0] & need_mask) : 32'd0;
          g_row      <= row_r;
          g_idx      <= idx_r;
          g_row_last <= last_grp;
          g_pad_row  <= !data_row;
          if (emit_data) begin
            row_rem_r <= row_rem_r - {{(LEN_W-3){1'b0}}, need};
          end
          if (last_grp) begin
            idx_r     <= {G_W{1'b0}};
            row_rem_r <= len_r;
            row_r     <= row_r + 1'b1;
            if (last_row) emit_done_r <= 1'b1;
          end
          else begin
            idx_r <= idx_r + 1'b1;
          end
        end

        if (rd_burst_done && rd_burst_error) begin
          error <= 1'b1;
          resp  <= rd_burst_resp_code;
        end

        // ---- end: every group out, every burst ended ----
        if (emit_done_r && rd_idle && !rd_req_valid && fifo_empty) begin
          busy_r <= 1'b0;
          done   <= 1'b1;
        end
      end
    end
  end
endmodule
