`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: NPU_GemmSeq
// Description: Control of NPU_GemmCore for one tile set already in the buffers:
//   C[m][n] (+)= sum_k A[m][k] * B[k][n],  m < M, k < KPAD = 16 * KB, n < 16 * NB
// (KB: A / B words of 16 bytes per row; the loaders pad K to KPAD with zeros)
// then, if drain_en, the requantized int8 C row by row through the PPU. The
// drain has its own FSM: the stream hands the finished C over to it (when
// it is free) and ends, so the next tile set may stream while this one
// drains (NPU_GemmCore keeps the two apart in its C halves).
//
// Blocks (nb outer, k0 inner): block (k0, nb) uses the ROWS x 16 weight block
// B[k0 .. k0+ROWS-1][16nb .. 16nb+15] and streams the M rows of A[.][k0 ..],
// k0 = 0, ROWS, 2 ROWS, .. < KPAD. B row k of column block nb is B buffer row
// nb * KPAD + k; rows k >= KPAD (ROWS not dividing KPAD) are zero (b_zero).
// The A row of block k0 starts at byte k0 % 16 of word k0 / 16 (a_phase =
// (k0 % 16) / 4; 0 when ROWS = 16).
//
//   PRELOAD FSM (weights of block pb into the PE shadow registers)
//   | State   | Work                             | Event -> next              |
//   |---------|----------------------------------|----------------------------|
//   | PL_IDLE | wait until the shadow registers  | pb < blocks and (pb == 0   |
//   |         | of the previous block are free   | or gap >= GAP) -> PL_LOAD  |
//   | PL_LOAD | read B rows ROWS-1 .. 0 of pb    | last read -> PL_FULL       |
//   | PL_FULL | hold until the stream takes it   | stream starts -> PL_IDLE   |
//
//   STREAM FSM (rows of A through the array)
//   | State    | Work                            | Event -> next              |
//   |----------|---------------------------------|----------------------------|
//   | ST_IDLE  | wait for a job                  | start -> ST_WAIT           |
//   | ST_WAIT  | wait for block b's weights      | PL_FULL -> ST_RUN          |
//   | ST_RUN   | read A row m, tag it for C      | last row: more blocks ->   |
//   |          |                                 | next block's row 0 if its  |
//   |          |                                 | weights are PL_FULL, else  |
//   |          |                                 | ST_WAIT; last block ->     |
//   |          |                                 | ST_FLUSH                   |
//   | ST_FLUSH | let the last rows reach C       | FLUSH cycles -> ST_HAND    |
//   |          |                                 | (or ST_DONE)               |
//   | ST_HAND  | wait for the drain FSM and      | d_free -> ST_DONE (hand    |
//   |          | dr_free, hand the drain over    | pulse)                     |
//   | ST_DONE  | finished pulse                  | -> ST_IDLE                 |
//
//   DRAIN FSM (M and NB taken at the hand-over)
//   | State    | Work                            | Event -> next              |
//   |----------|---------------------------------|----------------------------|
//   | D_IDLE   | wait for a hand-over            | hand -> D_RUN              |
//   | D_RUN    | issue (row, 4-column group) to  | last group -> D_IDLE       |
//   |          | the PPU when dr_ready           | (d_end pulse)              |
//
// GAP: the shadow registers of block b + 1 may change only after every PE
// has switched to block b. Block b's first row is read at cycle t; its
// a_first reaches the last PE at edge t + 2 + (ROWS - 1) + (PAIRS - 1), and
// the first shift of the next preload (read at cycle p) lands at edge p + 1,
// so p >= t + ROWS + PAIRS. Hence a block costs max(M, ROWS + PAIRS + 1 +
// ROWS) cycles (see the array note in NPU_PEArray).
//
// Contract
//   1. Work: as above; the buffers must hold A, B and the quant params.
//   2. Acceptance: start is a pulse while busy is low; the config inputs are
//      sampled with it. M >= 1, KB >= 1, NB >= 1.
//   3. Stability: the buffers must not change while busy.
//   4. Timing: one A row or one B row read per cycle; drain issues one
//      group per cycle while dr_ready.
//   5. Done: finished pulses once, after the flush and the hand-over of the
//      drain (d_busy tells the drain is still issuing; d_end pulses after
//      its last issue).
//   6. Reset: back to idle.
//
// Author: final project NPU
// History: 2026-12-10  first version
//          2026-12-10  dr_m (row of the drain issue)
//          2026-12-12  separate drain FSM, hand-over (drain behind the next
//                      tile set)
//          2026-12-17  take the next block on the last row (no ST_WAIT
//                      cycle between blocks when its weights are ready)
//          2026-12-18  blocks by (k0, nb) instead of a block number: ROWS
//                      need not be 16 (a_phase, b_zero)
//////////////////////////////////////////////////////////////////////////////////


module NPU_GemmSeq #(
  parameter ROWS   = 16,                        // array rows (k per block)
  parameter PAIRS  = 8,                         // array pair columns (n / 2)
  parameter M_W    = 10,                        // M width
  parameter KB_W   = 8,                         // KB width
  parameter NB_W   = 8,                         // NB width
  parameter A_AW   = 13,                        // A buffer address (128-bit words)
  parameter B_AW   = 11,                        // B buffer address (128-bit words)
  parameter C_AW   = 10,                        // C buffer address (512-bit words)
  parameter Q_AW   = 9                          // quant param address (4 channels)
) (
  // Global
  input                     clk,                // Rising-edge clock
  input                     rst_n,              // Active-low reset

  // Job
  input                     start,              // Pulse: run one tile set
  input      [M_W-1:0]      cfg_m,              // M rows
  input      [KB_W-1:0]     cfg_kb,             // K / 16
  input      [NB_W-1:0]     cfg_nb,             // N / 16
  input                     cfg_init,           // first k tile: C = A * B
  input                     cfg_drain,          // last k tile: requantize C
  input      [A_AW-1:0]     cfg_abase,          // A word of row 0, block 0
  output                    busy,               // a job runs
  output reg                finished,           // Pulse: all reads / issues done

  // A buffer read (one row of one k block)
  output reg                a_rd_en,            // read A
  output reg [A_AW-1:0]     a_rd_addr,          // m * KB + kb
  output reg                a_first,            // first row of a block
  output reg [1:0]          a_phase,            // the row starts at byte 4 * a_phase of the word

  // B buffer read (one weight row)
  output reg                b_rd_en,            // read B (preload)
  output reg [B_AW-1:0]     b_rd_addr,          // nb * KPAD + k0 + ROWS - 1 - s
  output reg                b_zero,             // with b_rd_en: the row is past KPAD (weights 0)

  // C tag of the A row read now
  output reg                tag_valid,          // a real row
  output reg                tag_init,           // write C instead of adding
  output reg [C_AW-1:0]     tag_caddr,          // m * NB + nb

  // Drain
  input                     dr_free,            // the output path may take a new drain
  output reg                hand,               // Pulse: the drain is handed over
  output                    d_busy,             // the drain FSM issues
  output reg                d_end,              // Pulse: the drain's last issue
  input                     dr_ready,           // room in the PPU / out FIFO
  output reg                dr_valid,           // issue one 4-column group
  output reg [C_AW-1:0]     dr_caddr,           // m * NB + nb
  output reg [M_W-1:0]      dr_m,               // m
  output reg [1:0]          dr_group,           // columns 4g .. 4g + 3
  output reg [Q_AW-1:0]     dr_qaddr            // nb * 4 + g
);
  localparam GAP   = ROWS + PAIRS;              // cycles from a block's first row
  localparam PS_W  = (ROWS <= 2) ? 1 : $clog2(ROWS);
  localparam K_W   = KB_W + 4;                  // k0, KPAD
  localparam FLUSH = ROWS + PAIRS + 8;          // last row read -> its C write

  localparam [1:0] PL_IDLE = 2'd0,
                   PL_LOAD = 2'd1,
                   PL_FULL = 2'd2;

  localparam [2:0] ST_IDLE  = 3'd0,
                   ST_WAIT  = 3'd1,
                   ST_RUN   = 3'd2,
                   ST_FLUSH = 3'd3,
                   ST_HAND  = 3'd4,
                   ST_DONE  = 3'd5;

  localparam       D_IDLE   = 1'b0,
                   D_RUN    = 1'b1;

  reg [1:0]          pl_cs, pl_ns;
  reg [2:0]          st_cs, st_ns;
  reg                dr_cs, dr_ns;

  // job config
  reg [M_W-1:0]      m_cnt_r;
  reg [KB_W-1:0]     kb_cnt_r;
  reg [NB_W-1:0]     nb_cnt_r;
  reg                init_r;
  reg                drain_r;
  reg [K_W-1:0]      kpad_r;                    // 16 * KB

  // preload: block (pk0, pnb), the next one the stream takes
  reg [K_W-1:0]      pk0_r;
  reg [NB_W-1:0]     pnb_r;
  reg [B_AW-1:0]     pbase_r;                   // pnb * KPAD
  reg                pfirst_r;                  // no block taken yet
  reg                pdone_r;                   // every block taken
  reg [PS_W-1:0]     ps_r;                      // weight row step 0 .. ROWS-1
  reg [7:0]          gap_r;                     // cycles since the last block's first row
  wire [K_W-1:0]     pk     = pk0_r + (ROWS - 1 - ps_r);   // the B row this step reads
  wire               p_lastk = (pk0_r + ROWS >= kpad_r);

  // stream: block (k0, nb)
  reg [K_W-1:0]      k0_r;
  reg [NB_W-1:0]     nb_r;
  reg [M_W-1:0]      m_r;
  reg [A_AW-1:0]     a_base_r;                  // abase + m * KB
  reg [A_AW-1:0]     abase_r;                   // the job's first A word
  reg [C_AW-1:0]     c_base_r;                  // m * NB
  reg [7:0]          flush_r;

  // drain (its own M / NB)
  reg [M_W-1:0]      d_mcnt_r;
  reg [NB_W-1:0]     d_nbcnt_r;
  reg [C_AW-1:0]     d_caddr_r;
  reg [NB_W-1:0]     d_nb_r;
  reg [1:0]          d_g_r;
  reg [M_W-1:0]      d_m_r;

  wire               st_take;                   // stream takes the preloaded block
  wire               run_last_row;
  wire               last_block;
  wire               d_last;
  wire               d_take;                    // hand-over in this cycle
  wire               pl_may_load;

  assign busy         = (st_cs != ST_IDLE);
  assign run_last_row = (st_cs == ST_RUN) && (m_r == m_cnt_r - 1'b1);
  assign last_block   = (k0_r + ROWS >= kpad_r) && (nb_r == nb_cnt_r - 1'b1);
  assign st_take      = ((st_cs == ST_WAIT) || (run_last_row && !last_block)) && (pl_cs == PL_FULL);
  assign d_last       = (d_m_r == d_mcnt_r - 1'b1) && (d_nb_r == d_nbcnt_r - 1'b1) && (d_g_r == 2'd3);
  assign d_take       = (st_cs == ST_HAND) && (dr_cs == D_IDLE) && dr_free;
  assign d_busy       = (dr_cs == D_RUN);
  assign pl_may_load  = (st_cs != ST_IDLE) && (st_cs != ST_FLUSH) && (st_cs != ST_HAND) &&
                        (st_cs != ST_DONE) && !pdone_r &&
                        (pfirst_r || (gap_r >= GAP));   // gap from the previous block's first row

  // ---------------- PRELOAD FSM ----------------
  always @(*) begin
    pl_ns = pl_cs;
    case (pl_cs)
      PL_IDLE: begin
        if (pl_may_load) pl_ns = PL_LOAD;
        else             pl_ns = PL_IDLE;
      end
      PL_LOAD: begin
        if (ps_r == ROWS - 1) pl_ns = PL_FULL;
        else               pl_ns = PL_LOAD;
      end
      PL_FULL: begin
        if (st_take) pl_ns = PL_IDLE;
        else         pl_ns = PL_FULL;
      end
      default: pl_ns = PL_IDLE;
    endcase
  end

  // ---------------- STREAM FSM ----------------
  always @(*) begin
    st_ns = st_cs;
    case (st_cs)
      ST_IDLE: begin
        if (start) st_ns = ST_WAIT;
        else       st_ns = ST_IDLE;
      end
      ST_WAIT: begin
        if (st_take) st_ns = ST_RUN;
        else         st_ns = ST_WAIT;
      end
      ST_RUN: begin
        if (run_last_row && last_block) st_ns = ST_FLUSH;
        else if (run_last_row && !st_take) st_ns = ST_WAIT;   // else straight on to the next block
        else                            st_ns = ST_RUN;
      end
      ST_FLUSH: begin
        if (flush_r == FLUSH - 1 && drain_r) st_ns = ST_HAND;
        else if (flush_r == FLUSH - 1)       st_ns = ST_DONE;
        else                                 st_ns = ST_FLUSH;
      end
      ST_HAND: begin
        if (d_take) st_ns = ST_DONE;
        else        st_ns = ST_HAND;
      end
      ST_DONE: st_ns = ST_IDLE;
      default: st_ns = ST_IDLE;
    endcase
  end

  // ---------------- DRAIN FSM ----------------
  always @(*) begin
    dr_ns = dr_cs;
    case (dr_cs)
      D_IDLE:  if (d_take)              dr_ns = D_RUN;
      D_RUN:   if (dr_ready && d_last)  dr_ns = D_IDLE;
      default:                          dr_ns = D_IDLE;
    endcase
  end

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      pl_cs <= PL_IDLE;
      st_cs <= ST_IDLE;
      dr_cs <= D_IDLE;
    end
    else begin
      pl_cs <= pl_ns;
      st_cs <= st_ns;
      dr_cs <= dr_ns;
    end
  end

  // ---------------- config ----------------
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      m_cnt_r  <= {M_W{1'b0}};
      kb_cnt_r <= {KB_W{1'b0}};
      nb_cnt_r <= {NB_W{1'b0}};
      init_r   <= 1'b0;
      drain_r  <= 1'b0;
      kpad_r   <= {K_W{1'b0}};
      abase_r  <= {A_AW{1'b0}};
    end
    else if (st_cs == ST_IDLE && start) begin
      abase_r  <= cfg_abase;
      m_cnt_r  <= cfg_m;
      kb_cnt_r <= cfg_kb;
      nb_cnt_r <= cfg_nb;
      init_r   <= cfg_init;
      drain_r  <= cfg_drain;
      kpad_r   <= {cfg_kb, 4'b0000};
    end
  end

  // ---------------- preload counters and B reads ----------------
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      pk0_r     <= {K_W{1'b0}};
      pnb_r     <= {NB_W{1'b0}};
      pbase_r   <= {B_AW{1'b0}};
      pfirst_r  <= 1'b1;
      pdone_r   <= 1'b0;
      ps_r      <= {PS_W{1'b0}};
      gap_r     <= 8'd0;
      b_rd_en   <= 1'b0;
      b_rd_addr <= {B_AW{1'b0}};
      b_zero    <= 1'b0;
    end
    else begin
      // gap: cycles since the streamed block's first row
      if (st_take)              gap_r <= 8'd0;
      else if (gap_r != 8'hff)  gap_r <= gap_r + 8'd1;

      if (st_cs == ST_IDLE && start) begin
        pk0_r    <= {K_W{1'b0}};
        pnb_r    <= {NB_W{1'b0}};
        pbase_r  <= {B_AW{1'b0}};
        pfirst_r <= 1'b1;
        pdone_r  <= 1'b0;
      end
      else if (st_take) begin                   // the next block to preload
        pfirst_r <= 1'b0;
        if (p_lastk) begin
          pk0_r   <= {K_W{1'b0}};
          pnb_r   <= pnb_r + 1'b1;
          pbase_r <= pbase_r + kpad_r[B_AW-1:0];
          if (pnb_r == nb_cnt_r - 1'b1) pdone_r <= 1'b1;
        end
        else begin
          pk0_r <= pk0_r + ROWS;
        end
      end

      if (pl_cs == PL_LOAD) begin
        ps_r      <= ps_r + 1'b1;
        b_rd_en   <= 1'b1;
        b_rd_addr <= pbase_r + pk[B_AW-1:0];      // last weight row first
        b_zero    <= (ROWS % 16 != 0) && (pk >= kpad_r);
      end
      else begin
        ps_r    <= {PS_W{1'b0}};
        b_rd_en <= 1'b0;
        b_zero  <= 1'b0;
      end
    end
  end

  // ---------------- stream counters, A reads, C tags ----------------
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      k0_r      <= {K_W{1'b0}};
      nb_r      <= {NB_W{1'b0}};
      m_r       <= {M_W{1'b0}};
      a_base_r  <= {A_AW{1'b0}};
      c_base_r  <= {C_AW{1'b0}};
      flush_r   <= 8'd0;
      a_rd_en   <= 1'b0;
      a_rd_addr <= {A_AW{1'b0}};
      a_first   <= 1'b0;
      a_phase   <= 2'd0;
      tag_valid <= 1'b0;
      tag_init  <= 1'b0;
      tag_caddr <= {C_AW{1'b0}};
    end
    else begin
      a_rd_en   <= 1'b0;
      a_first   <= 1'b0;
      tag_valid <= 1'b0;
      if (st_cs == ST_IDLE && start) begin
        k0_r <= {K_W{1'b0}};
        nb_r <= {NB_W{1'b0}};
      end
      if (st_cs == ST_RUN) begin
        a_rd_en   <= 1'b1;
        a_rd_addr <= a_base_r + k0_r[K_W-1:4];
        a_phase   <= k0_r[3:2];
        a_first   <= (m_r == {M_W{1'b0}});
        tag_valid <= 1'b1;
        tag_init  <= init_r && (k0_r == {K_W{1'b0}});
        tag_caddr <= c_base_r + nb_r;
        m_r       <= m_r + 1'b1;
        a_base_r  <= a_base_r + kb_cnt_r;
        c_base_r  <= c_base_r + nb_cnt_r;
        if (run_last_row) begin
          if (k0_r + ROWS >= kpad_r) begin
            k0_r <= {K_W{1'b0}};
            nb_r <= nb_r + 1'b1;
          end
          else begin
            k0_r <= k0_r + ROWS;
          end
        end
      end
      if (st_take) begin                        // after the row step: wins on a last row
        m_r      <= {M_W{1'b0}};
        a_base_r <= abase_r;
        c_base_r <= {C_AW{1'b0}};
      end
      if (st_cs == ST_FLUSH) flush_r <= flush_r + 8'd1;
      else                   flush_r <= 8'd0;
    end
  end

  // ---------------- drain issue ----------------
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      d_mcnt_r  <= {M_W{1'b0}};
      d_nbcnt_r <= {NB_W{1'b0}};
      hand      <= 1'b0;
      d_end     <= 1'b0;
      d_caddr_r <= {C_AW{1'b0}};
      d_nb_r    <= {NB_W{1'b0}};
      d_g_r     <= 2'd0;
      d_m_r     <= {M_W{1'b0}};
      dr_valid  <= 1'b0;
      dr_caddr  <= {C_AW{1'b0}};
      dr_m      <= {M_W{1'b0}};
      dr_group  <= 2'd0;
      dr_qaddr  <= {Q_AW{1'b0}};
      finished  <= 1'b0;
    end
    else begin
      dr_valid <= 1'b0;
      finished <= (st_cs == ST_DONE);
      hand     <= d_take;
      d_end    <= (dr_cs == D_RUN) && dr_ready && d_last;
      if (d_take) begin
        d_mcnt_r  <= m_cnt_r;
        d_nbcnt_r <= nb_cnt_r;
        d_caddr_r <= {C_AW{1'b0}};
        d_nb_r    <= {NB_W{1'b0}};
        d_g_r     <= 2'd0;
        d_m_r     <= {M_W{1'b0}};
      end
      else if (dr_cs == D_RUN && dr_ready) begin
        dr_valid <= 1'b1;
        dr_caddr <= d_caddr_r;
        dr_m     <= d_m_r;
        dr_group <= d_g_r;
        dr_qaddr <= {d_nb_r, d_g_r};
        d_g_r    <= d_g_r + 2'd1;
        if (d_g_r == 2'd3) begin
          d_caddr_r <= d_caddr_r + 1'b1;
          if (d_nb_r == d_nbcnt_r - 1'b1) begin
            d_nb_r <= {NB_W{1'b0}};
            d_m_r  <= d_m_r + 1'b1;
          end
          else begin
            d_nb_r <= d_nb_r + 1'b1;
          end
        end
      end
    end
  end
endmodule
