`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: NPU_TileLoader
// Description: Writes the group stream of NPU_TileReader into the buffers of
// NPU_GemmCore (layouts there) and computes the zero-point terms of a
// quantized matrix product
//   sum_k (a + oa)(b + ob) = sum_k a b + ob * rowsum_a[m] + oa * colsum_b[n]
//                            + K * oa * ob
// as R[m] = ob * rowsum_a[m] and CT[n] = oa * colsum_b[n] + kconst (kconst =
// K * oa * ob from the CPU). Mode, rows of the reader stream and groups:
//   | mode   | row  | group g         | buffer writes                        |
//   |--------|------|-----------------|--------------------------------------|
//   | A      | m    | k = 4g .. 4g+3  | A group m * 4KB + g; R[m] at row end  |
//   | B_NXK  | n    | k = 4g .. 4g+3  | B word (n/16) * 4KB + g, byte n % 16 |
//   |        |      |                 | of all 4 banks (byte i -> bank i);   |
//   |        |      |                 | CT[n] at row end                     |
//   | B_KXN  | k    | n = 4g .. 4g+3  | B bank k % 4, word (g/4) * 4KB + k/4,|
//   |        |      |                 | bytes 4(g%4) ..; column sums kept in |
//   |        |      |                 | the loader (row 0 sets), CT[4g ..]   |
//   |        |      |                 | written at the last row (scaled)     |
//   | Q      | n    | 0 bias, 1 mult, | Q channel n at the row's last group; |
//   |        |      | 2 shift, 3 -    | a 1-group row is a bias only         |
// Rows past the valid rows (zero padding) are written to B but add nothing
// to the sums. KB = K / 16 of the job.
//
// Contract
//   1. Work: the mapping above for every group. CT is only written (the
//      B_KXN column sums live in the loader's own LUTRAM), so a load never
//      reads CT and can run beside a drain that reads another CT slot.
//   2. Acceptance: start is a pulse; it samples the cfg_* inputs. Groups
//      come one per cycle at most, in reader order.
//   3. Stability: the cfg_* registers are held until the next start.
//   4. Timing: buffer writes 1 cycle after a group (sums: R 2, CT 2 / 3
//      cycles); idle is high 4 cycles after the last group. B_KXN: the
//      column sum of group g is read (LUTRAM, same cycle) and written at
//      t + 1, CT at t + 2 on the last row.
//   5. Valid: the *_we outputs.
//   6. Reset: clears the write enables.
//
// Author: final project NPU
// History: 2026-12-10  first version
//          2026-12-13  B_KXN column sums in the loader (no CT reads)
//////////////////////////////////////////////////////////////////////////////////


module NPU_TileLoader #(
  parameter ROW_W  = 12,                        // reader row width
  parameter G_W    = 10,                        // reader group width
  parameter KB_W   = 8,                         // K / 16 width
  parameter M_W    = 10,                        // R address width
  parameter A_AW   = 13,                        // A words (128-bit)
  parameter B_AW   = 11,                        // B weight rows
  parameter Q_AW   = 9,                         // Q words (4 channels)
  parameter CT_AW  = 7                          // CT words (4 channels)
) (
  // Global
  input                      clk,               // Rising-edge clock
  input                      rst_n,             // Active-low reset

  // Job
  input                      start,             // Pulse: a new load
  input      [1:0]           cfg_mode,          // 0 A, 1 B_NXK, 2 B_KXN, 3 Q
  input      [KB_W-1:0]      cfg_kb,            // K / 16
  input      [ROW_W-1:0]     cfg_rows,          // valid rows (not padding)
  input      signed [9:0]    cfg_oa,            // A offset (-zero point), -255..255
  input      signed [9:0]    cfg_ob,            // B offset, -255..255
  input      signed [31:0]   cfg_kconst,        // K * oa * ob
  output                     idle,              // no write pending

  // Group stream (NPU_TileReader)
  input                      g_valid,
  input      [31:0]          g_data,
  input      [ROW_W-1:0]     g_row,
  input      [G_W-1:0]       g_idx,
  input                      g_row_last,
  input                      g_pad_row,

  // GemmCore buffer writes
  output reg                 a_we,
  output reg [A_AW+1:0]      a_waddr,
  output reg [31:0]          a_wdata,
  output reg [3:0]           b_we,
  output reg [B_AW-3:0]      b_waddr,
  output reg [15:0]          b_wbe,
  output reg [4*128-1:0]     b_wdata,
  output reg                 q_we,
  output reg [Q_AW+1:0]      q_waddr,
  output reg [69:0]          q_wdata,
  output reg [3:0]           ct_we,
  output reg [CT_AW-1:0]     ct_waddr,
  output reg [4*32-1:0]      ct_wdata,
  output reg                 ct_rd_en,
  output reg [CT_AW-1:0]     ct_raddr,
  input      [4*32-1:0]      ct_rdata,
  output reg                 r_we,
  output reg [M_W-1:0]       r_waddr,
  output reg [31:0]          r_wdata
);
  localparam [1:0] MODE_A = 2'd0, MODE_NXK = 2'd1, MODE_KXN = 2'd2, MODE_Q = 2'd3;

  reg [1:0]            mode_r;
  reg [KB_W-1:0]       kb_r;
  reg [ROW_W-1:0]      rows_r;
  reg signed [9:0]     oa_r, ob_r;
  reg signed [31:0]    kconst_r;

  // running addresses
  reg [A_AW+1:0]       a_cnt_r;                 // A: groups written
  reg [B_AW-3:0]       nbase_r;                 // B_NXK: (n / 16) * 4KB
  reg [B_AW-3:0]       gbase_r;                 // B_KXN: (g / 4) * 4KB
  wire [B_AW-3:0]      kb4 = {kb_r, 2'b00};

  // byte sum of the group
  wire signed [9:0]    s4 = $signed(g_data[7:0]) + $signed(g_data[15:8]) +
                            $signed(g_data[23:16]) + $signed(g_data[31:24]);
  reg signed [31:0]    acc_r;                   // row sum so far (A, B_NXK)
  wire signed [31:0]   acc_row = acc_r + s4;

  // row-end sum pipeline (A -> R, B_NXK -> CT)
  reg                  rs_v_r;
  reg [ROW_W-1:0]      rs_row_r;
  reg signed [31:0]    rs_sum_r;

  // B_KXN column sums: ksum[g] = 4 x int32 of group g (LUTRAM); stage 1
  // holds the new sums (and, on the last row, the CT write follows)
  (* ram_style = "distributed" *) reg [127:0] ksum [0:(1<<CT_AW)-1];
  reg                  km_v_r, km2_v_r;
  reg [CT_AW-1:0]      km2_addr_r;
  reg [127:0]          km2_sum_r;
  reg [CT_AW-1:0]      km_addr_r;
  reg [127:0]          km_sum_r;
  reg                  km_last_r;
  wire [127:0]         ks_old = ksum[g_idx[CT_AW-1:0]];

  // Q assembly
  reg [31:0]           q_bias_r, q_mult_r;
  reg [5:0]            q_shift_r;

  assign idle = !rs_v_r && !km_v_r && !km2_v_r && !g_valid;

  // the new column sums of group g (row 0: the bytes alone)
  reg  [127:0]         ks_new;
  integer              ki;
  always @(*) begin
    for (ki = 0; ki < 4; ki = ki + 1)
      ks_new[32*ki +: 32] = ((g_row == {ROW_W{1'b0}}) ? 32'sd0 : $signed(ks_old[32*ki +: 32])) +
                            {{24{g_data[8*ki+7]}}, g_data[8*ki +: 8]};
  end

  always @(posedge clk) begin
    if (g_valid && !start && mode_r == MODE_KXN && !g_pad_row)
      ksum[g_idx[CT_AW-1:0]] <= ks_new;
  end

  integer              li;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      mode_r    <= MODE_A;
      kb_r      <= {KB_W{1'b0}};
      rows_r    <= {ROW_W{1'b0}};
      oa_r      <= 10'sd0;
      ob_r      <= 10'sd0;
      kconst_r  <= 32'sd0;
      a_cnt_r   <= {(A_AW+2){1'b0}};
      nbase_r   <= {(B_AW-2){1'b0}};
      gbase_r   <= {(B_AW-2){1'b0}};
      acc_r     <= 32'sd0;
      rs_v_r    <= 1'b0;
      rs_row_r  <= {ROW_W{1'b0}};
      rs_sum_r  <= 32'sd0;
      km_v_r    <= 1'b0;
      km_addr_r <= {CT_AW{1'b0}};
      km_sum_r  <= 128'd0;
      km_last_r <= 1'b0;
      km2_v_r   <= 1'b0;
      km2_addr_r <= {CT_AW{1'b0}};
      km2_sum_r <= 128'd0;
      q_bias_r  <= 32'd0;
      q_mult_r  <= 32'd0;
      q_shift_r <= 6'd0;
      a_we      <= 1'b0;
      b_we      <= 4'd0;
      q_we      <= 1'b0;
      ct_we     <= 4'd0;
      ct_rd_en  <= 1'b0;                       // never reads CT (kept for the port)
      ct_raddr  <= {CT_AW{1'b0}};
      r_we      <= 1'b0;
    end
    else begin
      a_we     <= 1'b0;
      b_we     <= 4'd0;
      q_we     <= 1'b0;
      ct_we    <= 4'd0;
      ct_rd_en <= 1'b0;
      r_we     <= 1'b0;
      rs_v_r   <= 1'b0;
      km_v_r   <= 1'b0;
      km2_v_r  <= km_v_r && km_last_r;           // the last row: CT write next
      km2_addr_r  <= km_addr_r;
      km2_sum_r   <= km_sum_r;

      if (start) begin
        mode_r   <= cfg_mode;
        kb_r     <= cfg_kb;
        rows_r   <= cfg_rows;
        oa_r     <= cfg_oa;
        ob_r     <= cfg_ob;
        kconst_r <= cfg_kconst;
        a_cnt_r  <= {(A_AW+2){1'b0}};
        nbase_r  <= {(B_AW-2){1'b0}};
        gbase_r  <= {(B_AW-2){1'b0}};
        acc_r    <= 32'sd0;
      end
      else if (g_valid) begin
        // ---- row sums (A, B_NXK) ----
        if (g_row_last) begin
          acc_r    <= 32'sd0;
          rs_v_r   <= !g_pad_row && (mode_r == MODE_A || mode_r == MODE_NXK);
          rs_row_r <= g_row;
          rs_sum_r <= acc_row;
        end
        else begin
          acc_r <= acc_row;
        end

        case (mode_r)
          MODE_A: begin
            a_we    <= 1'b1;
            a_waddr <= a_cnt_r;
            a_wdata <= g_data;
            a_cnt_r <= a_cnt_r + 1'b1;
          end
          MODE_NXK: begin
            b_we    <= 4'hf;
            b_waddr <= nbase_r + g_idx[B_AW-3:0];
            b_wbe   <= 16'd1 << g_row[3:0];
            for (li = 0; li < 4; li = li + 1)
              b_wdata[128*li +: 128] <= {16{g_data[8*li +: 8]}};
            if (g_row_last && g_row[3:0] == 4'hf) nbase_r <= nbase_r + kb4;
          end
          MODE_KXN: begin
            b_we    <= 4'd1 << g_row[1:0];
            b_waddr <= gbase_r + g_row[B_AW-1:2];
            b_wbe   <= 16'h000f << {g_idx[1:0], 2'b00};
            for (li = 0; li < 4; li = li + 1)
              b_wdata[128*li +: 128] <= {4{g_data}};
            if (g_row_last)            gbase_r <= {(B_AW-2){1'b0}};
            else if (g_idx[1:0] == 2'd3) gbase_r <= gbase_r + kb4;
            // column sums (ksum, above); the last row goes on to CT
            if (!g_pad_row) begin
              km_v_r     <= 1'b1;
              km_addr_r  <= g_idx[CT_AW-1:0];
              km_sum_r   <= ks_new;
              km_last_r  <= (g_row == rows_r - 1'b1);
            end
          end
          default: begin                        // MODE_Q
            if (g_idx[1:0] == 2'd0) q_bias_r <= g_data;
            if (g_idx[1:0] == 2'd1) q_mult_r <= g_data;
            if (g_idx[1:0] == 2'd2) q_shift_r <= g_data[5:0];
            if (g_row_last) begin
              q_we    <= !g_pad_row;
              q_waddr <= g_row[Q_AW+1:0];
              q_wdata <= (g_idx == 0) ? {6'd0, 32'd0, g_data} : {q_shift_r, q_mult_r, q_bias_r};
            end
          end
        endcase
      end

      // ---- row-end terms: R[m] = ob * rowsum, CT[n] = oa * colsum + kconst ----
      if (rs_v_r) begin
        if (mode_r == MODE_A) begin
          r_we    <= 1'b1;
          r_waddr <= rs_row_r[M_W-1:0];
          r_wdata <= ob_r * $signed(rs_sum_r[21:0]);
        end
        else begin
          ct_we    <= 4'd1 << rs_row_r[1:0];
          ct_waddr <= rs_row_r[CT_AW+1:2];
          for (li = 0; li < 4; li = li + 1)
            ct_wdata[32*li +: 32] <= oa_r * $signed(rs_sum_r[21:0]) + kconst_r;
        end
      end

      // ---- B_KXN: CT[g] = oa * colsum + kconst after the last row ----
      if (km2_v_r) begin
        ct_we    <= 4'hf;
        ct_waddr <= km2_addr_r;
        for (li = 0; li < 4; li = li + 1)
          ct_wdata[32*li +: 32] <= oa_r * $signed(km2_sum_r[32*li +: 22]) + kconst_r;
      end
    end
  end
endmodule
