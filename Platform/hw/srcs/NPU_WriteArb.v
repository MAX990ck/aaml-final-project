`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: NPU_WriteArb
// Description: The NPU's two output writers (u_ow: GemmCore results, u_ow2:
// EwCore results) share one NPU_VectorWriter and the AXI write channels.
//   rows       one row (vector writer command) at a time, from the writer
//              that asked (alternating when both ask); a row is its owner's
//              from the command to the vector writer's done
//   responses  the write responses come in burst order: the owner of each
//              burst goes into a FIFO at its command and comes out with its
//              response; o*_idle: no burst of that writer unanswered
//
// Contract
//   1. A row's command, data and done go to / from its owner only.
//   2. o*_rsp_valid pulses once per burst of that writer, in order.
//   3. Reset: no row, no burst outstanding.
//
// Author: final project NPU
// History: 2026-12-18  from NPU.v
//////////////////////////////////////////////////////////////////////////////////


module NPU_WriteArb (
  input             clk,
  input             rst_n,
  // writer 1 (u_ow)
  input             o1_wcmd_valid,
  output            o1_wcmd_ready,
  input      [31:0] o1_wcmd_addr,
  input      [31:0] o1_wcmd_count,
  input             o1_wsrc_valid,
  output            o1_wsrc_ready,
  input      [31:0] o1_wsrc_data,
  input      [3:0]  o1_wsrc_keep,
  output            o1_wdone,
  output            o1_idle,
  output            o1_rsp_valid,
  // writer 2 (u_ow2)
  input             o2_wcmd_valid,
  output            o2_wcmd_ready,
  input      [31:0] o2_wcmd_addr,
  input      [31:0] o2_wcmd_count,
  input             o2_wsrc_valid,
  output            o2_wsrc_ready,
  input      [31:0] o2_wsrc_data,
  input      [3:0]  o2_wsrc_keep,
  output            o2_wdone,
  output            o2_idle,
  output            o2_rsp_valid,
  // the row's done had an illegal address (both writers)
  output            vw_illegal,
  // write bursts (AXI4_Master_Interface)
  output            wr_cmd_valid,
  input             wr_cmd_ready,
  output     [31:0] wr_cmd_byte_addr,
  output     [7:0]  wr_cmd_beat_count,
  output            wr_data_valid,
  input             wr_data_ready,
  output     [31:0] wr_data,
  output     [3:0]  wr_strb,
  output            wr_last,
  input             wr_rsp_valid
);
  wire         wcmd_valid, wcmd_ready, wsrc_valid, wsrc_ready;
  wire [31:0]  wcmd_addr, wcmd_count, wsrc_data;
  wire [3:0]   wsrc_keep;
  wire         vw_done;

  // ---- row arbiter: one row (vector writer command) at a time, from the
  // writer that asked (alternating when both ask); a row is its owner's
  // from the command to the writer's done
  reg          vw_act_r, vw_own_r, vw_last_r;
  wire         vw_pick = (o1_wcmd_valid && o2_wcmd_valid) ? !vw_last_r : o2_wcmd_valid;
  wire         vw_sel  = vw_act_r ? vw_own_r : vw_pick;
  assign wcmd_valid    = !vw_act_r && (vw_sel ? o2_wcmd_valid : o1_wcmd_valid);
  assign wcmd_addr     = vw_sel ? o2_wcmd_addr  : o1_wcmd_addr;
  assign wcmd_count    = vw_sel ? o2_wcmd_count : o1_wcmd_count;
  assign o1_wcmd_ready = !vw_act_r && !vw_sel && wcmd_ready;
  assign o2_wcmd_ready = !vw_act_r &&  vw_sel && wcmd_ready;
  assign wsrc_valid    = vw_act_r && (vw_own_r ? o2_wsrc_valid : o1_wsrc_valid);
  assign wsrc_data     = vw_own_r ? o2_wsrc_data : o1_wsrc_data;
  assign wsrc_keep     = vw_own_r ? o2_wsrc_keep : o1_wsrc_keep;
  assign o1_wsrc_ready = vw_act_r && !vw_own_r && wsrc_ready;
  assign o2_wsrc_ready = vw_act_r &&  vw_own_r && wsrc_ready;
  assign o1_wdone      = vw_done && !vw_own_r;
  assign o2_wdone      = vw_done &&  vw_own_r;

  // ---- write responses come in burst order: the owner of each burst goes
  // into a FIFO at its command and comes out with its response
  reg          wo_q [0:7];
  reg  [3:0]   wo_wp_r, wo_rp_r;
  reg  [3:0]   wo_n1_r, wo_n2_r;                 // bursts not yet answered, per writer
  wire         wo_push = wr_cmd_valid && wr_cmd_ready;
  wire         wo_own  = wo_q[wo_rp_r[2:0]];
  assign o1_rsp_valid  = wr_rsp_valid && !wo_own;
  assign o2_rsp_valid  = wr_rsp_valid &&  wo_own;
  assign o1_idle       = (wo_n1_r == 4'd0);
  assign o2_idle       = (wo_n2_r == 4'd0);

  always @(posedge clk) begin
      if (wo_push) wo_q[wo_wp_r[2:0]] <= vw_own_r;
  end

  always @(posedge clk or negedge rst_n) begin
      if (!rst_n) begin
          vw_act_r  <= 1'b0;
          vw_own_r  <= 1'b0;
          vw_last_r <= 1'b0;
          wo_wp_r   <= 4'd0;
          wo_rp_r   <= 4'd0;
          wo_n1_r   <= 4'd0;
          wo_n2_r   <= 4'd0;
      end
      else begin
          if (wcmd_valid && wcmd_ready) begin
              vw_act_r  <= 1'b1;
              vw_own_r  <= vw_sel;
              vw_last_r <= vw_sel;
          end
          else if (vw_done) begin
              vw_act_r  <= 1'b0;
          end
          if (wo_push)      wo_wp_r <= wo_wp_r + 1'b1;
          if (wr_rsp_valid) wo_rp_r <= wo_rp_r + 1'b1;
          wo_n1_r <= wo_n1_r + {3'd0, wo_push && !vw_own_r} - {3'd0, o1_rsp_valid};
          wo_n2_r <= wo_n2_r + {3'd0, wo_push &&  vw_own_r} - {3'd0, o2_rsp_valid};
      end
  end

  NPU_VectorWriter u_vw (
      // Global
      .clk                (clk),
      .rst_n              (rst_n),

      // Command
      .cmd_valid          (wcmd_valid),
      .cmd_ready          (wcmd_ready),
      .cmd_dst_byte_addr  (wcmd_addr),
      .cmd_byte_count     (wcmd_count),

      // Source stream
      .src_valid          (wsrc_valid),
      .src_ready          (wsrc_ready),
      .src_data           (wsrc_data),
      .src_keep           (wsrc_keep),

      // Write bursts
      .wr_cmd_valid       (wr_cmd_valid),
      .wr_cmd_ready       (wr_cmd_ready),
      .wr_cmd_byte_addr   (wr_cmd_byte_addr),
      .wr_cmd_beat_count  (wr_cmd_beat_count),
      .wr_data_valid      (wr_data_valid),
      .wr_data_ready      (wr_data_ready),
      .wr_data            (wr_data),
      .wr_strb            (wr_strb),
      .wr_last            (wr_last),

      // Completion (data out; the responses go to NPU_OutWriter)
      .done               (vw_done),
      .done_illegal       (vw_illegal)
  );

endmodule
