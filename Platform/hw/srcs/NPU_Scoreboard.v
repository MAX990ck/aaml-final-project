`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: NPU_Scoreboard
// Description: Resource table of the NPU's background work. Each slot is one
// piece of work that runs beside later commands (an async load, the drain
// behind, an EW_RUN in the background, a RUN in the background) and holds
// three masks over the resources (NPU.v, "resource table"):
//   ex  units it uses alone (reader / loader, GemmCore compute, EwCore, ...)
//   rd  state it reads (A words, B bank, CT slot, C / Q half, R bank, ...)
//   wr  state it writes
// A slot takes its masks with take[s] (the work starts) and is live while
// valid[s] (the owner's busy flag: it ends when the work's last access is
// done). The job in S_PREP (j_ex, j_rd, j_wr) collides with a live slot
// when both use a unit, it writes what the slot reads or writes, or it
// reads what the slot writes:
//   hold[s] = valid[s] && (|(j_ex & ex[s]) || |(j_wr & (rd[s] | wr[s])) ||
//                          |(j_rd & wr[s]))
//
// Contract
//   1. take[s] loads slot s's masks from tk_*[s]; nothing else changes them.
//   2. hold is combinational in j_* and valid.
//   3. Reset: every mask 0.
//
// Author: final project NPU
// History: 2026-12-18  first version (from NPU.v's four hold checks)
//////////////////////////////////////////////////////////////////////////////////


module NPU_Scoreboard #(
  parameter RS_N  = 21,                         // resources
  parameter SLOTS = 4                           // background work slots
) (
  input                         clk,
  input                         rst_n,
  input      [SLOTS-1:0]        valid,          // slot s is live
  input      [SLOTS-1:0]        take,           // slot s takes tk_*
  input      [SLOTS*RS_N-1:0]   tk_ex,          // slot s at [s * RS_N +: RS_N]
  input      [SLOTS*RS_N-1:0]   tk_rd,
  input      [SLOTS*RS_N-1:0]   tk_wr,
  input      [RS_N-1:0]         j_ex,           // the job in S_PREP
  input      [RS_N-1:0]         j_rd,
  input      [RS_N-1:0]         j_wr,
  output     [SLOTS-1:0]        hold            // the job collides with slot s
);
  genvar s;
  generate
    for (s = 0; s < SLOTS; s = s + 1) begin : g_slot
      reg [RS_N-1:0] ex_r, rd_r, wr_r;
      always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
          ex_r <= {RS_N{1'b0}};
          rd_r <= {RS_N{1'b0}};
          wr_r <= {RS_N{1'b0}};
        end
        else if (take[s]) begin
          ex_r <= tk_ex[s*RS_N +: RS_N];
          rd_r <= tk_rd[s*RS_N +: RS_N];
          wr_r <= tk_wr[s*RS_N +: RS_N];
        end
      end
      assign hold[s] = valid[s] &&
                       (|(j_ex & ex_r) || |(j_wr & (rd_r | wr_r)) || |(j_rd & wr_r));
    end
  endgenerate
endmodule
