module Fetch_ctrl(
    input clk, 
	input rst_n,
    input        redirect_valid_i, 
	input [31:0] redirect_pc_i,
    input        prediction_taken_i,
    input [31:0] prediction_target_i,
    input        invalidate_i, 
	output       invalid_complete,
    input        ibuf_ready_i, 
	input        ibuf_almost_full_i, 
    output       ibuf_push_o, 
	output       ibuf_flush_o,
    input        ibus_hit_i, 
	input        ibus_ready_i, 
	input        ibus_ready_nf_i,   // ibus_ready_i without the flush (redirect) term 
	input        inst_valid_i, 
    output       ibus_fetch_vld_o, 
	input        flush_status_i,
    output       ibus_flush_o, 
	output       ibus_invld_o, 
	output [31:0] ibus_addr_o
);
    // pc_reg: the redirect enters only the last mux (no clock enable), and
    // the advance uses ibus_ready_nf_i: when redirect_valid_i is 1 the
    // target is taken whatever the advance is, and when it is 0 the I-cache
    // flush (= the redirect) is 0, so this equals the enable-based form.
    (* extract_enable = "no" *) reg [31:0] pc_reg;

    wire normal_advance = ibus_hit_i && ibus_ready_nf_i && !ibuf_almost_full_i;
    wire [31:0] pc_adv  = prediction_taken_i ? prediction_target_i : (pc_reg + 32'd4);
    wire [31:0] pc_keep = normal_advance ? pc_adv : pc_reg;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) pc_reg <= 32'h0000_0000;
        else        pc_reg <= redirect_valid_i ? redirect_pc_i : pc_keep;
    end

    assign ibus_addr_o = pc_reg;
    assign ibus_fetch_vld_o = !ibuf_almost_full_i;
    assign ibuf_push_o = inst_valid_i;
    
    assign ibus_flush_o = redirect_valid_i;
    assign ibuf_flush_o = redirect_valid_i | invalidate_i;
    assign ibus_invld_o = invalidate_i;
    assign invalid_complete = invalidate_i && ibus_ready_i;
endmodule
