`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 2025/11/07 00:36:46
// Design Name: 
// Module Name: dcache_pro
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////


module dcache_pro(
    input clk,
    input rst_n,
    
	// cpu interface //
	input [31:0] cpu_daddr_i,
    input [31:0]cpu_data_i,
    input [3:0]mask_i,
    input cpu_req_wr,
    input cpu_req_rd,
	output reg [31:0]cpu_data_o,
    output dcache_rdy_o,
	
	output dcache_data_vld_o,

	output reg [1:0]d_exception,
	output hit_o, // combinational hit/miss for this cycle's request -- for the future MEM stage's hit=no-stall/miss=stall logic
	
	// MMU interface
	input invalidate_i,
	input flush_i,
	input writeback_i,
	input clean_all_i,       // fence.i: write back every dirty line (level, held until clean_done_o)
	output clean_done_o,     // one-cycle pulse when the whole-cache writeback walk has finished
	// NPU coherence walk (dcache_coh_port): the same set walk, limited to the
	// lines in [walk_lo_i, walk_hi_i) (line addresses = byte address >> 5);
	// dirty ones are written back, and with walk_flush_i every one in range is
	// invalidated. Equals a line-by-line clean / flush of the range, at one
	// cycle per set plus the write-backs.
	input walk_i,            // level, held until walk_done_o
	input walk_flush_i,
	input [26:0] walk_lo_i,
	input [26:0] walk_hi_i,
	output walk_done_o,      // one-cycle pulse when the range walk has finished
	
	// mem interface //
	output reg [31:0] mem_addr,
	// AR, R
    input rm_rdy,
	input [255:0]rm_data,
	input rm_success,
	input rm_complete,
	output reg rm_vld,
	
	// AW, W
	input wm_rdy,
    output reg [255:0]wm_data,
    output reg wm_vld,
    
    //B
    input wm_success,
    input wm_complete 
);  
    
    // cpu valid
	
	reg data_vld;
	reg lookup_vld;          // LOOKUP's answer, combinational

	
	// way parameter //
	wire [17:0] tag_0,tag_1;
    reg [1:0]cpu_wr;
    reg [1:0]mem_wr;  
	reg [1:0]wr_vld;
	reg [1:0]wr_dty;
	reg vld_i;
	reg dty_i;
	wire dty_0,dty_1;
    reg [17:0]cache_tag_i;
    reg [8:0]cache_idx_i;
    reg [2:0]cache_ofs_i; 
	reg [3:0]cache_mask;
    reg [31:0]cache_cpu_data_i;
    reg [255:0]cache_mem_data_i;
    wire [17:0]tag_i;
    wire [8:0]idx_i;
    wire [2:0]word_ofs_i;
    reg exception_laf;
    reg exception_saf;
    
    
    wire [31:0]cpu_data_o1,cpu_data_o0;
    wire [255:0]mem_data_o1,mem_data_o0;
	
	// hold signal //
	reg hold_cpu_wr;
    reg [17:0]hold_tag_i;
    reg [8:0]hold_idx_i;
    reg [2:0]hold_word_ofs;
    reg [31:0]hold_data_i;
    reg [3:0]hold_mask;
    reg hold_match0;
    reg hold_match1;
    reg hold_wb;
	reg hold_flush;
	
	reg [17:0]hold_tag0;
	reg [17:0]hold_tag1;
	reg hold_dty0, hold_dty1, hold_lru, hold_inv, hold_comp;
	reg refill_way_q;        // the way a refill wrote (the response after RECOMP)

	
	// decode address
	assign {tag_i, idx_i, word_ofs_i} = cpu_daddr_i[31:2];
	
    // replacement related parameter  //
    wire lru;
	reg do_lru;
    
    wire is_dty = lru ? dty_1 : dty_0;
    wire hold_isdty = hold_lru ? hold_dty1 : hold_dty0;


    // hit_miss & replacement policy //
    reg data_o_sel;
	wire vld_0,vld_1;
        // compare against both halves of each tag array, then select by index[8]
    // (equal to tag_i == tag_x; keeps the 512-entry read's last mux off the
    // compare's input)
    wire [17:0] tag_0lo, tag_0hi, tag_1lo, tag_1hi;
    wire eq1lo = (tag_i == tag_1lo), eq1hi = (tag_i == tag_1hi);
    wire eq1 = cache_idx_i[8] ? eq1hi : eq1lo;
    wire eq0 = cache_idx_i[8] ? (tag_i == tag_0hi) : (tag_i == tag_0lo);
    wire match1 = vld_1 & eq1;
    wire match0 = vld_0 & eq0;
	wire match = match0 | match1;
	
	wire comp_mode = cpu_req_rd | cpu_req_wr;
    wire hit =  comp_mode & match;
    wire hold_hit = hold_comp & (hold_match0 | hold_match1);
    // the request's hit, in its LOOKUP cycle (one cycle after the request)
    assign hit_o = (cs == LOOKUP) & hold_hit;

	
    
    // FSM parameter //
    parameter IDLE = 0;//000   
	parameter WM = 1;  //001    // 
	parameter WMEND = 2;//010
	parameter RM = 3;   //011
	parameter RMEND = 4;//100
	parameter EXC = 5;  //101
	parameter RECOMP = 6;//110  // Recompare when miss
	parameter CL_SCAN = 7;      // fence.i walk: look for a dirty way at walk_idx
	parameter CL_WM = 8;        // fence.i walk: write that line to memory
	parameter CL_WMEND = 9;     // fence.i walk: wait for the write response, then clear dirty
	parameter CL_DONE = 10;     // fence.i walk: all 512 sets clean
	
	parameter INIT = 11;        // after reset: clear valid / dirty of every set
	parameter LOOKUP = 12;      // the request's hit / miss, from the registers IDLE took
	parameter CL_CHK = 13;      // walk: act on the set CL_SCAN read (from the scan_* registers)
	// IDLE reads the arrays for a request and registers the result (hold_*,
	// below); LOOKUP decides from those registers what IDLE used to decide
	// combinationally. The tag compare then ends at a register, and the hit
	// drives the state, the write enables and the pipeline from flip-flops.
	// A hit still answers the cycle after the request (LOOKUP answers
	// combinationally, IDLE used to answer through a register).

	// The valid / dirty bits are LUTRAM, which a reset does not clear, so
	// lines of the previous program survived a reset; the boot ROM's fence.i
	// then wrote stale dirty lines over the freshly uploaded program. INIT
	// walks the 512 sets once (512 cycles, dcache_rdy_o low), dropping every
	// line without a write-back; the boot ROM only touches UART meanwhile.

    (* fsm_encoding = "one_hot" *) reg [3:0]cs;
    reg [3:0]ns;

	// fence.i whole-cache writeback walk / NPU range walk state
	reg [8:0]walk_idx;
	reg walk_way;
	reg [17:0]walk_tag;
	reg walk_rng;            // 1: NPU range walk, 0: fence.i (every line)
	reg walk_inv;            // NPU flush: invalidate the lines in range
	// {tag, walk_idx} in [lo, hi), with the set's part done from registers:
	// {t, i} >= {lt, li}  <=>  t >= lt + (i < li), and the same for hi, so
	// the tag read out of the RAM only goes through an 18-bit compare
	// (walk_idx < lo / hi index: walk_blo / walk_bhi, registers kept with
	// walk_idx below)
	wire [18:0] walk_tlo = {1'b0, walk_lo_i[26:9]} + walk_blo;
	wire [18:0] walk_thi = {1'b0, walk_hi_i[26:9]} + walk_bhi;
`ifndef SYNTHESIS
	// simulation: the kept flags equal the direct compare in every scan cycle
	integer walk_scan_n = 0;
	always @(posedge clk) if (rst_n && cs == CL_SCAN) begin
		walk_scan_n = walk_scan_n + 1;
		if (walk_blo !== (walk_idx < walk_lo_i[8:0]) || walk_bhi !== (walk_idx < walk_hi_i[8:0]))
			$display("[dcache] WALK FLAG MISMATCH idx %0d lo %h hi %h", walk_idx, walk_lo_i, walk_hi_i);
	end
	always @(posedge clk) if (rst_n && cs == CL_DONE && walk_rng)
		$display("[dcache] range walk done (lo %h hi %h, %0d scan cycles so far)", walk_lo_i, walk_hi_i, walk_scan_n);
`endif
	wire walk_in0 = vld_0 & (~walk_rng | ({1'b0, tag_0} >= walk_tlo) & ({1'b0, tag_0} < walk_thi));
	wire walk_in1 = vld_1 & (~walk_rng | ({1'b0, tag_1} >= walk_tlo) & ({1'b0, tag_1} < walk_thi));
	wire walk_dty0 = walk_in0 & dty_0;
	wire walk_dty1 = walk_in1 & dty_1;
	// The walk is pipelined: CL_SCAN reads set walk_idx and registers what it
	// found (scan_*, scan_idx_r), and decides on the set it read the cycle
	// before. The tag RAM -> range compare path then ends at these registers
	// instead of the state machine and the write enables. A set with work
	// (a dirty line in range, or with walk_inv a line in range) sends the
	// walk back to it (walk_idx <= scan_idx_r) and through CL_CHK, which acts
	// at that index as CL_SCAN used to; other sets cost one cycle as before.
	// The last set (511) always goes through CL_CHK.
	reg scan_dty0, scan_dty1, scan_in0, scan_in1;
	reg [17:0] scan_tag0, scan_tag1;
	reg scan_v_r;                // scan_* hold the set read the cycle before
	reg [8:0] scan_idx_r;
	reg scan_blo_r, scan_bhi_r;  // walk_blo / walk_bhi of scan_idx_r
	reg walk_blo, walk_bhi;      // walk_idx < lo / hi index (kept with walk_idx)
	wire scan_act = scan_v_r & (scan_dty0 | scan_dty1 | (walk_inv & (scan_in0 | scan_in1)));
	always @(posedge clk) if (cs == CL_SCAN && !scan_act) begin
		scan_dty0  <= walk_dty0;
		scan_dty1  <= walk_dty1;
		scan_in0   <= walk_in0;
		scan_in1   <= walk_in1;
		scan_tag0  <= tag_0;
		scan_tag1  <= tag_1;
		scan_idx_r <= walk_idx;
		scan_blo_r <= walk_blo;
		scan_bhi_r <= walk_bhi;
	end
	always @(posedge clk or negedge rst_n) begin
		if (!rst_n) scan_v_r <= 1'b0;
		else        scan_v_r <= (cs == CL_SCAN) && !scan_act && (walk_idx != 9'd511);
	end
`ifndef SYNTHESIS
	always @(posedge clk) if (rst_n && cs == CL_CHK && scan_idx_r !== walk_idx)
		$display("[dcache] WALK CHK INDEX MISMATCH scan %0d walk %0d", scan_idx_r, walk_idx);
`endif
	assign clean_done_o = (cs == CL_DONE) & ~walk_rng;
	assign walk_done_o  = (cs == CL_DONE) &  walk_rng;

	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)begin
			walk_rng <= 0;
			walk_inv <= 0;
		end
		else if(cs == IDLE)begin
			walk_rng <= ~clean_all_i & walk_i;
			walk_inv <= ~clean_all_i & walk_i & walk_flush_i;
		end
	end

	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)begin
			walk_idx <= 0;
			walk_way <= 0;
			walk_tag <= 0;
			walk_blo <= 0;
			walk_bhi <= 0;
		end
		else if(cs == IDLE)begin
			walk_idx <= 0;
			walk_blo <= (9'd0 < walk_lo_i[8:0]);
			walk_bhi <= (9'd0 < walk_hi_i[8:0]);
		end
		else if(cs == INIT)
			walk_idx <= walk_idx + 1;
		else if(cs == CL_SCAN)begin
			if(scan_act)begin                // back to the set with work
				walk_idx <= scan_idx_r;
				walk_blo <= scan_blo_r;
				walk_bhi <= scan_bhi_r;
			end
			else if(walk_idx != 9'd511)begin
				walk_idx <= walk_idx + 1;
				walk_blo <= ({1'b0, walk_idx} + 10'd1 < {1'b0, walk_lo_i[8:0]});
				walk_bhi <= ({1'b0, walk_idx} + 10'd1 < {1'b0, walk_hi_i[8:0]});
			end
		end
		else if(cs == CL_CHK)begin
			if(scan_dty0 | scan_dty1)begin
				walk_way <= ~scan_dty0;
				walk_tag <= scan_dty0 ? scan_tag0 : scan_tag1;
			end
			else begin
				walk_idx <= walk_idx + 1;
				walk_blo <= ({1'b0, walk_idx} + 10'd1 < {1'b0, walk_lo_i[8:0]});
				walk_bhi <= ({1'b0, walk_idx} + 10'd1 < {1'b0, walk_hi_i[8:0]});
			end
		end
	end
    //reg skip_wb;
	
	// signal hold //
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)begin
			hold_tag0        <= 0;
			hold_tag1        <= 0;
			hold_cpu_wr      <= 0;
			hold_tag_i       <= 0;
			hold_idx_i       <= 0;
			hold_word_ofs	 <= 0;
			hold_data_i      <= 0;
			hold_flush       <= 0;
			hold_wb          <= 0;
			hold_mask        <= 0;
			
            hold_match0      <= 0;
            hold_match1      <= 0;
            hold_dty0        <= 0;
            hold_dty1        <= 0;
            hold_lru         <= 0;
            hold_inv         <= 0;
            hold_comp        <= 0;end

		else if(cs == IDLE)begin 
			hold_tag0        <= tag_0;
			hold_tag1        <= tag_1;
			hold_cpu_wr      <=  cpu_req_wr;
            hold_tag_i       <=  tag_i;
            hold_idx_i       <=  idx_i;
            hold_word_ofs    <=  word_ofs_i;
            hold_data_i      <=  cpu_data_i;
			hold_flush       <=  flush_i;
            hold_wb          <=  writeback_i;
            hold_mask        <=  mask_i; 
            
            hold_match0      <= match0;
            hold_match1      <= match1;
            hold_dty0        <= dty_0;
            hold_dty1        <= dty_1;
            hold_lru         <= lru;
            hold_inv         <= invalidate_i;
            hold_comp        <= comp_mode;end

    end
    
    // state control //
    always@(posedge clk or negedge rst_n)begin //state update
        if(!rst_n)
            cs <= INIT;
        else
            cs <= ns;
    end
    
	// state transfer //
    always@(*)begin
        ns = IDLE;
		case(cs)
			
			IDLE :  if(clean_all_i | walk_i)
						ns = CL_SCAN;
					else if(flush_i | writeback_i | invalidate_i | comp_mode)
						ns = LOOKUP;
					else
						ns = IDLE;
			LOOKUP: if(hold_flush | hold_wb)begin
						ns = (hold_match1 & hold_dty1 | hold_match0 & hold_dty0) ? WM : IDLE;
					end
					else if(hold_inv | hold_hit | !hold_comp ) begin
						ns = IDLE;
					end
					else if(hold_isdty)
						ns = WM;
					else
						ns = RM;

			WM : 	if(wm_rdy)
						ns = WMEND;
					else
						ns = WM;
			WMEND: 	if(wm_complete & wm_success)begin //update cache block&status
						ns = (hold_wb | hold_flush) ? IDLE : RM;
					end
				    else if(wm_complete & ~wm_success)
				        ns = IDLE;
					else
						ns = WMEND;
			RM : 	if(rm_rdy)
						ns = RMEND;
					else
						ns = RM;
			RMEND : if(rm_complete)begin
						ns = rm_success ? RECOMP : IDLE;
					end
					else 
						ns = RMEND;
			RECOMP: begin
			            ns = IDLE;
			        end               
			CL_SCAN:ns = (scan_act | (walk_idx == 9'd511)) ? CL_CHK : CL_SCAN;
			CL_CHK: if(scan_dty0 | scan_dty1)
						ns = CL_WM;
					else if(walk_idx == 9'd511)
						ns = CL_DONE;
					else
						ns = CL_SCAN;
			CL_WM : if(wm_rdy)
						ns = CL_WMEND;
					else
						ns = CL_WM;
			CL_WMEND: if(wm_complete)   // rescan the same set: the other way may be dirty too
						ns = CL_SCAN;
					else
						ns = CL_WMEND;
			CL_DONE: ns = IDLE;
			INIT:   if(walk_idx == 9'd511)
						ns = IDLE;
					else
						ns = INIT;
			default:ns = IDLE;
		endcase
	end

    always@(*)begin
		
		data_vld = 0;
		lookup_vld = 0;
        do_lru = 0;

        vld_i = 0;
        wr_vld = 2'b00;
        cpu_wr = 2'b00;
        dty_i = 0;
        wr_dty = 2'b00;
        mem_wr = 2'b00;
        {exception_saf,exception_laf} = 0;
		case(cs)
			
			LOOKUP: if(hold_flush | hold_wb)begin
						wr_vld = hold_flush ? {hold_match1 & ~hold_dty1, hold_match0 & ~hold_dty0} : 2'b00;
						lookup_vld = ~(hold_match1 & hold_dty1 | hold_match0 & hold_dty0);   // = (ns == IDLE), from registers only
					end
					else if(hold_inv) begin
                        wr_vld = {hold_match1,hold_match0};
						wr_dty = {hold_match1,hold_match0};
						lookup_vld = 1;
					end

					// else if(writeback_i) begin
						// ns = (match1 & dty_1 | match0 & dty_0) ? WM : IDLE;
					// end
					
					else if(hold_hit)begin
						do_lru = 1;
						cpu_wr = {hold_cpu_wr & hold_match1, hold_cpu_wr & hold_match0};
						dty_i = hold_cpu_wr;
						wr_dty = cpu_wr;
						lookup_vld = 1;
					end

			WMEND: 	if(wm_complete & wm_success)begin //update cache block&status
						wr_dty = (hold_wb | hold_flush) ? {hold_match1, hold_match0} : {lru, ~lru};//lru ? 2'b10 : 2'b01;
						wr_vld = {hold_match1 & hold_flush, hold_match0 & hold_flush};
						//dty_i = 0;
						data_vld = ns == IDLE;
					end
				    else if(wm_complete & ~wm_success)
				        {exception_saf,exception_laf} = {hold_cpu_wr,~hold_cpu_wr};
			RMEND : if(rm_complete & rm_success)begin
					    mem_wr = {lru, ~lru};//lru ? 2'b10 : 2'b01;
						wr_dty = mem_wr;
						wr_vld = mem_wr;
						vld_i = 1;
					end
				    else if(rm_complete & ~rm_success)
				        {exception_saf,exception_laf} = {hold_cpu_wr,~hold_cpu_wr};
			CL_CHK: if(~(scan_dty0 | scan_dty1))begin   // set done: invalidate its lines in range (NPU flush)
						wr_vld = {scan_in1 & walk_inv, scan_in0 & walk_inv};
						wr_dty = {scan_in1 & walk_inv, scan_in0 & walk_inv};
					end
			CL_WMEND: if(wm_complete)   // clear dirty even on a failed write, so the walk always terminates
						wr_dty = {walk_way, ~walk_way};
			INIT:   begin               // vld_i = dty_i = 0
						wr_vld = 2'b11;
						wr_dty = 2'b11;
					end
			RECOMP: begin
                        //cpu_wr = {(hold_tag_i == tag_1) & hold_cpu_wr, (hold_tag_i == tag_0) & hold_cpu_wr};
                        cpu_wr = {lru & hold_cpu_wr, ~lru & hold_cpu_wr};
                        do_lru = 1;
                        dty_i  = hold_cpu_wr;
                        wr_dty = cpu_wr;
						data_vld = 1;
			        end            
		endcase
	end
	
	always@(posedge clk or negedge rst_n)begin
	   if(!rst_n)begin
            d_exception <= 0;
	   end
	   else begin
	       d_exception <= {exception_saf,exception_laf};
	   end
	end

    
	// Define cache input
	// IDLE takes this cycles CPU request; every other state reads a held
	// register. With the one-hot state the CPU address reaches the tag / valid
	// arrays through one LUT (st_idle ? cpu : held), not a state decode first.
	wire st_idle = (cs == IDLE);
	// st_walk as its own register (= cs is a walk state), so the index and
	// tag muxes are one LUT: idle ? cpu : (walk ? walk : held)
	reg  sel_walk_q;
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)
			sel_walk_q <= 1'b1;   // cs resets to INIT
		else
			sel_walk_q <= (ns == CL_SCAN) | (ns == CL_CHK) | (ns == CL_WM) | (ns == CL_WMEND) | (ns == INIT);
	end
	wire st_walk = sel_walk_q;
	
	wire st_rec  = (cs == RECOMP) | (cs == LOOKUP);

	always@(*)begin
		cache_mem_data_i = rm_data;
		if(st_idle)begin
			cache_tag_i = tag_i;
			cache_idx_i = idx_i;
			cache_ofs_i = word_ofs_i;
			cache_mask = mask_i;
			cache_cpu_data_i = cpu_data_i;end
		else if(st_walk)begin
			cache_tag_i = walk_tag;
			cache_idx_i = walk_idx;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_cpu_data_i = 0;end
		else if(st_rec)begin
			cache_tag_i = hold_tag_i;
			cache_idx_i = hold_idx_i;
			cache_ofs_i = hold_word_ofs;
			cache_mask = hold_mask;
			cache_cpu_data_i = hold_data_i;end
		else begin   // WM, WMEND, RM, RMEND (EXC is never entered)
			cache_tag_i = hold_tag_i;
			cache_idx_i = hold_idx_i;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_cpu_data_i = 0;end
	end
	
	
	// WM/RM setting
	always@(*)begin
       rm_vld = 0;
       wm_vld = 0;
       wm_data = 0;
       mem_addr = 0;
	   if(cs == WM)begin
	       wm_vld = 1;
			if(hold_flush | hold_wb)begin
			   wm_data = hold_match1 ? mem_data_o1 : mem_data_o0;
			   //mem_addr = {hold_match1 ? tag_1 : tag_0, hold_idx_i,5'd0};
			   mem_addr = {hold_match1 ? hold_tag1 : hold_tag0, hold_idx_i,5'd0};
			end
			else begin
			   wm_data = lru ? mem_data_o1 : mem_data_o0;
			   //mem_addr = {lru? tag_1 : tag_0, hold_idx_i,5'd0};
			   mem_addr = {lru? hold_tag1 : hold_tag0, hold_idx_i,5'd0};
			end
	   end
	   else if(cs == CL_WM)begin
	       wm_vld = 1;
	       wm_data = walk_way ? mem_data_o1 : mem_data_o0;
	       mem_addr = {walk_tag, walk_idx, 5'd0};
	   end
	   else if(cs == RM)begin
	       rm_vld = 1;
	       mem_addr = {hold_tag_i,hold_idx_i,5'd0};
	   end
    end

	// output logic
    assign dcache_rdy_o = (cs == IDLE);
    
    // always@(posedge clk or negedge rst_n)begin
        // if(!rst_n)
            // data_o_sel <= 0;
        // else 
			// data_o_sel <= match1;
    // end
    
    
    // the load data's way, from registers: the LOOKUP hit's match, or after a
    // refill (RECOMP answers the next cycle) the way the refill wrote
    wire data_sel1 = (cs == LOOKUP) ? hold_match1 : refill_way_q;
    always@(*)begin
        cpu_data_o = data_sel1 ? cpu_data_o1 : cpu_data_o0;
    end

	
	
	reg data_vld_q;
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)
			data_vld_q <= 0;
		else
			data_vld_q <= data_vld;
	end
	assign dcache_data_vld_o = data_vld_q | lookup_vld;
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)
			refill_way_q <= 0;
		else if(cs == RMEND)
			refill_way_q <= lru;
	end

    

    
    // instance construction //
    lru_1b lru_arr(clk, do_lru, cache_idx_i, lru);
	
    way_32Bx512 way0(
        .clk(clk),
        .cpu_wr(cpu_wr[0]),
        .mem_wr(mem_wr[0]),
		.wr_vld(wr_vld[0]),
		.wr_dty(wr_dty[0]),
		.vld_i(vld_i),
		.dty_i(dty_i),
        .mask(cache_mask),
        .tag_i(cache_tag_i),
        .index(cache_idx_i),
        .word_offset(cache_ofs_i),
        .cpu_data_i(cache_cpu_data_i),
        .mem_data_i(cache_mem_data_i),
        .cpu_data_o(cpu_data_o0),
        .mem_data_o(mem_data_o0),
        .vld_o(vld_0),
        .dty_o(dty_0),
                .tag_o(tag_0),
        .tag_lo_o(tag_0lo),
        .tag_hi_o(tag_0hi)
    );
    
    way_32Bx512 way1(
        .clk(clk),
        .cpu_wr(cpu_wr[1]),
        .mem_wr(mem_wr[1]),
		.wr_vld(wr_vld[1]),
		.wr_dty(wr_dty[1]),
		.vld_i(vld_i),
		.dty_i(dty_i),
        .mask(cache_mask),
        .tag_i(cache_tag_i),
        .index(cache_idx_i),
        .word_offset(cache_ofs_i),
        .cpu_data_i(cache_cpu_data_i),
        .mem_data_i(cache_mem_data_i),
        .cpu_data_o(cpu_data_o1),
        .mem_data_o(mem_data_o1),
        .vld_o(vld_1),
        .dty_o(dty_1),
                .tag_o(tag_1),
        .tag_lo_o(tag_1lo),
        .tag_hi_o(tag_1hi)
    );
endmodule
