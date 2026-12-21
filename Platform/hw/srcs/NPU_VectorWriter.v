`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: NPU_VectorWriter
// Description: Writes byte_count (N) bytes from a source stream to memory
// at any byte address, as legal AXI write bursts for the shared master.
//
// Command: dst_byte_addr and byte_count, taken when cmd_valid && cmd_ready.
// Source stream: 32-bit little-endian words packed from lane 0; every word
// but the last has keep = 1111, the last has its low (N mod 4, or 4) lanes,
// and the words hold exactly N bytes. The source keeps a word stable while
// src_valid && !src_ready.
//
// Placement: dst offset o = dst_byte_addr[1:0]. Beat j writes the aligned
// word at aligned(dst) + 4j; its lane L holds payload byte 4j + L - o:
//   lanes 0 .. o-1   high o bytes of source word j-1 (carry)
//   lanes o .. 3     low 4-o bytes of source word j
// total_beats = ceil((o + N) / 4); a strobe is set only for payload bytes,
// so bytes outside [dst, dst + N) are never written. Lanes without payload
// carry zero data.
//
// Bursts: each burst takes min(remaining beats, words left in the 4 KiB
// page, 255) beats, so it is legal for the AXI helper (1..255 beats, never
// across a page). Splitting a burst does not touch the payload carry.
//
// Completion: done pulses once with the outcome
//   N = 0                       success, no bus access
//   [dst, dst + N) not inside   illegal, no bus access
//   0x6000_0000..0x6800_0000
//   otherwise                   every beat handed to the AXI master
// The bursts do not wait for their responses: the next burst (or the next
// command) starts once the AXI master takes it, which allows a limited
// number of unanswered bursts. The caller learns the end of the writes and
// any response error from the master (wr_idle, wr_rsp_*), not from done.
//
// Contract
//   1. Work: N = 0 .. 2^32 - 1 bytes from a source stream to any address.
//   2. Acceptance: a command only in W_IDLE (cmd_ready); source words and
//      AXI beats move on their valid && ready handshakes.
//   3. Stability: the source holds a word while src_valid && !src_ready;
//      this module holds wr_cmd_* / wr_data_* while their ready is low.
//   4. Timing: one beat per cycle at most; a burst command follows the
//      previous burst's last beat (no response wait).
//   5. Done: done pulses once per command with its outcome (table above),
//      after the last beat; the responses may still be on the way.
//   6. Abort / reset: no abort; a started burst always completes. Reset
//      returns to W_IDLE and clears every progress register.
//
//   | State   | Work / outputs                       | Event -> next state                  |
//   |---------|--------------------------------------|--------------------------------------|
//   | W_IDLE  | cmd_ready                            | cmd_fire -> W_CMD                    |
//   | W_CMD   | burst command (first: check N, range)| N = 0 or illegal -> W_IDLE (done)    |
//   |         |                                      | wr_cmd_ready -> W_DATA               |
//   | W_DATA  | beats of the burst, from the source  | last beat taken: no beats left ->    |
//   |         |                                      | W_IDLE (done); else -> W_CMD         |
//
// History: 2026-12-10  first version
//          2026-12-11  no response wait per burst (pipelined writes)
//////////////////////////////////////////////////////////////////////////////////


module NPU_VectorWriter (
    // Global
    input             clk,                  // Rising-edge clock
    input             rst_n,                // Active-low reset

    // Command: taken when cmd_valid && cmd_ready
    input             cmd_valid,            // A transfer is offered
    output            cmd_ready,            // Idle
    input      [31:0] cmd_dst_byte_addr,    // Destination, any alignment
    input      [31:0] cmd_byte_count,       // N bytes

    // Source stream: taken when src_valid && src_ready
    input             src_valid,            // A source word is offered
    output            src_ready,            // The writer takes it
    input      [31:0] src_data,             // Packed from lane 0, little endian
    input      [3:0]  src_keep,             // 1111 except on the last word

    // Write bursts to the AXI master
    output            wr_cmd_valid,         // A burst command is offered
    input             wr_cmd_ready,         // The master takes it
    output     [31:0] wr_cmd_byte_addr,     // Aligned byte address
    output     [7:0]  wr_cmd_beat_count,    // 1..255 beats
    output            wr_data_valid,        // A beat is offered
    input             wr_data_ready,        // The master takes it
    output     [31:0] wr_data,              // Beat data
    output     [3:0]  wr_strb,              // Byte enables
    output            wr_last,              // Last beat of the burst

    // Completion of the whole transfer
    output            done,                 // Pulse, once per command
    output            done_illegal          // With done: range, no bus access
);
    localparam [1:0] W_IDLE = 2'd0, W_CMD = 2'd1, W_DATA = 2'd2;
    localparam [32:0] ADDR_LOW  = 33'h0_6000_0000;
    localparam [32:0] ADDR_HIGH = 33'h0_6800_0000;     // exclusive
    localparam [9:0]  MAX_BEATS = 10'd255;

    reg [1:0]  state_cs;
    reg [1:0]  state_ns;

    reg [31:0] dst_r;                 // byte address of the command
    reg [31:0] count_r;               // N
    reg [29:0] word_addr_r;           // aligned word of the next burst
    reg [30:0] beats_left_r;          // beats not yet sent
    reg [30:0] beat_r;                // beat index j of the transfer
    reg [7:0]  burst_beats_r;
    reg [7:0]  burst_beat_r;
    reg        first_r;               // the next W_CMD is the first one
    reg [31:0] carry_r;               // the previous source word

    // ------------------------------------------------------------------
    // Events
    // ------------------------------------------------------------------
    wire [1:0]  offset     = dst_r[1:0];
    wire [32:0] end_byte   = {1'b0, dst_r} + {1'b0, count_r};   // exclusive
    wire        legal      = ({1'b0, dst_r} >= ADDR_LOW) && (end_byte <= ADDR_HIGH);
    wire        empty      = (count_r == 32'd0);
    wire        check_fail = (state_cs == W_CMD) && first_r && (empty || !legal);

    // Burst plan: remaining beats, words left in the page, helper maximum.
    wire [10:0] page_left  = 11'd1024 - {1'b0, word_addr_r[9:0]};
    wire [30:0] plan_a     = (beats_left_r < {20'd0, page_left}) ? beats_left_r
                                                                 : {20'd0, page_left};
    wire [7:0]  plan_beats = (plan_a < {21'd0, MAX_BEATS}) ? plan_a[7:0] : MAX_BEATS[7:0];
    // The plan from registers: it was computed and used (command, address
    // and beat count updates) in the same cycle, two carry chains deep.
    // word_addr_r / beats_left_r change only on cmd_fire / burst_fire, so the
    // plan registered in a cycle without either is the current one
    // (plan_v_r). A burst spends a cycle or more in W_DATA, so only a
    // command's first burst waits a cycle for it. Simulation compares it
    // with plan_beats (VW PLAN MISMATCH).
    reg  [7:0]  plan_r;
    reg         plan_v_r;

    wire cmd_fire   = cmd_valid && cmd_ready;
    wire burst_fire = wr_cmd_valid && wr_cmd_ready;
    wire data_fire  = wr_data_valid && wr_data_ready;
    wire burst_last = (burst_beat_r == burst_beats_r - 8'd1);
    wire data_end   = (state_cs == W_DATA) && data_fire && burst_last;

    assign done         = check_fail || (data_end && (beats_left_r == 31'd0));
    assign done_illegal = check_fail && !empty;

    // ------------------------------------------------------------------
    // State register and next-state logic
    // ------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            state_cs <= W_IDLE;
        else
            state_cs <= state_ns;
    end

    always @(*) begin
        state_ns = state_cs;
        case (state_cs)
            W_IDLE: if (cmd_fire)                state_ns = W_CMD;
            W_CMD:  if (check_fail)              state_ns = W_IDLE;
                    else if (burst_fire)         state_ns = W_DATA;
            W_DATA: if (data_end)                state_ns = (beats_left_r == 31'd0) ? W_IDLE : W_CMD;
            default:                             state_ns = W_IDLE;
        endcase
    end

    // ------------------------------------------------------------------
    // Outputs: command, beat data and strobes, source handshake
    // ------------------------------------------------------------------
    // Beat j needs source word j while 4j < N; the last beat may only hold
    // the carry.
    wire [32:0] beat_first_byte = {beat_r, 2'b00};
    wire        needs_src  = (beat_first_byte < {1'b0, count_r});
    wire [31:0] new_word   = needs_src ? src_data : 32'd0;
    wire [63:0] word_pair  = {new_word, carry_r};
    wire [31:0] beat_data  = word_pair[{(3'd4 - {1'b0, offset}), 3'b000} +: 32];

    // Lane L holds payload byte 4j + L - o: inside [0, N).
    reg [3:0] beat_strb;
    integer l;
    always @(*) begin
        for (l = 0; l < 4; l = l + 1)
            beat_strb[l] = ((beat_first_byte + l) >= {31'd0, offset}) &&
                           ((beat_first_byte + l) <  end_byte - {1'b0, dst_r[31:2], 2'b00});
    end

    assign cmd_ready         = (state_cs == W_IDLE);
    assign wr_cmd_valid      = (state_cs == W_CMD) && !check_fail && plan_v_r;
    assign wr_cmd_byte_addr  = {word_addr_r, 2'b00};
    assign wr_cmd_beat_count = plan_r;
    assign wr_data_valid     = (state_cs == W_DATA) && (!needs_src || src_valid);
    assign wr_data           = beat_data;
    assign wr_strb           = beat_strb;
    assign wr_last           = burst_last;
    assign src_ready         = (state_cs == W_DATA) && needs_src && wr_data_ready;

    // ------------------------------------------------------------------
    // Transfer registers
    // ------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dst_r        <= 32'd0;
            count_r      <= 32'd0;
            word_addr_r  <= 30'd0;
            beats_left_r <= 31'd0;
            first_r      <= 1'b0;
        end else if (cmd_fire) begin
            dst_r        <= cmd_dst_byte_addr;
            count_r      <= cmd_byte_count;
            word_addr_r  <= cmd_dst_byte_addr[31:2];
            // ceil((o + N) / 4), computed 34 bits wide
            beats_left_r <= ({2'b00, cmd_byte_count} + {32'd0, cmd_dst_byte_addr[1:0]} +
                             34'd3) >> 2;
            first_r      <= 1'b1;
        end else begin
            if (burst_fire) begin
                word_addr_r  <= word_addr_r + {22'd0, plan_r};
                beats_left_r <= beats_left_r - {23'd0, plan_r};
                first_r      <= 1'b0;
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            plan_r   <= 8'd0;
            plan_v_r <= 1'b0;
        end else begin
            plan_r   <= plan_beats;
            plan_v_r <= !cmd_fire && !burst_fire;
        end
    end
`ifndef SYNTHESIS
    always @(posedge clk)
        if (rst_n && state_cs == W_CMD && plan_v_r && plan_r != plan_beats)
            $display("VW PLAN MISMATCH at %0t: %0d, now %0d", $time, plan_r, plan_beats);
`endif

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            burst_beats_r <= 8'd0;
            burst_beat_r  <= 8'd0;
        end else if (burst_fire) begin
            burst_beats_r <= plan_r;
            burst_beat_r  <= 8'd0;
        end else if (data_fire) begin
            burst_beat_r  <= burst_beat_r + 8'd1;
        end
    end

    // Payload position: beat index and the carry of the previous word.
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            beat_r  <= 31'd0;
            carry_r <= 32'd0;
        end else if (cmd_fire) begin
            beat_r  <= 31'd0;
            carry_r <= 32'd0;
        end else if (data_fire) begin
            beat_r  <= beat_r + 31'd1;
            if (needs_src)
                carry_r <= src_data;
        end
    end

`ifndef SYNTHESIS
    // The source must not end early or send a malformed keep.
    always @(posedge clk) begin
        if (rst_n && src_valid && src_ready) begin
            if ((beat_first_byte + 33'd4 <= {1'b0, count_r}) && (src_keep != 4'b1111))
                $error("VectorWriter: partial keep %b before the last word", src_keep);
        end
    end
`endif
endmodule
