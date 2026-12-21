/* verilator lint_off UNUSEDSIGNAL */
`include "riscv_defs.v"
// ALU: every operation computed straight from the operands, then selected.
//
// It used to go through ALU.v: SUB / SLT built -b with its own 32-bit carry
// chain (~b + 1), muxed it in, and fed that to a second carry chain (the
// adder) and to the shifter's shift amount. EX's forwarding -> ALU -> result
// path is the CPU's longest, so the add / sub is now one carry chain
// (a + ~b + 1 = a - b, the same value mod 2^32), the shifts take b[4:0]
// directly (they never inverted b) and the compares read the operands. The
// output is the same as before for every ALU_ctrl (codes not listed: 0).
module ALU_top(
    input [3:0] ALU_ctrl,
    input [31:0] a,
    input [31:0] b,
    input        is_imm_i,
    output reg [31:0] out
);

wire        sub = (ALU_ctrl == `ALU_SUB);
wire [31:0] sum = a + (sub ? ~b : b) + {31'b0, sub};
wire [4:0]  sh  = b[4:0];
wire [31:0] sll = a << sh;
wire [31:0] srl = a >> sh;
wire [31:0] sra = $signed(a) >>> sh;
wire        ltu = a < b;
wire        lts = $signed(a) < $signed(b);

always @(*) begin
    case (ALU_ctrl)
        `ALU_ADD,
        `ALU_SUB:              out = sum;
        `ALU_AND:              out = a & b;
        `ALU_OR:               out = a | b;
        `ALU_XOR:              out = a ^ b;
        `ALU_SHIFTL:           out = sll;
        `ALU_SHIFTR:           out = srl;
        `ALU_SHIFTR_ARITH:     out = sra;
        `ALU_LESS_THAN:        out = {31'b0, ltu};
        `ALU_LESS_THAN_SIGNED: out = {31'b0, lts};
        default:               out = 32'h0;
    endcase
end

endmodule
