`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// tb_pe: exhaustive check of NPU_PE (pack2 in one DSP48E1).
// Every (w0, w1) pair of int8 weights is loaded, then every int8 a is
// streamed through with a random psum_in each cycle: 2^24 (w0, w1, a).
//
// Pipeline (NPU_PE): a / weights taken at edge e, psum_in at edge e + 3,
// so after edge c:  psum_out = psum_in@c + w@(c-3) * a@(c-3).
//
//   cd Platform/hw && iverilog -g2012 -s tb_pe -o /tmp/tb_pe \
//     sim/tb_pe.v srcs/NPU_PE.v && vvp -n /tmp/tb_pe
//////////////////////////////////////////////////////////////////////////////////
module tb_pe;
  localparam PSUM_W = 21;
  localparam D      = 3;                        // edges from a to the psum add
  localparam H      = 8;                        // history depth (power of 2)

  reg clk = 0, rst_n = 0;
  always #5 clk = ~clk;

  reg                      w_shift = 0, a_first = 0;
  reg  signed [7:0]        a_in = 0;
  reg  signed [24:0]       wp_in = 0;
  reg  signed [PSUM_W-1:0] psum0_in = 0, psum1_in = 0;
  wire signed [7:0]        a_out;
  wire                     a_first_out;
  wire signed [24:0]       wp_out;
  wire signed [PSUM_W-1:0] psum0_out, psum1_out;

  NPU_PE #(.PSUM_W(PSUM_W)) dut (
    .clk         (clk),
    .rst_n       (rst_n),
    .w_shift     (w_shift),
    .a_first     (a_first),
    .a_first_out (a_first_out),
    .a_in        (a_in),
    .a_out       (a_out),
    .wp_in       (wp_in),
    .wp_out      (wp_out),
    .psum0_in    (psum0_in),
    .psum1_in    (psum1_in),
    .psum0_out   (psum0_out),
    .psum1_out   (psum1_out)
  );

  // Reference model of what the DUT samples at each edge.
  reg signed [7:0]  shadow0 = 0, shadow1 = 0;   // TB copy of the shadow weights
  reg signed [7:0]  act0 = 0, act1 = 0;         // active weights
  reg signed [15:0] h_p0 [0:H-1];               // w0 * a taken at edge e
  reg signed [15:0] h_p1 [0:H-1];
  reg               h_v  [0:H-1];               // a real a was taken at edge e
  reg               feeding = 0;                // drive a real a this cycle
  integer e = 0, checked = 0, errors = 0, k;
  reg signed [PSUM_W-1:0] want0, want1;

  initial for (k = 0; k < H; k = k + 1) h_v[k] = 0;

  always @(posedge clk) if (rst_n) begin
    // what the DUT takes at this edge
    if (w_shift) begin
      shadow0 <= wp_in[7:0];                    // low field = w0 (see packing)
      shadow1 <= wp_in[24:16] + wp_in[15];      // w1 = high field + borrow
    end
    if (a_first) begin
      act0 = shadow0;
      act1 = shadow1;
    end
    h_p0[e % H] = act0 * a_in;
    h_p1[e % H] = act1 * a_in;
    h_v[e % H]  = feeding;
    // check what the DUT shows after this edge
    #1;
    if (e >= D && h_v[(e - D) % H]) begin
      want0 = psum0_in + h_p0[(e - D) % H];
      want1 = psum1_in + h_p1[(e - D) % H];
      checked = checked + 1;
      if (psum0_out !== want0 || psum1_out !== want1) begin
        errors = errors + 1;
        if (errors <= 10)
          $display("MISMATCH edge %0d: got %0d %0d, want %0d %0d", e, psum0_out, psum1_out,
                   want0, want1);
      end
    end
    e = e + 1;
  end

  reg signed [7:0] w0, w1;
  integer iw0, iw1, ia;

  initial begin
    repeat (3) @(negedge clk);
    rst_n = 1;
    for (iw1 = -128; iw1 < 128; iw1 = iw1 + 1) begin
      for (iw0 = -128; iw0 < 128; iw0 = iw0 + 1) begin
        w0 = iw0;
        w1 = iw1;
        // preload one packed word, as NPU_PEArray packs it
        @(negedge clk);
        feeding  = 0;
        a_first  = 0;
        w_shift  = 1;
        wp_in    = {{17{w1[7]}}, w1, 16'd0} + {{17{w0[7]}}, w0};
        psum0_in = $random;
        psum1_in = $random;
        for (ia = -128; ia < 128; ia = ia + 1) begin
          @(negedge clk);
          w_shift  = 0;
          feeding  = 1;
          a_in     = ia;
          a_first  = (ia == -128);
          psum0_in = $random;
          psum1_in = $random;
        end
      end
      if (iw1 % 32 == 31) $display("w1 <= %0d: %0d checked, %0d errors", iw1, checked, errors);
    end
    @(negedge clk);
    feeding = 0;
    repeat (D + 3) @(negedge clk);
    $display("tb_pe: %0d outputs checked, %0d errors -> %s", checked, errors,
             (errors == 0 && checked == 2 * 8388608) ? "PASS" : "FAIL");
    $finish;
  end
endmodule
