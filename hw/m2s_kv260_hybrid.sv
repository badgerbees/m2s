// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

// Broadcast both signs once per input column. Each lane then selects its
// ternary contribution, and the first reduction register holds four products.
module m2s_kv260_hybrid_dot (
  input wire clk,rst_n,issue,
  input wire [143:0] activations,
  input wire [15:0] live_lanes,
  input wire [1727:0] packet,
  output wire valid,
  output wire [64*13-1:0] scores
);
  @DECODE@
  logic [3:0] pipeline;
  logic signed [8:0] positive [0:15], negative [0:15];
  logic [15:0] active;
  always_ff @(posedge clk) begin
    if (!rst_n) pipeline <= 0;
    else pipeline <= {pipeline[2:0],issue};
    if (issue) begin
      active <= live_lanes;
      for (int i=0;i<16;i++) if (live_lanes[i]) begin
        positive[i] <= $signed(activations[9*i+:9]);
        negative[i] <= -$signed(activations[9*i+:9]);
      end
    end
  end
  assign valid = pipeline[3];

  for (genvar r=0;r<64;r++) begin : output_row
    wire [31:0] decoded = unpack(packet[27*r+:27]);
    wire signed [10:0] quads [0:3];
    for (genvar g=0;g<4;g++) begin : quad
      logic [7:0] weights;
      always_ff @(posedge clk) if (issue && (|live_lanes[4*g+:4]))
        weights <= decoded[8*g+:8];
      wire signed [8:0] values [0:3];
      for (genvar i=0;i<4;i++) begin : lane
        wire plus = active[4*g+i] && weights[2*i];
        wire minus = active[4*g+i] && weights[2*i+1];
        assign values[i] = (positive[4*g+i] & {9{plus}}) | (negative[4*g+i] & {9{minus}});
      end
      wire signed [9:0] a = 10'(values[0]) + 10'(values[1]);
      wire signed [9:0] b = 10'(values[2]) + 10'(values[3]);
      logic signed [10:0] subtotal;
      always_ff @(posedge clk) if (pipeline[0]) subtotal <= 11'(a)+11'(b);
      assign quads[g] = subtotal;
    end
    logic signed [11:0] lo,hi;
    always_ff @(posedge clk) if (pipeline[1]) begin
      lo <= 12'(quads[0])+12'(quads[1]);
      hi <= 12'(quads[2])+12'(quads[3]);
    end
    wire [12:0] dot;
    m2s_kv260_add add_row(.a(13'(lo)),.b(13'(hi)),.sum(dot));
    logic [12:0] result;
    always_ff @(posedge clk) if (pipeline[2]) result <= dot;
    assign scores[13*r+:13] = result;
  end
endmodule

// The two SIMD stages each reduce four independent signed 12-bit slices.
module m2s_kv260_simd_add #(parameter bit CASCADE=0, PAIR24=0) (
  input wire clk, enable, input_enable,
  input wire [47:0] a, b, cascade_in,
  output wire [47:0] sum, cascade_out
);
`ifdef SYNTHESIS
  DSP48E2 #(
    .USE_MULT("NONE"), .USE_SIMD(PAIR24 ? "TWO24" : "FOUR12"), .PREG(PAIR24 ? 0 : 1),
    .AREG(int'(CASCADE)), .ACASCREG(int'(CASCADE)), .BREG(int'(CASCADE)), .BCASCREG(int'(CASCADE)),
    .CREG(int'(CASCADE)), .DREG(0),
    .ADREG(0), .MREG(0), .INMODEREG(0), .OPMODEREG(0), .ALUMODEREG(0),
    .CARRYINREG(0), .CARRYINSELREG(0)
  ) dsp (
    .CLK(clk), .CEP(enable), .A(a[47:18]), .B(a[17:0]), .C(b), .D(27'b0),
    .PCIN(cascade_in), .PCOUT(cascade_out), .P(sum),
    .OPMODE(CASCADE ? 9'b000011111 : 9'b000001111),
    .ALUMODE(4'b0), .INMODE(5'b0), .CARRYINSEL(3'b0),
    .CARRYIN(1'b0), .CARRYCASCIN(1'b0), .MULTSIGNIN(1'b0),
    .ACIN(30'b0), .BCIN(18'b0), .RSTA(1'b0), .RSTB(1'b0), .RSTC(1'b0), .RSTD(1'b0),
    .RSTM(1'b0), .RSTP(1'b0), .RSTCTRL(1'b0), .RSTALUMODE(1'b0), .RSTINMODE(1'b0), .RSTALLCARRYIN(1'b0),
    .CEA1(1'b0), .CEA2(input_enable), .CEB1(1'b0), .CEB2(input_enable), .CEC(input_enable), .CED(1'b0),
    .CEAD(1'b0), .CEM(1'b0), .CECTRL(1'b0), .CEALUMODE(1'b0), .CEINMODE(1'b0), .CECARRYIN(1'b0)
  );
`else
  if (PAIR24) begin : dual
    for (genvar i=0;i<2;i++) assign sum[24*i+:24] = a[24*i+:24]+b[24*i+:24];
    assign cascade_out = sum;
  end else begin : quad
    logic [47:0] result;
    wire [47:0] aligned_a, aligned_b;
    if (CASCADE) begin : align_inputs
      logic [47:0] a_reg,b_reg;
      always_ff @(posedge clk) if (input_enable) begin
        a_reg <= a;
        b_reg <= b;
      end
      assign aligned_a = a_reg;
      assign aligned_b = b_reg;
    end else begin : direct_inputs
      assign aligned_a = a;
      assign aligned_b = b;
    end
    for (genvar i=0;i<4;i++) begin : slice
      always_ff @(posedge clk) if (enable)
        result[12*i+:12] <= aligned_a[12*i+:12]+aligned_b[12*i+:12]+cascade_in[12*i+:12];
    end
    assign sum = result;
    assign cascade_out = result;
  end
`endif
endmodule

(* keep_hierarchy *) module m2s_kv260_trit5 (
  input wire [7:0] byte_code,
  output wire [9:0] trits
);
  @DECODE_FIVE@
  assign trits = unpack_five(byte_code);
endmodule

module m2s_kv260_hybrid_dot_2048 (
  input wire clk,rst_n,issue,
  input wire [143:0] activations,
  input wire [15:0] live_lanes,
  input wire [3311:0] packet,
  input wire [6:0] embed_index,
  output wire [31:0] embed_signs,
  output wire valid,
  output wire [128*13-1:0] scores
);
  wire [4099:0] decoded;
  for (genvar i=0;i<410;i++) begin : codebook
    m2s_kv260_trit5 decoder(.byte_code(packet[8*i+:8]),.trits(decoded[10*i+:10]));
  end
  assign embed_signs = decoded[32*embed_index+:32];
  logic [3:0] pipeline;
  logic signed [8:0] positive [0:15], negative [0:15];
  logic [15:0] active;
  always_ff @(posedge clk) begin
    if (!rst_n) pipeline <= 0;
    else pipeline <= {pipeline[2:0],issue};
    if (issue) begin
      active <= live_lanes;
      for (int i=0;i<16;i++) if (live_lanes[i]) begin
        positive[i] <= $signed(activations[9*i+:9]);
        negative[i] <= -$signed(activations[9*i+:9]);
      end
    end
  end
  assign valid = pipeline[3];

  for (genvar r=0;r<128;r++) begin : row
    wire [47:0] a,b,c,d,partial,quads;
    for (genvar g=0;g<4;g++) begin : quad
      logic [7:0] weights;
      always_ff @(posedge clk) if (issue && (|live_lanes[4*g+:4]))
        weights <= decoded[32*r+8*g+:8];
      wire signed [8:0] values [0:3];
      for (genvar i=0;i<4;i++) begin : lane
        wire plus = active[4*g+i] && weights[2*i];
        wire minus = active[4*g+i] && weights[2*i+1];
        assign values[i] = (positive[4*g+i] & {9{plus}}) | (negative[4*g+i] & {9{minus}});
      end
      assign a[12*g+:12] = 12'(values[0]);
      assign b[12*g+:12] = 12'(values[1]);
      assign c[12*g+:12] = 12'(values[2]);
      assign d[12*g+:12] = 12'(values[3]);
    end
    m2s_kv260_simd_add pair_sum(.clk(clk), .enable(pipeline[0]), .input_enable(1'b0), .a(a), .b(b),
                              .cascade_in(48'b0), .sum(), .cascade_out(partial));
    m2s_kv260_simd_add #(.CASCADE(1)) quad_sum(
      .clk(clk), .enable(pipeline[1]), .input_enable(pipeline[0]), .a(c), .b(d),
      .cascade_in(partial), .sum(quads), .cascade_out()
    );
    wire [47:0] pairs;
    m2s_kv260_simd_add #(.PAIR24(1)) halves(
      .clk(clk), .enable(1'b1), .input_enable(1'b0), .cascade_in(48'b0), .cascade_out(),
      .a({24'($signed(quads[24+:12])),24'($signed(quads[0+:12]))}),
      .b({24'($signed(quads[36+:12])),24'($signed(quads[12+:12]))}), .sum(pairs));
    wire [12:0] dot;
    m2s_kv260_add add_row(.a(13'($signed(pairs[0+:12]))), .b(13'($signed(pairs[24+:12]))), .sum(dot));
    logic [12:0] result;
    always_ff @(posedge clk) if (pipeline[2]) result <= dot;
    assign scores[13*r+:13] = result;
  end
endmodule
