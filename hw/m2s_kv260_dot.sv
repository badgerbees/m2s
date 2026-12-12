// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

// Use the native eight-bit carry primitive for the upper projection tree.
module m2s_kv260_add #(parameter integer N = 13) (
  input wire [N-1:0] a,b,
  output wire [N-1:0] sum
);
`ifdef SYNTHESIS
  localparam integer BLOCKS = (N+7)/8, W=8*BLOCKS;
  wire [W-1:0] aa, bb, result;
  assign aa = W'(a);
  assign bb = W'(b);
  wire [BLOCKS:0] carry_chain;
  assign carry_chain[0] = 0;
  for (genvar i=0;i<BLOCKS;i++) begin : native_carry
    wire [7:0] carry_out;
    CARRY8 #(.CARRY_TYPE("SINGLE_CY8")) carry_cell (
      .CI(carry_chain[i]), .CI_TOP(1'b0), .DI(aa[8*i+:8]),
      .S(aa[8*i+:8]^bb[8*i+:8]), .CO(carry_out), .O(result[8*i+:8])
    );
    assign carry_chain[i+1] = carry_out[7];
  end
  assign sum = result[N-1:0];
`else
  assign sum = a+b;
`endif
endmodule

module m2s_kv260_dot #(
  parameter integer ROWS=32,
  parameter integer CODE_BITS=7,
  parameter integer ROW_BITS=4*CODE_BITS
) (
  input wire clk,rst_n,issue,
  input wire [16*9-1:0] activations,
  input wire [16-1:0] live_lanes,
  input wire [ROWS*ROW_BITS-1:0] packet,
  output wire valid,
  output wire [ROWS*13-1:0] scores
);
  @DECODE@
  logic [3:0] pipeline;
  logic [16*9-1:0] operands;
  logic [15:0] active_lanes;
  always_ff @(posedge clk) begin
    if (!rst_n) pipeline <= 0;
    else pipeline <= {pipeline[2:0],issue};
    if (issue) begin
      for (int i=0;i<16;i++) if (live_lanes[i])
        operands[9*i+:9] <= activations[9*i+:9];
      active_lanes <= live_lanes;
    end
  end
  assign valid = pipeline[3];

  for (genvar r=0;r<ROWS;r++) begin : output_row
    wire signed [10:0] quads [0:3];
    wire [31:0] row_weights = unpack(packet[r*ROW_BITS+:ROW_BITS]);
    for (genvar g=0;g<4;g++) begin : group
      (* keep *) logic [7:0] weights;
      always_ff @(posedge clk) if (issue && (|live_lanes[4*g+:4]))
        weights <= row_weights[8*g+:8];
      wire signed [8:0] products [0:3];
      for (genvar i=0;i<4;i++) begin : lane
        wire [1:0] weight = weights[2*i+:2];
        wire signed [8:0] x = $signed(operands[(4*g+i)*9+:9]);
        wire enabled = active_lanes[4*g+i] && (|weight);
        logic signed [8:0] product;
        logic live;
        always_ff @(posedge clk) if (pipeline[0]) begin
          live <= enabled;
          if (enabled) product <= weight[1] ? -x : x;
        end
        assign products[i] = live ? product : 9'sd0;
      end
      wire signed [9:0] left = 10'(products[0])+10'(products[1]);
      wire signed [9:0] right = 10'(products[2])+10'(products[3]);
      logic signed [10:0] quad;
      always_ff @(posedge clk) if (pipeline[1]) quad <= 11'(left)+11'(right);
      assign quads[g] = quad;
    end
    wire signed [11:0] lo = 12'(quads[0])+12'(quads[1]);
    wire signed [11:0] hi = 12'(quads[2])+12'(quads[3]);
    wire [12:0] result;
    m2s_kv260_add add_tree (.a(13'(lo)),.b(13'(hi)),.sum(result));
    logic [12:0] row_score;
    always_ff @(posedge clk) if (pipeline[2]) row_score <= result;
    // The consumer takes the registered tree result in the same cycle as `valid`.
    assign scores[13*r+:13] = row_score;
  end
endmodule
