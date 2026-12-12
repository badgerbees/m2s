// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

// Four simultaneous 16-lane heads, each with separate key/value UltraRAM banks.
module m2s_kv260_attention (
  input wire clk, rst_n, start, layer,
  input wire [8:0] position,
  input wire [511:0] query, key, value,
  output wire done,
  output wire [511:0] context_out
);
  typedef enum logic [3:0] {IDLE, WRITE_KV, SCORE_SCAN, SCORE_DRAIN, MIX_SCAN,
                           MIX_DRAIN, DIV_INIT, DIV_STEP, RESULT} state_t;
  state_t state;
  logic [8:0] address;
  wire score_issue = state == SCORE_SCAN;
  wire mix_issue = state == MIX_SCAN;
  logic [3:0] score_valid, score_last;
  logic [2:0] mix_valid, mix_last;
  logic [8:0] score_index [0:3];
  logic [2:0] step;
  assign done = state == RESULT;

  function automatic [7:0] clamp8(input logic signed [9:0] x);
    clamp8 = x < -128 ? 8'h80 : x > 127 ? 8'h7f : x[7:0];
  endfunction

  for (genvar h = 0; h < 4; h++) begin : head
    (* ram_style = "ultra" *) logic [127:0] keys [0:1023];
    (* ram_style = "ultra" *) logic [127:0] values [0:1023];
    (* ram_style = "block" *) logic signed [17:0] scores [0:511];
    logic [127:0] key_q, value_q, value_stage;
    logic signed [17:0] score_q, peak, scored;
    wire [18:0] distance = 19'(peak) - 19'(score_q);
    wire [7:0] exp_weight = distance >= 256 ? 8'd0 : (8'd128 >> distance[7:4]);
    logic [7:0] coefficient;
    logic use_product;
    logic [16:0] denominator;
    logic [24:0] divisor;
    wire signed [17:0] qk_quad [0:3];
    wire signed [15:0] qk [0:15];
    wire signed [18:0] score_left = 19'(qk_quad[0]) + 19'(qk_quad[1]);
    wire signed [18:0] score_right = 19'(qk_quad[2]) + 19'(qk_quad[3]);
    wire signed [19:0] dot_score = 20'(score_left) + 20'(score_right);

    always_ff @(posedge clk) begin
      if (state == WRITE_KV && rst_n) begin
        keys[{layer,position}] <= key[128*h +: 128];
        values[{layer,position}] <= value[128*h +: 128];
      end
      if (score_issue && rst_n) key_q <= keys[{layer,address}];
      if (mix_issue && rst_n) begin
        value_q <= values[{layer,address}];
        score_q <= scores[address];
      end
      if (score_valid[2]) scored <= 18'(dot_score >>> 2);
      if (score_valid[3]) scores[score_index[3]] <= scored;
      if (state == WRITE_KV) peak <= 18'sh20000;
      else if (score_valid[3] && scored > peak) peak <= scored;
      if (mix_valid[0]) begin
        coefficient <= exp_weight;
        if (exp_weight != 0) value_stage <= value_q;
      end
      if (mix_valid[1]) use_product <= coefficient != 0;
      if (state == SCORE_DRAIN && score_last[3]) denominator <= 0;
      else if (mix_valid[1] && coefficient != 0) denominator <= denominator + 17'(coefficient);
      if (state == DIV_INIT) divisor <= {1'b0,denominator,7'b0};
      else if (state == DIV_STEP) divisor <= divisor >> 1;
    end

    for (genvar i = 0; i < 16; i++) begin : lane
      (* keep *) logic signed [15:0] product_qk;
      (* keep *) logic signed [16:0] product_v;
      logic signed [24:0] weighted;
      logic [24:0] remainder;
      logic negative;
      logic [7:0] quotient;
      wire signed [25:0] difference = $signed({1'b0,remainder}) - $signed({1'b0,divisor});
      wire signed [9:0] average = negative ? -10'({1'b0,quotient}) - 10'(remainder != 0) : 10'({1'b0,quotient});
      assign qk[i] = product_qk;
      assign context_out[128*h+8*i +: 8] = clamp8(average);
      always_ff @(posedge clk) begin
        if (score_valid[0]) product_qk <= $signed(query[128*h+8*i +: 8]) * $signed(key_q[8*i +: 8]);
        if (mix_valid[1] && coefficient != 0)
          product_v <= $signed({1'b0,coefficient}) * $signed(value_stage[8*i +: 8]);
        if (state == SCORE_DRAIN && score_last[3]) weighted <= 0;
        else if (mix_valid[2] && use_product) weighted <= weighted + 25'(product_v);
        if (state == DIV_INIT) begin
          negative <= weighted < 0;
          remainder <= weighted < 0 ? -weighted : weighted;
          quotient <= 0;
        end else if (state == DIV_STEP && !difference[25]) begin
          remainder <= difference[24:0];
          quotient[step] <= 1;
        end
      end
    end

    for (genvar g = 0; g < 4; g++) begin : quad
      wire signed [16:0] left = 17'(qk[4*g]) + 17'(qk[4*g+1]);
      wire signed [16:0] right = 17'(qk[4*g+2]) + 17'(qk[4*g+3]);
      logic signed [17:0] sum;
      always_ff @(posedge clk) if (score_valid[1]) sum <= 18'(left) + 18'(right);
      assign qk_quad[g] = sum;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state <= IDLE;
      score_valid <= 0;
      score_last <= 0;
      mix_valid <= 0;
      mix_last <= 0;
    end else begin
      score_valid <= {score_valid[2:0],score_issue};
      score_last <= {score_last[2:0],score_issue && address == position};
      if (score_issue) score_index[0] <= address;
      for (int i=1;i<4;i++) if (score_valid[i-1]) score_index[i] <= score_index[i-1];
      mix_valid <= {mix_valid[1:0],mix_issue};
      mix_last <= {mix_last[1:0],mix_issue && address == position};
      case (state)
        IDLE: if (start) state <= WRITE_KV;
        WRITE_KV: begin address <= 0; state <= SCORE_SCAN; end
        SCORE_SCAN: begin
          address <= address + 1'b1;
          if (address == position) state <= SCORE_DRAIN;
        end
        SCORE_DRAIN: if (score_last[3]) begin address <= 0; state <= MIX_SCAN; end
        MIX_SCAN: begin
          address <= address + 1'b1;
          if (address == position) state <= MIX_DRAIN;
        end
        MIX_DRAIN: if (mix_last[2]) state <= DIV_INIT;
        DIV_INIT: begin step <= 7; state <= DIV_STEP; end
        DIV_STEP: begin
          step <= step - 1'b1;
          if (step == 0) state <= RESULT;
        end
        RESULT: state <= IDLE;
        default: state <= IDLE;
      endcase
    end
  end
endmodule
