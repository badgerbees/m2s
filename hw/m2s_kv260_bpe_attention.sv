// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

module m2s_kv260_bpe_attention #(
  parameter integer HEADS=6, LAYERS=4, CONTEXT=512,
  parameter bit FOLDED_KV=0, DSP_MIX_DIV=0, OVERLAP_VALUE=0
) (
  input wire clk, rst_n, start, value_ready,
  input wire [$clog2(LAYERS)-1:0] layer,
  input wire [8:0] position,
  input wire [512*HEADS-1:0] query, key, value,
  output wire done,
  output wire [512*HEADS-1:0] context_out
);
  typedef enum logic [3:0] {IDLE, WRITE, SCORE, SCORE_END, WAIT_VALUE, MIX, MIX_END,
                           DIV_INIT, DIV_STEP, RESULT} state_t;
  state_t state;
  logic [9:0] address;
  logic half, write_value;
  logic [2:0] step;
  wire scoring = state == SCORE, mixing = state == MIX;
  wire final_address = address == {position,1'b1};
  logic [3:0] score_valid, score_last;
  logic [2:0] mix_valid, mix_last;
  logic [9:0] score_address [0:3];
  logic mix_half [0:2];
  // Division starts after the last value MAC retires, so both stages can
  // use the same read mux for the two halves of each weighted sum.
  wire weighted_read_half = state == DIV_INIT ? half : mix_half[1];
  localparam integer BANK=2*LAYERS*CONTEXT, CACHE_ADDR=$clog2(2*BANK);
  wire [CACHE_ADDR-1:0] cache_write_address, cache_read_address;
  if (FOLDED_KV) begin : cache_addressing
    logic [CACHE_ADDR-1:0] layer_base, read_index;
    always_ff @(posedge clk) begin
      if (state == IDLE && start) layer_base <= CACHE_ADDR'(int'(layer)*(2*CONTEXT));
      if (state == WRITE && half && (!write_value || OVERLAP_VALUE))
        read_index <= layer_base + (write_value ? CACHE_ADDR'(BANK) : '0);
      else if (state == SCORE_END && score_last[3] && !OVERLAP_VALUE)
        read_index <= layer_base + CACHE_ADDR'(BANK);
      else if (scoring || mixing) read_index <= read_index + 1'b1;
    end
    assign cache_write_address = layer_base + CACHE_ADDR'({position,half}) +
                                 (write_value ? CACHE_ADDR'(BANK) : '0);
    assign cache_read_address = read_index;
  end else begin : no_cache_addressing
    assign cache_write_address = '0;
    assign cache_read_address = '0;
  end
  assign done = state == RESULT;

  function automatic [7:0] clamp(input logic signed [9:0] value);
    clamp = value < -128 ? 8'h80 : value > 127 ? 8'h7f : value[7:0];
  endfunction

  for (genvar h=0;h<HEADS;h++) begin : head
    // A 256-bit half-head per cycle maps each 4K-deep bank to four URAMs.
    (* ram_style="ultra" *) logic [255:0] keys [0:4095], values [0:4095];
    (* ram_style="block" *) logic signed [18:0] scores [0:511];
    logic [255:0] key_q, value_q, value_stage;
    logic signed [18:0] score_q, current_score, peak;
    logic signed [21:0] first_half;
    wire [19:0] distance = 20'(peak)-20'(score_q);
    wire [7:0] exp_weight = distance >= 512 ? 8'b0 : (8'd128 >> distance[8:6]);
    logic [7:0] coefficient;
    logic nonzero;
    logic [16:0] denominator;
    logic [24:0] divisor;
    wire signed [15:0] products [0:31];
    wire signed [19:0] sums [0:3];
    wire signed [21:0] dot = (22'(sums[0])+22'(sums[1]))+(22'(sums[2])+22'(sums[3]));
    wire [255:0] q_half = score_address[0][0] ? query[512*h+256+:256] : query[512*h+:256];
    wire [255:0] key_half = half ? key[512*h+256+:256] : key[512*h+:256];
    wire [255:0] value_half = half ? value[512*h+256+:256] : value[512*h+:256];
    if (FOLDED_KV) begin : folded
      (* ram_style="ultra" *) logic [255:0] cache [0:2*BANK-1];
      logic [255:0] bank_q;
      always_ff @(posedge clk) begin
        if (state == WRITE && rst_n) cache[cache_write_address] <= write_value ? value_half : key_half;
        if ((scoring || mixing) && rst_n) bank_q <= cache[cache_read_address];
      end
      assign key_q = bank_q;
      assign value_q = bank_q;
    end else begin : separate
      always_ff @(posedge clk) begin
        if (state == WRITE && rst_n) begin
          keys[12'({layer,position,half})] <= key_half;
          values[12'({layer,position,half})] <= value_half;
        end
        if (scoring && rst_n) key_q <= keys[12'({layer,address})];
        if (mixing && rst_n) value_q <= values[12'({layer,address})];
      end
    end
    always_ff @(posedge clk) begin
      if (mixing && rst_n) score_q <= scores[address[9:1]];
      if (score_valid[2]) begin
        if (score_address[2][0]) current_score <= 19'((first_half+dot) >>> 3);
        else first_half <= dot;
      end
      if (score_valid[3] && score_address[3][0]) scores[score_address[3][9:1]] <= current_score;
      if (state == WRITE && (!OVERLAP_VALUE || !write_value)) peak <= 19'sh40000;
      else if (score_valid[3] && score_address[3][0] && current_score > peak) peak <= current_score;
      if (mix_valid[0]) begin
        coefficient <= exp_weight;
        if (exp_weight != 0) value_stage <= value_q;
      end
      if (mix_valid[1]) nonzero <= coefficient != 0;
      if (state == SCORE_END && score_last[3]) denominator <= 0;
      else if (mix_valid[1] && !mix_half[1] && coefficient != 0)
        denominator <= denominator+17'(coefficient);
      if (state == DIV_INIT) divisor <= {1'b0,denominator,7'b0};
      else if (state == DIV_STEP) divisor <= divisor >> 1;
    end

    for (genvar i=0;i<32;i++) begin : lane
      (* keep *) logic signed [15:0] qk;
      logic signed [24:0] weighted [0:1];
      wire signed [24:0] division_input = weighted[DSP_MIX_DIV ? weighted_read_half : half];
      logic [24:0] remainder;
      logic negative;
      logic [7:0] quotient;
      wire signed [25:0] difference;
      wire signed [24:0] next_weighted;
      wire valid_trial = DSP_MIX_DIV && negative ? difference <= 0 : !difference[25];
      if (DSP_MIX_DIV) begin : native_mix
        wire [47:0] mac_result, subtract_result;
        m2s_kv260_attention_dsp mac(
          .clk(clk),.ce(mix_valid[1] && coefficient != 0),.add(1'b0),
          .ab({30'($signed(value_stage[8*i+:8])),18'(coefficient)}),
          .c(48'(division_input)),.result(mac_result));
        m2s_kv260_attention_dsp #(.MAC(0)) subtract(
          .clk(clk),.ce(1'b1),.add(negative),.ab(48'(divisor)),
          .c(48'($signed(remainder))),.result(subtract_result));
        assign next_weighted = mac_result[24:0];
        assign difference = subtract_result[25:0];
      end else begin : inferred_mix
        (* keep *) logic signed [16:0] weighted_value;
        always_ff @(posedge clk) if (mix_valid[1] && coefficient != 0)
          weighted_value <= $signed({1'b0,coefficient})*$signed(value_stage[8*i+:8]);
        assign next_weighted = weighted[mix_half[2]]+25'(weighted_value);
        assign difference = $signed({1'b0,remainder})-$signed({1'b0,divisor});
      end
      wire signed [9:0] rounded = negative ? -10'({1'b0,quotient})-10'(remainder != 0) : 10'({1'b0,quotient});
      wire [7:0] clamped = clamp(rounded);
      logic [7:0] left_result;
      assign products[i] = qk;
      assign context_out[512*h+i*8+:8] = left_result;
      assign context_out[512*h+256+i*8+:8] = clamped;
      always_ff @(posedge clk) begin
        if (score_valid[0]) qk <= $signed(q_half[8*i+:8])*$signed(key_q[8*i+:8]);
        if (state == SCORE_END && score_last[3]) begin
          weighted[0] <= 0;
          weighted[1] <= 0;
        end else if (mix_valid[2] && nonzero)
          weighted[mix_half[2]] <= next_weighted;
        if (state == DIV_INIT) begin
          if (half) left_result <= clamped;
          negative <= division_input < 0;
          // The DSP can move a signed remainder toward zero in either direction.
          remainder <= !DSP_MIX_DIV && division_input < 0 ? -division_input : division_input;
          quotient <= 0;
        end else if (state == DIV_STEP && valid_trial) begin
          remainder <= difference[24:0];
          quotient[step] <= 1;
        end
      end
    end
    for (genvar g=0;g<4;g++) begin : octet
      wire signed [16:0] a = 17'(products[8*g])+17'(products[8*g+1]);
      wire signed [16:0] b = 17'(products[8*g+2])+17'(products[8*g+3]);
      wire signed [16:0] c = 17'(products[8*g+4])+17'(products[8*g+5]);
      wire signed [16:0] d = 17'(products[8*g+6])+17'(products[8*g+7]);
      logic signed [19:0] sum;
      always_ff @(posedge clk) if (score_valid[1]) sum <= (20'(a)+20'(b))+(20'(c)+20'(d));
      assign sums[g] = sum;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state <= IDLE;
      score_valid <= 0; score_last <= 0;
      mix_valid <= 0; mix_last <= 0;
    end else begin
      score_valid <= {score_valid[2:0],scoring};
      score_last <= {score_last[2:0],scoring && final_address};
      mix_valid <= {mix_valid[1:0],mixing};
      mix_last <= {mix_last[1:0],mixing && final_address};
      if (scoring) score_address[0] <= address;
      for (int i=1;i<4;i++) if (score_valid[i-1]) score_address[i] <= score_address[i-1];
      if (mixing) mix_half[0] <= address[0];
      for (int i=1;i<3;i++) if (mix_valid[i-1]) mix_half[i] <= mix_half[i-1];
      case (state)
        IDLE: if (start) begin half <= 0; write_value <= 0; state <= WRITE; end
        WRITE: begin
          half <= !half;
          if (half) begin
            if (FOLDED_KV && !OVERLAP_VALUE && !write_value) write_value <= 1;
            else begin
              address <= 0;
              state <= OVERLAP_VALUE && write_value ? MIX : SCORE;
            end
          end
        end
        SCORE: begin
          address <= address+1'b1;
          if (final_address) state <= SCORE_END;
        end
        SCORE_END: if (score_last[3]) begin
          address <= 0;
          state <= OVERLAP_VALUE ? WAIT_VALUE : MIX;
        end
        WAIT_VALUE: if (value_ready) begin
          write_value <= 1;
          state <= WRITE;
        end
        MIX: begin
          address <= address+1'b1;
          if (final_address) state <= MIX_END;
        end
        MIX_END: if (mix_last[2]) begin half <= 0; state <= DIV_INIT; end
        DIV_INIT: begin step <= 7; state <= DIV_STEP; end
        DIV_STEP: begin
          if (step != 0) step <= step-1'b1;
          else if (!half) begin half <= 1; state <= DIV_INIT; end
          else state <= RESULT;
        end
        RESULT: state <= IDLE;
        default: state <= IDLE;
      endcase
    end
  end
endmodule

// The V sum updates alternating half-heads, so its DSP result can feed the
// next update of the same half after the writeback edge.
module m2s_kv260_attention_dsp #(parameter bit MAC=1) (
  input wire clk, ce, add,
  input wire [47:0] ab, c,
  output wire [47:0] result
);
`ifdef SYNTHESIS
  DSP48E2 #(
    .USE_MULT(MAC ? "MULTIPLY" : "NONE"), .PREG(MAC ? 1 : 0),
    .AREG(0), .ACASCREG(0), .BREG(0), .BCASCREG(0), .CREG(0), .DREG(0),
    .ADREG(0), .MREG(0), .INMODEREG(0), .OPMODEREG(0), .ALUMODEREG(0),
    .CARRYINREG(0), .CARRYINSELREG(0)
  ) dsp (
    .CLK(clk), .CEP(ce), .A(ab[47:18]), .B(ab[17:0]), .C(c), .D(27'b0),
    .PCIN(48'b0), .P(result),
    .OPMODE(MAC ? 9'b000110101 : 9'b000110011), .ALUMODE(MAC || add ? 4'b0000 : 4'b0011),
    .INMODE(5'b0), .CARRYINSEL(3'b0), .CARRYIN(1'b0), .CARRYCASCIN(1'b0), .MULTSIGNIN(1'b0),
    .ACIN(30'b0), .BCIN(18'b0), .RSTA(1'b0), .RSTB(1'b0), .RSTC(1'b0), .RSTD(1'b0),
    .RSTM(1'b0), .RSTP(1'b0), .RSTCTRL(1'b0), .RSTALUMODE(1'b0), .RSTINMODE(1'b0), .RSTALLCARRYIN(1'b0),
    .CEA1(1'b0), .CEA2(1'b0), .CEB1(1'b0), .CEB2(1'b0), .CEC(1'b0), .CED(1'b0),
    .CEAD(1'b0), .CEM(1'b0), .CECTRL(1'b0), .CEALUMODE(1'b0), .CEINMODE(1'b0), .CECARRYIN(1'b0)
  );
`else
  if (MAC) begin : multiply_add
    logic signed [47:0] p;
    always_ff @(posedge clk) if (ce) p <= $signed(c)+$signed(ab[44:18])*$signed(ab[17:0]);
    assign result = p;
  end else assign result = add ? c+ab : c-ab;
`endif
endmodule
