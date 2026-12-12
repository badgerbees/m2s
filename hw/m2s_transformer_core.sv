// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

// One norm-free residual Transformer block with a 16-wide causal attention head.
module m2s_transformer_core (
  input wire clk, rst, token_valid,
  input wire [4:0] token,
  output wire ready,
  output logic out_valid, out_last,
  output logic signed [7:0] out_data
);
  localparam integer MAX_SEQ = 128;
  localparam integer ROM_AW = $clog2(@WEIGHT_WORDS@);
  localparam bit CODEBOOK = @CODEBOOK@ != 0;
  typedef enum logic [4:0] {IDLE, EMBED, P_INIT, P_FETCH, P_ACC, P_STORE, K_WRITE,
    SCORE_READ, SCORE_LANE, SCORE_DRAIN, SCORE_STORE, MIX_READ, MIX_WEIGHT, MIX_LANE, MIX_DRAIN,
    DIV_INIT, DIV_STEP, DIV_WRITE} phase_t;
  phase_t phase;
  typedef enum logic [2:0] {Q, K, V, ATT_OUT, FF_IN, FF_OUT, HEAD} projection_t;
  projection_t projection;

  logic [7:0] length;
  wire [6:0] position = length[6:0];
  assign ready = !rst && phase == IDLE && length < 8'(MAX_SEQ);

  (* ram_style = "block" *) logic [@WEIGHT_BITS@-1:0] weights [0:@WEIGHT_WORDS@-1];
  (* ram_style = "block" *) logic [63:0] embeddings [0:31];
  (* ram_style = "block" *) logic signed [17:0] scores [0:MAX_SEQ-1];
  initial begin
    $readmemh("transformer_weights.mem", weights);
    $readmemh("embedding.mem", embeddings);
  end
  @DECODE@

  logic [63:0] embedding_q;
  logic [127:0] query, key, value;
  wire [127:0] cached_key, cached_value;
  logic signed [7:0] input_vec [0:15];
  logic signed [7:0] context_vec [0:15];
  logic signed [7:0] residual [0:15];
  logic signed [7:0] ff_vec [0:31];
  logic signed [7:0] final_vec [0:15];
  logic [11:0] weight_index;
  logic [1:0] weight_lane;
  logic [@WEIGHT_BITS@-1:0] weight_q;
  logic [4:0] tap, row;
  logic signed [15:0] projection_sum;
  logic signed [7:0] feature_q, feature;
  (* keep *) logic signed [7:0] residual_q;
  logic [6:0] cache_index;
  logic [3:0] lane;

  m2s_kv_cache #(.MAX_SEQ(MAX_SEQ)) cache (
    .clk(clk), .write_en(!rst && phase == K_WRITE), .write_addr(position),
    .read_en(!rst && (phase == SCORE_READ || phase == MIX_READ)), .read_addr(cache_index),
    .key_in(key), .value_in(value), .key_out(cached_key), .value_out(cached_value)
  );
  function automatic [7:0] sat8(input logic signed [16:0] n);
    sat8 = n < -128 ? 8'h80 : n > 127 ? 8'h7f : n[7:0];
  endfunction
  function automatic [7:0] add_sat8(input logic signed [7:0] a,b);
    logic signed [8:0] sum;
    sum = 9'(a) + 9'(b);
    add_sat8 = sum[8] == sum[7] ? sum[7:0] : sum[8] ? 8'h80 : 8'h7f;
  endfunction
  wire signed [7:0] projected = $signed(sat8(17'(projection_sum) >>> 1));
  wire [1:0] weight;
  if (CODEBOOK) begin : coded_weight
    wire [7:0] decoded = decode_weight(weight_q);
    assign weight = decoded[2*weight_lane +: 2];
  end else begin : direct_weight
    assign weight = weight_q[1:0];
  end
  always_comb begin
    case (projection)
      Q, K, V: feature = input_vec[tap[3:0]];
      ATT_OUT: feature = context_vec[tap[3:0]];
      FF_IN: feature = residual[tap[3:0]];
      FF_OUT: feature = ff_vec[tap];
      default: feature = final_vec[tap[3:0]];
    endcase
  end
  wire [4:0] final_tap = projection == FF_OUT ? 5'd31 : 5'd15;
  wire [4:0] final_row = projection == FF_IN || projection == HEAD ? 5'd31 : 5'd15;
  wire signed [15:0] product = weight[1] ? -16'(feature_q) : 16'(feature_q);

  logic signed [19:0] score_sum;
  (* keep *) logic signed [7:0] q_lane, k_lane, v_lane;
  (* keep *) logic signed [15:0] qk;
  logic [1:0] score_valid, score_last, mix_valid, mix_last;
  wire signed [17:0] score = 18'(score_sum >>> 2);
  logic signed [17:0] peak, score_q;
  wire [18:0] distance = 19'(peak) - 19'(score_q);
  wire [7:0] exponential = distance >= 256 ? 8'd0 : 8'd128 >> distance[7:5];
  logic [7:0] coefficient;
  logic [14:0] denominator;
  logic signed [23:0] weighted [0:15];
  (* keep *) logic signed [16:0] weighted_product;
  logic [3:0] mix_index, mix_index_q;
  logic [23:0] remainder;
  logic negative;
  logic [7:0] quotient;
  logic [2:0] quotient_bit;
  logic [23:0] trial;
  wire signed [24:0] division_difference = $signed({1'b0,remainder}) - $signed({1'b0,trial});
  wire signed [16:0] average = negative ? -17'({1'b0,quotient}) - 17'(remainder != 0) : 17'({1'b0,quotient});

  always_ff @(posedge clk) begin
    if (ready && token_valid) embedding_q <= embeddings[token];
    if (phase == P_INIT && projection == ATT_OUT) residual_q <= input_vec[row[3:0]];
    if (phase == P_INIT && projection == FF_OUT) residual_q <= residual[row[3:0]];
    if (phase == P_FETCH && !rst) begin
      if (!CODEBOOK || weight_index[1:0] == 0)
        weight_q <= weights[CODEBOOK ? ROM_AW'(weight_index >> 2) : ROM_AW'(weight_index)];
      weight_lane <= weight_index[1:0];
      feature_q <= feature;
    end
    if (phase == SCORE_STORE && !rst) scores[cache_index] <= score;
    if (phase == MIX_READ && !rst) score_q <= scores[cache_index];
    if (phase == SCORE_LANE) begin
      q_lane <= $signed(query[8*lane +: 8]);
      k_lane <= $signed(cached_key[8*lane +: 8]);
    end
    if (score_valid[0]) qk <= 16'(q_lane) * 16'(k_lane);
    if (phase == MIX_LANE && coefficient != 0) begin
      v_lane <= $signed(cached_value[8*lane +: 8]);
      mix_index <= lane;
    end
    if (mix_valid[0] && coefficient != 0) begin
      weighted_product <= $signed({1'b0,coefficient}) * v_lane;
      mix_index_q <= mix_index;
    end
  end

  always_ff @(posedge clk) begin
    out_valid <= 0;
    out_last <= 0;
    if (rst) begin
      phase <= IDLE;
      length <= 0;
      score_valid <= 0;
      score_last <= 0;
      mix_valid <= 0;
      mix_last <= 0;
    end else begin
      score_valid <= {score_valid[0],phase == SCORE_LANE};
      score_last <= {score_last[0],phase == SCORE_LANE && lane == 15};
      mix_valid <= {mix_valid[0],phase == MIX_LANE};
      mix_last <= {mix_last[0],phase == MIX_LANE && lane == 15};
      if (score_valid[1]) score_sum <= score_sum + 20'(qk);
      if (mix_valid[1] && coefficient != 0) weighted[mix_index_q] <= weighted[mix_index_q] + 24'(weighted_product);
      case (phase)
        IDLE: if (ready && token_valid) begin
          weight_index <= 0;
          row <= 0;
          projection <= Q;
          phase <= EMBED;
        end
        EMBED: begin
          for (int i = 0; i<16; i++)
            input_vec[i] <= 8'($signed(embedding_q[4*i +: 4])) + (position[i%7] ? 8'sd1 : -8'sd1);
          phase <= P_INIT;
        end
        P_INIT: begin
          projection_sum <= 0;
          tap <= 0;
          phase <= P_FETCH;
        end
        P_FETCH: begin
          weight_index <= weight_index + 1'b1;
          phase <= P_ACC;
        end
        P_ACC: begin
          if (|weight) projection_sum <= projection_sum + product;
          tap <= tap + 1'b1;
          phase <= tap == final_tap ? P_STORE : P_FETCH;
        end
        P_STORE: begin
          phase <= P_INIT;
          row <= row + 1'b1;
          case (projection)
            Q: query[8*row[3:0] +: 8] <= projected;
            K: key[8*row[3:0] +: 8] <= projected;
            V: value[8*row[3:0] +: 8] <= projected;
            ATT_OUT: residual[row[3:0]] <= add_sat8(residual_q,projected);
            FF_IN: ff_vec[row] <= projected < 0 ? 8'sd0 : projected;
            FF_OUT: final_vec[row[3:0]] <= add_sat8(residual_q,projected);
            HEAD: begin
              out_data <= projected;
              out_valid <= 1;
              out_last <= row == final_row;
            end
            default: ;
          endcase
          if (row == final_row) begin
            row <= 0;
            case (projection)
              Q: projection <= K;
              K: projection <= V;
              V: begin projection <= ATT_OUT; phase <= K_WRITE; end
              ATT_OUT: projection <= FF_IN;
              FF_IN: projection <= FF_OUT;
              FF_OUT: projection <= HEAD;
              HEAD: begin length <= length + 1'b1; phase <= IDLE; end
              default: phase <= IDLE;
            endcase
          end
        end
        K_WRITE: begin
          cache_index <= 0;
          peak <= 18'sh20000;
          phase <= SCORE_READ;
        end
        SCORE_READ: begin
          lane <= 0;
          score_sum <= 0;
          phase <= SCORE_LANE;
        end
        SCORE_LANE: begin
          lane <= lane + 1'b1;
          if (lane == 15) phase <= SCORE_DRAIN;
        end
        SCORE_DRAIN: if (score_last[1]) phase <= SCORE_STORE;
        SCORE_STORE: begin
          if (score > peak) peak <= score;
          cache_index <= cache_index + 1'b1;
          phase <= SCORE_READ;
          if (cache_index == position) begin
            cache_index <= 0;
            denominator <= 0;
            for (int i = 0; i < 16; i++) weighted[i] <= 0;
            phase <= MIX_READ;
          end
        end
        MIX_READ: phase <= MIX_WEIGHT;
        MIX_WEIGHT: begin
          coefficient <= exponential;
          denominator <= denominator + 15'(exponential);
          lane <= 0;
          phase <= MIX_LANE;
        end
        MIX_LANE: begin
          lane <= lane + 1'b1;
          if (lane == 15) phase <= MIX_DRAIN;
        end
        MIX_DRAIN: if (mix_last[1]) begin
          cache_index <= cache_index + 1'b1;
          phase <= cache_index == position ? DIV_INIT : MIX_READ;
        end
        DIV_INIT: begin
          negative <= weighted[lane] < 0;
          remainder <= weighted[lane] < 0 ? -weighted[lane] : weighted[lane];
          quotient <= 0;
          quotient_bit <= 7;
          trial <= {2'b0,denominator,7'b0};
          phase <= DIV_STEP;
        end
        DIV_STEP: begin
          if (!division_difference[24]) begin
            remainder <= division_difference[23:0];
            quotient[quotient_bit] <= 1;
          end
          trial <= trial >> 1;
          quotient_bit <= quotient_bit - 1'b1;
          if (quotient_bit == 0) phase <= DIV_WRITE;
        end
        DIV_WRITE: begin
          context_vec[lane] <= $signed(sat8(average));
          lane <= lane + 1'b1;
          phase <= lane == 15 ? P_INIT : DIV_INIT;
        end
        default: phase <= IDLE;
      endcase
    end
  end
endmodule
