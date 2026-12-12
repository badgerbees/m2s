// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

module m2s_kv260_top (
  input wire clk, rst_n,
  input wire [7:0] s_axis_tdata,
  input wire s_axis_tvalid, s_axis_tuser,
  output wire s_axis_tready,
  output logic [7:0] m_axis_tdata,
  output wire m_axis_tvalid, m_axis_tlast,
  input wire m_axis_tready
);
  @CONFIG@
  localparam integer PACKET=ROWS*4*CODE_BITS, ACC=18;
  localparam integer DOT_DEPTH=960/ROWS, DOT_ADDR=$clog2(DOT_DEPTH);
  typedef enum logic [3:0] {IDLE, EMBED, PREP, DELTA_READ, DELTA_WRITE,
                           ROW_READ, ROW_INIT, RUN, DRAIN, ROW_WRITE,
                           ATTN_START, ATTN_WAIT, ARGMAX, SEND} state_t;
  typedef enum logic [2:0] {Q, K, V, O, F1, F2, HEAD} projection_t;
  state_t state;
  projection_t projection;
  logic layer;
  logic [9:0] length;
  logic [8:0] position;
  logic [511:0] x, query, keys, values, context_data, mixed, logits;
  logic [1023:0] hidden;
  wire attention_done;
  wire [511:0] attention_out;
  m2s_kv260_attention attention(
    .clk(clk), .rst_n(rst_n), .start(state == ATTN_START), .layer(layer),
    .position(position), .query(query), .key(keys), .value(values),
    .done(attention_done), .context_out(attention_out)
  );

  assign s_axis_tready = state == IDLE && (length < 512 || s_axis_tuser);
  assign m_axis_tvalid = state == SEND;
  assign m_axis_tlast = m_axis_tvalid;
  wire accepting = s_axis_tready && s_axis_tvalid;

  (* ram_style = "block" *) logic [255:0] embeddings [0:63];
  logic [255:0] embed_word;
  (* ram_style = "block" *) logic [PACKET-1:0] weights [0:WEIGHT_DEPTH-1];
  logic [WEIGHT_ADDR-1:0] weight_ptr;
  logic [PACKET-1:0] packet;
  logic [2:0] pin_ptr;
  wire [PACKET-1:0] pinned_packet;
  @PINNED@
  initial begin
    $readmemh("kv260_embeddings.mem",embeddings);
    $readmemh("kv260_weights.mem",weights);
  end

  // A separate history slot per projection, layer and input block preserves
  // linearity through residuals, clipping and causal attention.
  (* ram_style = "block" *) logic [127:0] history [0:59];
  (* ram_style = "block" *) logic [ROWS*ACC-1:0] previous_dots [0:DOT_DEPTH-1];
  logic [5:0] history_ptr;
  logic [DOT_ADDR-1:0] dot_ptr;
  logic [127:0] previous_input;
  logic [ROWS*ACC-1:0] previous_dot, accumulator;
  logic [143:0] deltas [0:7];
  logic [15:0] masks [0:7];
  logic [2:0] input_block;
  logic [6:0] row_base;
  wire final_block = input_block == (projection == F2 ? 3'd7 : 3'd3);
  wire final_row = 8'(row_base)+8'(ROWS) == (projection == F1 ? 8'd128 : 8'd64);
  logic [1023:0] features;
  always_comb begin
    case (projection)
      F1: features = {512'b0,mixed};
      F2: features = hidden;
      O: features = {512'b0,context_data};
      default: features = {512'b0,x};
    endcase
  end
  wire [127:0] input_word = features[128*input_block+:128];
  wire [127:0] retained_input;
  wire [143:0] delta_word;
  wire [15:0] live_mask;
  for (genvar i=0;i<16;i++) begin : input_lane
    wire signed [7:0] sample = $signed(input_word[8*i+:8]);
    wire signed [7:0] prior = HYBRID && position != 0 ? $signed(previous_input[8*i+:8]) : 8'sd0;
    wire signed [8:0] difference = 9'(sample)-9'(prior);
    assign live_mask[i] = difference > TAU || difference < -TAU;
    assign retained_input[8*i+:8] = live_mask[i] ? sample : prior;
    assign delta_word[9*i+:9] = live_mask[i] ? difference : 9'b0;
  end

  logic issue;
  logic [143:0] operands;
  logic [15:0] live_lanes;
  logic [4:0] last_packet;
  wire dot_valid;
  wire [ROWS*13-1:0] dot_result;
  m2s_kv260_dot #(.ROWS(ROWS),.CODE_BITS(CODE_BITS)) dot(
    .clk(clk), .rst_n(rst_n), .issue(issue), .activations(operands),
    .live_lanes(live_lanes), .packet(packet), .valid(dot_valid), .scores(dot_result)
  );
  // Static selection of one input block. Disabled blocks never enter the
  // decoder or lane pipeline, and individual zero ternaries never update products.
  wire [15:0] issued_mask = masks[input_block];
  wire issue_block = state == RUN && (|issued_mask);
  wire pinned = HYBRID && projection == HEAD;
  wire [2:0] shift_amount = projection == Q ? SHIFT_Q : projection == K ? SHIFT_K :
        projection == V ? SHIFT_V : projection == O ? SHIFT_O :
        projection == F1 ? SHIFT_F1 : projection == F2 ? SHIFT_F2 : SHIFT_HEAD;
  wire [ROWS*8-1:0] projected;
  wire [ROWS*8-1:0] residual_o, residual_f;
  function automatic [7:0] saturate(input logic signed [ACC-1:0] v);
    saturate = v < -128 ? 8'h80 : v > 127 ? 8'h7f : v[7:0];
  endfunction
  for (genvar r=0;r<ROWS;r++) begin : result_row
    wire signed [ACC-1:0] value = $signed(accumulator[ACC*r+:ACC]) >>> shift_amount;
    wire signed [7:0] bounded = $signed(saturate(value));
    wire signed [7:0] base_o = $signed(x[8*(int'(row_base)+r)+:8]);
    wire signed [7:0] base_f = $signed(mixed[8*(int'(row_base)+r)+:8]);
    assign projected[8*r+:8] = bounded;
    assign residual_o[8*r+:8] = saturate(ACC'(base_o)+ACC'(bounded));
    assign residual_f[8*r+:8] = saturate(ACC'(base_f)+ACC'(bounded));
    always_ff @(posedge clk) begin
      if (state == ROW_INIT)
        accumulator[ACC*r+:ACC] <= HYBRID && position != 0 ? previous_dot[ACC*r+:ACC] : 18'b0;
      else if (dot_valid && dot_result[13*r+:13] != 0)
        accumulator[ACC*r+:ACC] <= $signed(accumulator[ACC*r+:ACC]) +
                                   ACC'($signed(dot_result[13*r+:13]));
    end
  end

  logic [5:0] logit_index, best_index;
  logic signed [7:0] best_logit;
  wire signed [7:0] candidate = $signed(logits[8*logit_index+:8]);
  wire better = candidate > best_logit;
  always_ff @(posedge clk) begin
    if (accepting) embed_word <= embeddings[s_axis_tdata[5:0]];
    if (issue_block) begin
      packet <= pinned ? pinned_packet : weights[weight_ptr];
      for (int i=0;i<16;i++) if (issued_mask[i])
        operands[9*i+:9] <= deltas[input_block][9*i+:9];
      live_lanes <= issued_mask;
    end
    if (HYBRID && state == DELTA_READ) previous_input <= history[history_ptr];
    if (HYBRID && state == DELTA_WRITE && (position == 0 || (|live_mask)))
      history[history_ptr] <= retained_input;
    if (HYBRID && state == ROW_READ) previous_dot <= previous_dots[dot_ptr];
    if (HYBRID && state == ROW_WRITE && (position == 0 || accumulator != previous_dot))
      previous_dots[dot_ptr] <= accumulator;
    if (!rst_n) begin
      state <= IDLE;
      length <= 0;
      issue <= 0;
      last_packet <= 0;
    end else begin
      issue <= issue_block;
      last_packet <= {last_packet[3:0],state == RUN && final_block};
      case (state)
        IDLE: if (accepting) begin
          position <= s_axis_tuser ? 9'd0 : length[8:0];
          length <= s_axis_tuser ? 10'd1 : length+1'b1;
          layer <= 0;
          projection <= Q;
          history_ptr <= 0;
          dot_ptr <= 0;
          weight_ptr <= 0;
          pin_ptr <= 0;
          state <= EMBED;
        end
        EMBED: begin
          for (int i=0;i<64;i++)
            x[8*i+:8] <= 8'($signed(embed_word[4*i+:4])) +
                         (position[i%9] ? 8'd1 : 8'hff);
          state <= PREP;
        end
        PREP: begin input_block <= 0; row_base <= 0; state <= DELTA_READ; end
        DELTA_READ: state <= DELTA_WRITE;
        DELTA_WRITE: begin
          deltas[input_block] <= delta_word;
          masks[input_block] <= live_mask;
          history_ptr <= history_ptr+1'b1;
          input_block <= input_block+1'b1;
          state <= final_block ? ROW_READ : HYBRID ? DELTA_READ : DELTA_WRITE;
        end
        ROW_READ: state <= ROW_INIT;
        ROW_INIT: begin input_block <= 0; state <= RUN; end
        RUN: begin
          if (pinned) pin_ptr <= pin_ptr+1'b1;
          else weight_ptr <= weight_ptr+1'b1;
          input_block <= input_block+1'b1;
          if (final_block) state <= DRAIN;
        end
        DRAIN: if (last_packet[4]) state <= ROW_WRITE;
        ROW_WRITE: begin
          dot_ptr <= dot_ptr+1'b1;
          case (projection)
            Q: query[8*row_base+:ROWS*8] <= projected;
            K: keys[8*row_base+:ROWS*8] <= projected;
            V: values[8*row_base+:ROWS*8] <= projected;
            O: mixed[8*row_base+:ROWS*8] <= residual_o;
            F1: for (int j=0;j<ROWS;j++)
              hidden[8*(int'(row_base)+j)+:8] <= projected[8*j+7] ? 8'b0 : projected[8*j+:8];
            F2: x[8*row_base+:ROWS*8] <= residual_f;
            HEAD: logits[8*row_base+:ROWS*8] <= projected;
            default: ;
          endcase
          row_base <= row_base+7'(ROWS);
          if (!final_row) state <= ROW_READ;
          else begin
            state <= PREP;
            case (projection)
              Q: projection <= K;
              K: projection <= V;
              V: state <= ATTN_START;
              O: projection <= F1;
              F1: projection <= F2;
              F2: begin projection <= layer ? HEAD : Q; layer <= 1; end
              HEAD: begin
                logit_index <= 0;
                best_index <= 0;
                best_logit <= 8'sh80;
                state <= ARGMAX;
              end
              default: ;
            endcase
          end
        end
        ATTN_START: state <= ATTN_WAIT;
        ATTN_WAIT: if (attention_done) begin
          context_data <= attention_out;
          projection <= O;
          state <= PREP;
        end
        ARGMAX: begin
          if (better) begin best_logit <= candidate; best_index <= logit_index; end
          logit_index <= logit_index+1'b1;
          if (logit_index == 63) begin
            m_axis_tdata <= {2'b0,better ? logit_index : best_index};
            state <= SEND;
          end
        end
        SEND: if (m_axis_tready) state <= IDLE;
        default: state <= IDLE;
      endcase
    end
  end
endmodule
