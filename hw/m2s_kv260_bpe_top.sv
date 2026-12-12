// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

module m2s_kv260_top (
  input wire clk, rst_n,
  input wire [15:0] s_axis_tdata,
  input wire s_axis_tvalid, s_axis_tuser,
  output wire s_axis_tready,
  output logic [15:0] m_axis_tdata,
  output wire m_axis_tvalid, m_axis_tlast,
  input wire m_axis_tready
);
  @CONFIG@
  typedef enum logic [4:0] {IDLE, EMB_READ, EMB_GET, PREP, RUN, DRAIN, WRITE_ROW,
                           ATTN_START, ATTN_WAIT, SELECT_LOCAL, SELECT_GLOBAL, SEND} state_t;
  typedef enum logic [3:0] {ENTRY,Q,K,V,O,F1,F2,EXIT,HEAD} projection_t;
  state_t state;
  projection_t projection;
  logic [1:0] layer;
  logic [9:0] length;
  logic [8:0] position;
  logic [10:0] token;
  logic [3071:0] x, query, keys, values, context_data, mixed;
  logic [767:0] hidden;
  logic [511:0] embedding, exit_features;
  logic [1:0] embed_chunk;
  logic [5:0] row_index;
  logic [4:0] input_block;
  logic [12:0] weight_ptr;
  wire [4:0] last_input = projection == ENTRY || projection == HEAD ? 5'd3 :
                           projection == F2 ? 5'd5 : 5'd23;
  wire [5:0] last_row = projection == HEAD ? 6'd63 : projection == EXIT ? 6'd1 :
                         projection == F1 ? 6'd2 : 6'd11;
  wire attention_done;
  wire [3071:0] attention_out;
  m2s_kv260_bpe_attention attention(
    .clk(clk), .rst_n(rst_n), .start(state == ATTN_START), .value_ready(1'b1), .layer(layer),
    .position(position), .query(query), .key(keys), .value(values),
    .done(attention_done), .context_out(attention_out)
  );

  assign s_axis_tready = state == IDLE && (length < 512 || s_axis_tuser);
  assign m_axis_tvalid = state == SEND;
  assign m_axis_tlast = m_axis_tvalid;
  wire accepting = s_axis_tvalid && s_axis_tready;
  logic [3071:0] features;
  always_comb begin
    case (projection)
      ENTRY: features = {2560'b0,embedding};
      O: features = context_data;
      F1: features = mixed;
      F2: features = {2304'b0,hidden};
      HEAD: features = {2560'b0,exit_features};
      default: features = x;
    endcase
  end
  wire [127:0] input_chunk = features[128*input_block+:128];
  wire [15:0] active;
  for (genvar i=0;i<16;i++) assign active[i] = input_chunk[8*i+:8] != 0;
  wire request_packet = state == RUN && (|active);
  wire fetch = request_packet || state == EMB_READ;
  wire [12:0] rom_address = state == EMB_READ ?
       HEAD_BASE+{5'b0,token[10:5],embed_chunk} : weight_ptr;
  wire [863:0] rom_packet;
  m2s_kv260_bpe_rom rom(.clk(clk),.en(fetch),.address(rom_address),.packet(rom_packet));

  @DECODE_EMBED@
  wire [31:0] embed_signs = unpack(rom_packet[27*token[4:0]+:27]);
  logic [863:0] packet;
  logic [1:0] request;
  logic [5:0] last_packet;
  logic [16*9-1:0] first_operands, operands;
  logic [15:0] first_mask, mask;
  wire dot_valid;
  wire [32*13-1:0] dot_scores;
  m2s_kv260_dot #(.ROWS(32),.ROW_BITS(27)) dot(
    .clk(clk),.rst_n(rst_n),.issue(request[1]),.activations(operands),
    .live_lanes(mask),.packet(packet),.valid(dot_valid),.scores(dot_scores)
  );

  localparam integer ACC=18;
  logic signed [ACC-1:0] accum [0:31];
  wire [2:0] scale = projection == ENTRY ? SHIFT_ENTRY :
       projection == Q ? SHIFT_Q : projection == K ? SHIFT_K :
       projection == V ? SHIFT_V : projection == O ? SHIFT_O :
       projection == F1 ? SHIFT_F1 : projection == F2 ? SHIFT_F2 : SHIFT_EXIT;
  function automatic [7:0] clamp(input logic signed [ACC-1:0] n);
    clamp = n < -128 ? 8'h80 : n > 127 ? 8'h7f : n[7:0];
  endfunction
  wire [255:0] projected;
  for (genvar i=0;i<32;i++) begin : result_lane
    assign projected[8*i+:8] = clamp(accum[i] >>> scale);
    always_ff @(posedge clk) begin
      if (state == PREP) accum[i] <= 0;
      else if (dot_valid && dot_scores[13*i+:13] != 0)
        accum[i] <= accum[i]+ACC'($signed(dot_scores[13*i+:13]));
    end
  end
  for (genvar r=0;r<12;r++) begin : result_chunk
    always_ff @(posedge clk) if (state == WRITE_ROW && row_index == 6'(r)) begin
      case (projection)
        ENTRY: for (int i=0;i<32;i++)
          x[256*r+8*i+:8] <= projected[8*i+:8] +
                             (position[(32*r+i)%9] ? 8'd1 : 8'hff);
        Q: query[256*r+:256] <= projected;
        K: keys[256*r+:256] <= projected;
        V: values[256*r+:256] <= projected;
        O: for (int i=0;i<32;i++)
          mixed[256*r+8*i+:8] <= clamp(ACC'($signed(x[256*r+8*i+:8]))+
                                      ACC'($signed(projected[8*i+:8])));
        F2: for (int i=0;i<32;i++)
          x[256*r+8*i+:8] <= clamp(ACC'($signed(mixed[256*r+8*i+:8]))+
                                  ACC'($signed(projected[8*i+:8])));
        default: ;
      endcase
    end
  end
  for (genvar r=0;r<3;r++) begin : ffn_chunk
    always_ff @(posedge clk) if (state == WRITE_ROW && projection == F1 && row_index == 6'(r))
      for (int i=0;i<32;i++)
        hidden[256*r+8*i+:8] <= projected[8*i+7] ? 8'b0 : projected[8*i+:8];
  end

  logic signed [15:0] local_score [0:7];
  logic [4:0] local_index [0:7];
  logic signed [15:0] best_score;
  logic [10:0] best_index;
  logic signed [15:0] row_score;
  logic [4:0] row_winner;
  for (genvar r=0;r<8;r++) begin : candidate_group
    logic signed [15:0] score;
    logic [4:0] index;
    always_comb begin
      score = 16'(accum[4*r]); index = 5'(4*r);
      for (int i=1;i<4;i++) if (16'(accum[4*r+i]) > score) begin
        score = 16'(accum[4*r+i]); index = 5'(4*r+i);
      end
    end
    always_ff @(posedge clk) if (state == SELECT_LOCAL) begin
      local_score[r] <= score;
      local_index[r] <= index;
    end
  end
  always_comb begin
    row_score = local_score[0]; row_winner = local_index[0];
    for (int i=1;i<8;i++) if (local_score[i] > row_score) begin
      row_score = local_score[i]; row_winner = local_index[i];
    end
  end

`ifndef SYNTHESIS
  // The normal stream emits tokens only. Simulation checks each raw logit.
  /* verilator tracing_off */
  logic [32767:0] logits;
  always_ff @(posedge clk) if (state == SELECT_LOCAL)
    for (int i=0;i<32;i++) logits[512*row_index+16*i+:16] <= 16'(accum[i]);
  /* verilator tracing_on */
`endif

  always_ff @(posedge clk) begin
    if (request_packet) begin
      first_mask <= active;
      for (int i=0;i<16;i++) if (active[i])
        first_operands[9*i+:9] <= 9'($signed(input_chunk[8*i+:8]));
    end
    if (request[0]) begin
      packet <= rom_packet;
      operands <= first_operands;
      mask <= first_mask;
    end
    if (!rst_n) begin
      state <= IDLE;
      length <= 0;
      request <= 0;
      last_packet <= 0;
    end else begin
      request <= {request[0],request_packet};
      last_packet <= {last_packet[4:0],state == RUN && input_block == last_input};
      case (state)
        IDLE: if (accepting) begin
          position <= s_axis_tuser ? 9'b0 : length[8:0];
          length <= s_axis_tuser ? 10'd1 : length+1'b1;
          token <= s_axis_tdata[10:0];
          layer <= 0;
          projection <= ENTRY;
          embed_chunk <= 0;
          row_index <= 0;
          weight_ptr <= 0;
          state <= EMB_READ;
        end
        EMB_READ: state <= EMB_GET;
        EMB_GET: begin
          for (int i=0;i<16;i++)
            embedding[128*embed_chunk+8*i+:8] <= embed_signs[2*i+1] ? 8'hf8 :
                                                embed_signs[2*i] ? 8'h08 : 8'h00;
          embed_chunk <= embed_chunk+1'b1;
          state <= embed_chunk == 3 ? PREP : EMB_READ;
        end
        PREP: begin input_block <= 0; state <= RUN; end
        RUN: begin
          weight_ptr <= weight_ptr+1'b1;
          input_block <= input_block+1'b1;
          if (input_block == last_input) state <= DRAIN;
        end
        DRAIN: if (last_packet[5]) state <= projection == HEAD ? SELECT_LOCAL : WRITE_ROW;
        WRITE_ROW: begin
          state <= PREP;
          row_index <= row_index+1'b1;
          if (row_index == last_row) begin
            row_index <= 0;
            case (projection)
              ENTRY: projection <= Q;
              Q: projection <= K;
              K: projection <= V;
              V: state <= ATTN_START;
              O: projection <= F1;
              F1: projection <= F2;
              F2: begin
                projection <= layer == 3 ? EXIT : Q;
                layer <= layer+1'b1;
              end
              EXIT: begin
                projection <= HEAD;
                best_score <= 16'sh8000;
                best_index <= 0;
              end
              default: ;
            endcase
          end
          if (projection == EXIT) exit_features[256*row_index[0]+:256] <= projected;
        end
        ATTN_START: state <= ATTN_WAIT;
        ATTN_WAIT: if (attention_done) begin
          context_data <= attention_out;
          projection <= O;
          state <= PREP;
        end
        SELECT_LOCAL: state <= SELECT_GLOBAL;
        SELECT_GLOBAL: begin
          if (row_score > best_score) begin
            best_score <= row_score;
            best_index <= {row_index,row_winner};
          end
          row_index <= row_index+1'b1;
          if (row_index == 63) begin
            m_axis_tdata <= {5'b0,(row_score > best_score ? {row_index,row_winner} : best_index)};
            state <= SEND;
          end else state <= PREP;
        end
        SEND: if (m_axis_tready) state <= IDLE;
        default: state <= IDLE;
      endcase
    end
  end
endmodule
