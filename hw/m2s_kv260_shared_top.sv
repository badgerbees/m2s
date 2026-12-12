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
  localparam integer ACC=18, W=PACKET_BITS, GROUP_SIZE=ROWS==2 ? 2 : 4;
  localparam integer ROW_LOG=$clog2(WORD_ROWS), BOOT_SHIFT=$clog2(W/16);
  localparam bit WIDE=ROWS>=64, STREAM=ROWS==128;
  typedef enum logic [3:0] {BOOT,IDLE,EMB_READ,EMB_GET,EMB_DECODE,PREP,RUN,DRAIN,WRITE_ROW,
                           ATTN_START,ATTN_WAIT,SELECT_LOCAL,SELECT_GLOBAL,SEND} state_t;
  typedef enum logic [3:0] {ENTRY,Q,K,V,O,F1,F2,EXIT,HEAD} projection_t;
  state_t state;
  projection_t projection;
  logic [2:0] layer;
  logic [6:0] length, input_block;
  logic [8:0] position;
  logic [10:0] token, row_base, best_index, issue_row;
  logic commit;
  wire head_group_last;
  logic [3:0] head_group;
  logic [13:0] projection_base, row_offset;
  logic [1:0] embed_chunk;
  logic [4095:0] x, query, keys, values, context_data, mixed;
  logic [12287:0] hidden;
  logic [511:0] embedding, exit_features;
  wire attention_done;
  wire [4095:0] attention_out;
  assign s_axis_tready = state == BOOT || (state == IDLE && (length < 96 || s_axis_tuser));
  assign m_axis_tvalid = state == SEND;
  assign m_axis_tlast = m_axis_tvalid;
  wire accepting = s_axis_tvalid && s_axis_tready;

  logic [W-17:0] boot_packet;
  logic [BOOT_SHIFT-1:0] boot_fragment;
  logic [12:0] boot_address;
  wire boot_write = state == BOOT && accepting && boot_fragment == BOOT_SHIFT'(W/16-1);
  wire [W-1:0] boot_data = {s_axis_tdata,boot_packet};
  wire [6:0] columns = projection == ENTRY || projection == HEAD ? 7'd4 :
                       projection == F2 ? 7'd96 : 7'd32;
  wire [11:0] next_row = 12'(row_base)+12'(ROWS);
  wire [11:0] row_limit = projection == HEAD ? 12'd2048 : projection == EXIT ? 12'd64 :
                           projection == F1 ? 12'd1536 : 12'd512;
  wire end_row = next_row >= row_limit;
  wire write_row = STREAM ? commit && projection != HEAD : state == WRITE_ROW;
  wire start_attention = STREAM ? write_row && end_row && projection == K : state == ATTN_START;
  m2s_kv260_bpe_attention #(
    .HEADS(8),.LAYERS(6),.CONTEXT(96),.FOLDED_KV(1),.DSP_MIX_DIV(STREAM),.OVERLAP_VALUE(STREAM)
  ) attention(
    .clk(clk),.rst_n(rst_n),.start(start_attention),.value_ready(state == ATTN_WAIT),
    .layer(layer),.position(position),.query(query),.key(keys),.value(values),
    .done(attention_done),.context_out(attention_out)
  );
  wire select_local = state == SELECT_LOCAL;
  wire capture_logits = STREAM ? commit && projection == HEAD : select_local;
  wire select_global, selected_head_last;
  wire [10:0] selected_head_row;
  wire [13:0] attn_base = ATTN_BASE+14'(layer[2:1])*14'(4*ATTN_WORDS);
  wire attn_projection = projection == Q || projection == K || projection == V || projection == O;
  wire pin_phase = WIDE && (projection == F1 || projection == F2 || (STREAM && attn_projection));
  // The FFN reads a different vector from the one it writes. While a row
  // group commits, launch the next group's pin and RAM fetch together.
  wire advance_ff = !STREAM && pin_phase && state == WRITE_ROW && !end_row;
  wire prefetch = state == PREP || advance_ff;
  wire pinned_issue = pin_phase && (STREAM ? state == RUN && input_block == 0 : prefetch);
  wire memory_issue = (state == RUN && !(STREAM && pinned_issue)) || (WIDE && !STREAM && prefetch);
  wire [6:0] memory_block = !STREAM && prefetch ? 7'(pin_phase) : input_block;
  wire [13:0] fetch_offset = row_offset+(advance_ff ? 14'(columns)-14'd1 : 14'd0);
  wire [127:0] pin_chunk = projection == F2 ? hidden[127:0] : mixed[127:0];
  wire [127:0] hidden_chunk, x_chunk, mixed_chunk;
  logic [127:0] input_chunk;
  always_comb begin
    case (projection)
      ENTRY: input_chunk = embedding[128*memory_block[1:0]+:128];
      O: input_chunk = context_data[128*memory_block[4:0]+:128];
      F1: input_chunk = mixed_chunk;
      F2: input_chunk = hidden_chunk;
      HEAD: input_chunk = exit_features[128*memory_block[1:0]+:128];
      default: input_chunk = x_chunk;
    endcase
  end
  wire [15:0] active;
  for (genvar i=0;i<16;i++) assign active[i] = input_chunk[8*i+:8] != 0;
  wire request_packet = memory_issue && (|active);
  wire [13:0] rom_address = state == EMB_READ ? HEAD_BASE+((14'(token)>>ROW_LOG)<<2)+14'(embed_chunk) :
                                         projection_base+fetch_offset+14'(memory_block)-14'(pin_phase);
  wire [W-1:0] rom_packet;
  m2s_kv260_shared_weights weights(
    .clk(clk),.en(request_packet || state == EMB_READ),.address(rom_address),.packet(rom_packet),
    .boot_write(boot_write),.boot_address(boot_address),.boot_data(boot_data)
  );
  localparam integer DOT_BITS=STREAM ? W : ROWS*ROW_BITS;
  localparam integer EXIT_BITS=8*(ROWS>64 ? 64 : ROWS);
  wire [31:0] embed_signs;
  logic [DOT_BITS-1:0] packet;
  logic [1:0] request;
  logic [5:0] first_packet, last_packet;
  logic [5:0] pin_tile;
  logic pin_fetch;
  logic [143:0] first_operands, operands;
  logic [15:0] first_mask, mask;
  wire [ROWS*13-1:0] dot_scores;
  wire dot_valid;
  wire [DOT_BITS-1:0] pinned_weights;
  if (!STREAM) begin : legacy_embedding
    @DECODE_EMBED@
    assign embed_signs = unpack(rom_packet[ROW_BITS*token[ROW_LOG-1:0]+:ROW_BITS]);
  end
  if (STREAM) begin : streaming
    m2s_kv260_hybrid_pins pins(.enable(1'b1),.tile(pin_tile),.packet(pinned_weights));
    m2s_kv260_hybrid_dot_2048 dot(
      .clk(clk),.rst_n(rst_n),.issue(request[1]),.activations(operands),
      .live_lanes(mask),.packet(packet),.embed_index(token[6:0]),.embed_signs(embed_signs),
      .valid(dot_valid),.scores(dot_scores)
    );
  end else if (WIDE) begin : wide
    m2s_kv260_hybrid_pins pins(
      .enable(pinned_issue),.tile(row_base[10:6]+(projection == F2 ? 5'd24 : 5'd0)+5'(advance_ff)),
      .packet(pinned_weights)
    );
    m2s_kv260_hybrid_dot dot(
      .clk(clk),.rst_n(rst_n),.issue(request[1]),.activations(operands),
      .live_lanes(mask),.packet(packet),.valid(dot_valid),.scores(dot_scores)
    );
  end else begin : narrow
    assign pinned_weights = '0;
    m2s_kv260_dot #(.ROWS(ROWS),.ROW_BITS(ROW_BITS)) dot(
      .clk(clk),.rst_n(rst_n),.issue(request[1]),.activations(operands),
      .live_lanes(mask),.packet(packet),.valid(dot_valid),.scores(dot_scores)
    );
  end
  logic signed [ACC-1:0] accum [0:ROWS-1];
  wire [2:0] scale = projection == ENTRY ? SHIFT_ENTRY :
       projection == Q ? SHIFT_Q : projection == K ? SHIFT_K :
       projection == V ? SHIFT_V : projection == O ? SHIFT_O :
       projection == F1 ? SHIFT_F1 : projection == F2 ? SHIFT_F2 : SHIFT_EXIT;
  function automatic [7:0] clamp(input logic signed [ACC-1:0] n);
    clamp = n < -128 ? 8'h80 : n > 127 ? 8'h7f : n[7:0];
  endfunction
  wire [8*ROWS-1:0] projected;
  for (genvar i=0;i<ROWS;i++) begin : result_lane
    if (STREAM && SHIFT_Q == SHIFT_K && SHIFT_Q == SHIFT_V && SHIFT_Q == SHIFT_O &&
        SHIFT_Q == SHIFT_F1 && SHIFT_Q == SHIFT_EXIT) begin : shared_scale
      wire signed [ACC-1:0] shifted = projection == F2 ? accum[i] >>> SHIFT_F2 : accum[i] >>> SHIFT_Q;
      assign projected[8*i+:8] = projection == ENTRY ? 8'(accum[i] >>> SHIFT_ENTRY) : clamp(shifted);
    end else assign projected[8*i+:8] = clamp(accum[i] >>> scale);
    always_ff @(posedge clk) begin
      if (STREAM ? first_packet[5] : prefetch)
        accum[i] <= STREAM && dot_valid ? ACC'($signed(dot_scores[13*i+:13])) : '0;
      else if (dot_valid && dot_scores[13*i+:13] != 0)
        accum[i] <= accum[i]+ACC'($signed(dot_scores[13*i+:13]));
    end
  end
  wire [8*ROWS-1:0] residual, buffered_residual;
  wire [6:0] next_chunk = state == PREP || input_block == columns-1'b1 ? 7'd0 : input_block+7'd1;
  if (STREAM) begin : residual_memory
    wire dot_read = projection == Q || projection == K || projection == V ||
                    projection == F1 || projection == EXIT;
    wire wide_read = last_packet[5] && (projection == O || projection == F2);
    wire [8:0] entry_signs = position >> (2*row_base[8:7]) |
                             position << (9-2*row_base[8:7]);
    wire [1023:0] entry_result;
    for (genvar i=0;i<128;i++)
      assign entry_result[8*i+:8] = projected[8*i+:8]+(entry_signs[i%9] ? 8'd1 : 8'hff);
    m2s_kv260_activation_buffer #(.ROWS(8), .ROW_ADDR_BITS(3)) buffer (
      .clk(clk), .write_en(write_row && (projection == ENTRY || projection == O || projection == F2)),
      .write_row({projection == O,row_base[8:7]}),
      .write_data(projection == ENTRY ? entry_result : residual),
      .read_en(wide_read || (dot_read && (state == PREP || state == RUN))),
      .read_all(wide_read), .read_bank(next_chunk[2:0]),
      .read_row(wide_read ? {projection == F2,row_base[8:7]} : {projection == F1,next_chunk[4:3]}),
      .read_data(x_chunk), .read_tile(buffered_residual)
    );
    assign mixed_chunk = x_chunk;
  end else begin : residual_registers
    assign x_chunk = x[128*memory_block[4:0]+:128];
    assign mixed_chunk = mixed[128*memory_block[4:0]+:128];
    assign buffered_residual = '0;
  end
  if (WIDE) begin : shared_residual
    wire [8*ROWS-1:0] base = STREAM ? buffered_residual :
                            projection == O ? x[(8*ROWS)*row_base[8:ROW_LOG]+:8*ROWS] :
                                              mixed[(8*ROWS)*row_base[8:ROW_LOG]+:8*ROWS];
    for (genvar i=0;i<ROWS;i++)
      assign residual[8*i+:8] = clamp(ACC'($signed(base[8*i+:8]))+ACC'($signed(projected[8*i+:8])));
  end else assign residual = '0;
  for (genvar r=0;r<512/ROWS;r++) begin : result_chunk
    localparam integer OFFSET=8*ROWS*r;
    always_ff @(posedge clk) if (write_row && row_base == 11'(r*ROWS)) begin
      case (projection)
        ENTRY: if (!STREAM) for (int i=0;i<ROWS;i++)
          x[OFFSET+8*i+:8] <= projected[8*i+:8]+(position[(ROWS*r+i)%9] ? 8'd1 : 8'hff);
        Q: query[OFFSET+:8*ROWS] <= projected;
        K: keys[OFFSET+:8*ROWS] <= projected;
        V: values[OFFSET+:8*ROWS] <= projected;
        O: if (!STREAM) begin
          if (WIDE) mixed[OFFSET+:8*ROWS] <= residual;
          else for (int i=0;i<ROWS;i++)
            mixed[OFFSET+8*i+:8] <= clamp(ACC'($signed(x[OFFSET+8*i+:8]))+
                                          ACC'($signed(projected[8*i+:8])));
        end
        F2: if (!STREAM) begin
          if (WIDE) x[OFFSET+:8*ROWS] <= residual;
          else for (int i=0;i<ROWS;i++)
            x[OFFSET+8*i+:8] <= clamp(ACC'($signed(mixed[OFFSET+8*i+:8]))+
                                      ACC'($signed(projected[8*i+:8])));
        end
        default: ;
      endcase
    end
  end
  if (STREAM) begin : ffn_memory
    wire [1023:0] activated;
    for (genvar i=0;i<128;i++)
      assign activated[8*i+:8] = projected[8*i+7] ? 8'b0 : projected[8*i+:8];
    m2s_kv260_activation_buffer #(.ROWS(12), .ROW_ADDR_BITS(4)) buffer (
      .clk(clk), .write_en(write_row && projection == F1), .write_row(row_base[10:7]),
      .write_data(activated), .read_en(projection == F2 && (state == PREP || state == RUN)),
      .read_all(1'b0), .read_bank(next_chunk[2:0]), .read_row(next_chunk[6:3]),
      .read_data(hidden_chunk), .read_tile()
    );
  end else begin : ffn_registers
    assign hidden_chunk = hidden[128*memory_block+:128];
    for (genvar r=0;r<1536/ROWS;r++) begin : ffn_chunk
      always_ff @(posedge clk) if (write_row && projection == F1 && row_base == 11'(r*ROWS))
        for (int i=0;i<ROWS;i++)
          hidden[8*(ROWS*r+i)+:8] <= projected[8*i+7] ? 8'b0 : projected[8*i+:8];
    end
  end
  logic signed [15:0] best_score, row_score, local_score [0:ROWS/GROUP_SIZE-1];
  logic [ROW_LOG-1:0] row_winner, local_index [0:ROWS/GROUP_SIZE-1];
  if (STREAM) begin : tiled_argmax
    localparam integer CANDIDATE_BITS = 16+ROW_LOG;
    function automatic [CANDIDATE_BITS-1:0] choose(
      input logic [CANDIDATE_BITS-1:0] left, right
    );
      // The left subtree contains lower token IDs and wins ties.
      choose = $signed(right[ROW_LOG+:16]) > $signed(left[ROW_LOG+:16]) ? right : left;
    endfunction

    logic signed [15:0] group_scores [0:7];
    logic [3:0] group_index;
    wire [CANDIDATE_BITS-1:0] candidate [0:7];
    logic [CANDIDATE_BITS-1:0] lower, upper;
    logic group_valid, pair_valid, pair_last;
    for (genvar i=0;i<8;i++) begin : sample_lane
      always_ff @(posedge clk) if (select_local)
        group_scores[i] <= 16'(accum[{head_group,3'(i)}]);
      assign candidate[i] = {group_scores[i],group_index,3'(i)};
    end
    always_ff @(posedge clk) begin
      if (!rst_n) begin group_valid <= 0; pair_valid <= 0; end
      else begin group_valid <= select_local; pair_valid <= group_valid; end
      if (select_local) group_index <= head_group;
      if (group_valid) begin
        lower <= choose(choose(candidate[0],candidate[1]),choose(candidate[2],candidate[3]));
        upper <= choose(choose(candidate[4],candidate[5]),choose(candidate[6],candidate[7]));
        pair_last <= group_index == 15;
      end
    end
    assign {row_score,row_winner} = choose(lower,upper);
    assign select_global = pair_valid;
    assign head_group_last = pair_last;
    assign selected_head_row = row_base;
    assign selected_head_last = end_row;
  end else begin : serial_argmax
    for (genvar r=0;r<ROWS/GROUP_SIZE;r++) begin : candidate_group
      logic signed [15:0] score;
      logic [ROW_LOG-1:0] index;
      always_comb begin
        score = 16'(accum[GROUP_SIZE*r]); index = ROW_LOG'(GROUP_SIZE*r);
        for (int i=1;i<GROUP_SIZE;i++) if (16'(accum[GROUP_SIZE*r+i]) > score) begin
          score = 16'(accum[GROUP_SIZE*r+i]); index = ROW_LOG'(GROUP_SIZE*r+i);
        end
      end
      always_ff @(posedge clk) if (select_local) begin
        local_score[r] <= score; local_index[r] <= index;
      end
    end
    always_comb begin
      row_score = local_score[0]; row_winner = local_index[0];
      for (int i=1;i<ROWS/GROUP_SIZE;i++) if (local_score[i] > row_score) begin
        row_score = local_score[i]; row_winner = local_index[i];
      end
    end
    assign select_global = state == SELECT_GLOBAL;
    assign head_group_last = 1'b0;
    assign selected_head_row = row_base;
    assign selected_head_last = end_row;
  end
  wire [10:0] winner = selected_head_row+11'(row_winner);

`ifndef SYNTHESIS
  /* verilator tracing_off */
  logic [32767:0] logits;
  always_ff @(posedge clk) if (capture_logits)
    for (int i=0;i<ROWS;i++) logits[16*(int'(row_base)+i)+:16] <= 16'(accum[i]);
  /* verilator tracing_on */
`endif

  always_ff @(posedge clk) begin
    if (request_packet || (STREAM && pinned_issue && (|active))) begin
      first_mask <= active;
      for (int i=0;i<16;i++) if (active[i])
        first_operands[9*i+:9] <= 9'($signed(input_chunk[8*i+:8]));
    end
    if (STREAM) begin
      if (pinned_issue) begin
        if (attn_projection)
          pin_tile <= {layer[2:1],2'(projection-Q),issue_row[8:7]};
        else pin_tile <= 6'd48+6'(issue_row[10:7])+(projection == F2 ? 6'd12 : 6'd0);
      end
      if (request[0]) begin
        packet <= pin_fetch ? pinned_weights : rom_packet[DOT_BITS-1:0];
        operands <= first_operands;
        mask <= first_mask;
      end else if (state == EMB_GET) packet <= rom_packet[DOT_BITS-1:0];
    end else if (pinned_issue) begin
      packet <= pinned_weights;
      for (int i=0;i<16;i++) begin
        operands[9*i+:9] <= 9'($signed(pin_chunk[8*i+:8]));
        mask[i] <= pin_chunk[8*i+:8] != 0;
      end
    end else if (request[0]) begin
      packet <= rom_packet[ROW_BITS*(WIDE ? 0 : int'(row_base[ROW_LOG-1:0]))+:DOT_BITS];
      operands <= first_operands;
      mask <= first_mask;
    end
    if (!rst_n) begin
      state <= BOOT;
      boot_address <= 0; boot_fragment <= 0;
      length <= 0; request <= 0; last_packet <= 0;
      first_packet <= 0; commit <= 0; pin_fetch <= 0;
    end else begin
      request <= {request[0] || (!STREAM && pinned_issue),request_packet || (STREAM && pinned_issue && (|active))};
      pin_fetch <= pinned_issue;
      first_packet <= {first_packet[4:0],state == RUN && input_block == 0};
      last_packet <= {last_packet[4:0],state == RUN && input_block == columns-1'b1};
      commit <= last_packet[5];
      case (state)
        BOOT: if (accepting) begin
          boot_packet <= boot_data[W-1:16];
          boot_fragment <= boot_fragment+1'b1;
          if (boot_write) begin
            boot_fragment <= 0; boot_address <= boot_address+1'b1;
            if (boot_address == BOOT_PACKETS-1'b1) state <= IDLE;
          end
        end
        IDLE: if (accepting) begin
          position <= s_axis_tuser ? 9'b0 : 9'(length);
          length <= s_axis_tuser ? 7'd1 : length+1'b1;
          token <= s_axis_tdata[10:0];
          layer <= 0; projection <= ENTRY; projection_base <= 0;
          embed_chunk <= 0; row_base <= 0; row_offset <= 0; issue_row <= 0;
          state <= EMB_READ;
        end
        EMB_READ: state <= EMB_GET;
        EMB_GET, EMB_DECODE: if (STREAM && state == EMB_GET) state <= EMB_DECODE; else begin
          for (int i=0;i<16;i++)
            embedding[128*embed_chunk+8*i+:8] <= embed_signs[2*i+1] ? 8'hf8 :
                                                embed_signs[2*i] ? 8'h08 : 8'h00;
          embed_chunk <= embed_chunk+1'b1;
          state <= embed_chunk == 3 ? PREP : EMB_READ;
        end
        PREP: begin input_block <= WIDE && !STREAM ? 7'd1+7'(pin_phase) : 7'd0; state <= RUN; end
        RUN: begin
          input_block <= input_block+1'b1;
          if (input_block == columns-1'b1) begin
            if (!STREAM || projection == HEAD || 12'(issue_row)+12'(ROWS) >= row_limit) state <= DRAIN;
            else begin
              issue_row <= issue_row+11'(ROWS);
              row_offset <= row_offset+14'(columns)-14'(pin_phase);
              input_block <= 0;
            end
          end
        end
        DRAIN: begin
          if (!STREAM && last_packet[5]) state <= projection == HEAD ? SELECT_LOCAL : WRITE_ROW;
          if (STREAM && capture_logits) begin
            head_group <= 0;
            state <= SELECT_LOCAL;
          end
        end
        WRITE_ROW, SELECT_GLOBAL: ;
        ATTN_START: state <= ATTN_WAIT;
        ATTN_WAIT: if (attention_done) begin
          context_data <= attention_out;
          projection <= O; projection_base <= projection_base+ATTN_WORDS;
          state <= PREP;
        end
        SELECT_LOCAL: begin
          if (!STREAM || head_group == 15) state <= SELECT_GLOBAL;
          else head_group <= head_group+1'b1;
        end
        SEND: if (m_axis_tready) state <= IDLE;
        default: state <= BOOT;
      endcase
      if (write_row) begin
          if (!STREAM || end_row) state <= advance_ff ? RUN : PREP;
          if (advance_ff) input_block <= 7'd2;
          row_base <= next_row[10:0];
          if (!STREAM && next_row[ROW_LOG-1:0] == 0) row_offset <= row_offset+14'(columns)-14'(pin_phase);
          if (end_row) begin
            row_base <= 0; row_offset <= 0; issue_row <= 0;
            case (projection)
              ENTRY: begin projection <= Q; projection_base <= attn_base; end
              Q: begin projection <= K; projection_base <= projection_base+ATTN_WORDS; end
              K: begin projection <= V; projection_base <= projection_base+ATTN_WORDS; end
              V: state <= STREAM ? ATTN_WAIT : ATTN_START;
              O: begin projection <= F1; projection_base <= F1_BASE; end
              F1: begin projection <= F2; projection_base <= F2_BASE; end
              F2: begin
                if (layer == 5) begin projection <= EXIT; projection_base <= EXIT_BASE; end
                else begin
                  projection <= Q;
                  projection_base <= attn_base+(layer[0] ? 14'(4*ATTN_WORDS) : 14'd0);
                  layer <= layer+1'b1;
                end
              end
              EXIT: begin
                projection <= HEAD; projection_base <= HEAD_BASE;
                best_score <= 16'sh8000; best_index <= 0;
              end
              default: ;
            endcase
          end
          if (projection == EXIT) exit_features[8*row_base[5:0]+:EXIT_BITS] <= projected[EXIT_BITS-1:0];
      end
      if (select_global) begin
          if (row_score > best_score) begin best_score <= row_score; best_index <= winner; end
          // Hold the accumulator tile until all sixteen eight-logit groups have retired.
          if (!STREAM || head_group_last) begin
            row_base <= next_row[10:0];
            if (STREAM) issue_row <= next_row[10:0];
            if (next_row[ROW_LOG-1:0] == 0) row_offset <= row_offset+14'(columns);
            if (selected_head_last) begin
              m_axis_tdata <= {5'b0,(row_score > best_score ? winner : best_index)};
              state <= SEND;
            end else state <= PREP;
          end
      end
    end
  end
endmodule

// Commit a 128-activation tile and read a 16-activation bank per dot-product
// cycle. Residual addition can read all eight banks together.
module m2s_kv260_activation_buffer #(
  parameter integer ROWS=12, ROW_ADDR_BITS=4
) (
  input wire clk, write_en, read_en, read_all,
  input wire [ROW_ADDR_BITS-1:0] write_row, read_row,
  input wire [1023:0] write_data,
  input wire [2:0] read_bank,
  output wire [127:0] read_data,
  output wire [1023:0] read_tile
);
  logic [2:0] selected_bank;
  always_ff @(posedge clk) if (read_en) selected_bank <= read_bank;
  for (genvar bank=0;bank<8;bank++) begin : stripe
    (* ram_style="block" *) logic [127:0] activations [0:ROWS-1];
    logic [127:0] data;
    always_ff @(posedge clk) begin
      if (write_en) activations[write_row] <= write_data[128*bank+:128];
      if (read_en && (read_all || read_bank == 3'(bank))) data <= activations[read_row];
    end
    assign read_tile[128*bank+:128] = data;
  end
  assign read_data = read_tile[128*selected_bank+:128];
endmodule
