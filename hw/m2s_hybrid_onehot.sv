// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

// Code generation specializes this template for fixed-width one-hot character features.
module m2s_hybrid_core (
  input wire clk, rst, start, load_en,
  input wire [15:0] load_addr,
  input wire [127:0] load_data,
  output wire ready,
  output logic out_valid, out_last,
  output logic signed [7:0] out_data
);
  localparam integer A = @ACC@;
  localparam integer B1 = 8*@CB1@, B2 = 8*@CB2@;
  localparam integer W2 = @WORDS2@ > 1 ? $clog2(@WORDS2@) : 1;
  localparam integer PW = @PIN_WORDS@ > 1 ? $clog2(@PIN_WORDS@) : 1;
  typedef enum logic [3:0] {IDLE, L1_READ, L1_INIT, L1_SCAN, L1_DRAIN, L1_COMMIT,
                           NORMALIZE, L2_INIT, L2_FETCH, L2_DRAIN, L2_COMMIT} phase_t;
  phase_t state;
  assign ready = state == IDLE && !rst;
  logic seen;
  logic [4:0] token_history [0:9], old_tokens [0:9];
  logic [9:0] seen_token, old_valid, changed;
  wire [31:0] onehot;
  wire [4:0] incoming_token;
  for (genvar i = 0; i < 32; i++) begin : input_slot
    assign onehot[i] = load_data[4*i];
  end
  for (genvar b = 0; b < 5; b++) begin : decode_input_index
    wire [31:0] select_bit;
    for (genvar i = 0; i < 32; i++) begin : slot
      assign select_bit[i] = (i & (1<<b)) != 0 && onehot[i];
    end
    assign incoming_token[b] = |select_bit;
  end
  wire receive = ready && load_en && load_addr < 10;
  wire [3:0] input_index = load_addr[3:0];

  (* ram_style = "block" *) logic [B1-1:0] weights1 [0:5119];
  (* ram_style = "block" *) logic [B2-1:0] weights2 [0:@WORDS2@-1];
  (* ram_style = "block" *) logic [159:0] counts [0:15];
  (* ram_style = "block" *) logic [127:0] hidden [0:15];
  initial begin
    $readmemh("weights1.mem", weights1);
    $readmemh("weights2.mem", weights2);
  end
  @DECODE1@
  @DECODE2@

  logic [3:0] group_num, scan_tile;
  logic [12:0] group_base, read_address;
  logic subtract;
  logic [3:0] event_valid, event_sign;
  logic [2:0] drain;
  wire scan_active = state == L1_SCAN && changed[scan_tile] && (!subtract || old_valid[scan_tile]);
  wire [4:0] selected = subtract ? old_tokens[scan_tile] : token_history[scan_tile];
  logic [B1-1:0] coeff_q;
  (* keep *) logic [B1-1:0] coeff_pipe;
  wire [159:0] dot_word;
  logic [159:0] old_dots;
  wire signed [5:0] dots [0:31];

  always_ff @(posedge clk) begin
    if (state == L1_READ) old_dots <= counts[group_num];
    if (scan_active) read_address <= group_base + {4'd0,scan_tile,selected};
    if (event_valid[0]) coeff_q <= weights1[read_address];
    if (event_valid[1]) coeff_pipe <= coeff_q;
  end
  for (genvar g = 0; g < 8; g++) begin : input_projection
    logic [7:0] decoded;
    always_ff @(posedge clk) if (event_valid[2]) decoded <= decode1(coeff_pipe[g*@CB1@ +: @CB1@]);
    for (genvar lane = 0; lane < 4; lane++) begin : dot
      logic signed [5:0] value;
      wire [1:0] coeff = decoded[2*lane +: 2];
      always_ff @(posedge clk) begin
        if (state == L1_INIT) value <= seen ? 6'($signed(old_dots[5*(4*g+lane) +: 5])) : 6'sd0;
        else if (event_valid[3] && (|coeff))
          value <= (coeff[1] ^ event_sign[3]) ? value - 6'sd1 : value + 6'sd1;
      end
      assign dots[4*g+lane] = value;
      assign dot_word[5*(4*g+lane) +: 5] = value[4:0];
    end
  end

  function automatic [3:0] activate(input logic signed [5:0] dot);
    case (dot)
@RELU_TABLE@
      default: activate = '0;
    endcase
  endfunction

  function automatic [3:0] normalized(input logic [3:0] x, input logic [2:0] exponent);
    case (exponent)
      0: normalized = x > 3 ? 4'd15 : x << 2;
      1: normalized = x > 7 ? 4'd15 : x << 1;
      2: normalized = x;
      3: normalized = x >> 1;
      default: normalized = x >> 2;
    endcase
  endfunction

  logic [4:0] lane_index, commit_index;
  logic lane_done, commit_valid;
  (* keep *) logic [31:0] commit_select;
  logic [3:0] activated;
  logic [127:0] hidden_word;
  wire [127:0] hidden_next;
  logic [16:0] energy;
  logic [2:0] gain;
  wire write_hidden = commit_valid && commit_index == 31;
  for (genvar l = 0; l < 32; l++) begin : activation_slot
    assign hidden_next[4*l +: 4] = commit_select[l] ? activated : hidden_word[4*l +: 4];
    always_ff @(posedge clk)
      if (rst) hidden_word[4*l +: 4] <= 0;
      else if (commit_valid && commit_select[l]) hidden_word[4*l +: 4] <= activated;
  end
  always_ff @(posedge clk) if (write_hidden && (!seen || (|changed)) && !rst) begin
    hidden[group_num] <= hidden_next;
    counts[group_num] <= dot_word;
  end

  logic [4:0] row;
  logic [3:0] tile;
  logic [W2-1:0] weight_address;
  logic [PW-1:0] pin_addr;
  logic [B2-1:0] pinned_word, pinned_q, weights_q;
  wire pinned = @PIN_ROWS@ != 0 && 6'(row) < 6'(@PIN_ROWS@);
  @PIN_ROM@
  wire fetch = state == L2_FETCH;
  logic [6:0] pipe_valid, pipe_last;
  logic [127:0] hidden_q, hidden_pipe2;
  (* keep *) logic [B2-1:0] weights_pipe2;
  always_ff @(posedge clk) begin
    if (fetch) begin
      hidden_q <= hidden[tile];
      if (pinned) pinned_q <= pinned_word;
      else weights_q <= weights2[weight_address];
    end
    if (pipe_valid[0]) begin
      hidden_pipe2 <= hidden_q;
      weights_pipe2 <= pinned ? pinned_q : weights_q;
    end
  end
  wire signed [6:0] quads [0:7];
  for (genvar g = 0; g < 8; g++) begin : output_projection
    logic active;
    logic [7:0] decoded;
    wire [@CB2@-1:0] id = weights_pipe2[g*@CB2@ +: @CB2@];
    wire signed [4:0] products [0:3];
    always_ff @(posedge clk) if (pipe_valid[1]) begin
      active <= |id;
      if (|id) decoded <= decode2(id);
    end
    for (genvar j = 0; j < 4; j++) begin : product
      logic [3:0] value;
      logic signed [4:0] term;
      logic live;
      wire [1:0] coeff = decoded[2*j +: 2];
      always_ff @(posedge clk) begin
        if (pipe_valid[1] && (|id)) value <= normalized(hidden_pipe2[16*g+4*j +: 4],gain);
        if (pipe_valid[2]) begin
          live <= active && (|coeff) && (|value);
          if (active && (|coeff) && (|value)) term <= coeff[1] ? -5'($signed({1'b0,value})) : $signed({1'b0,value});
        end
      end
      assign products[j] = live ? term : '0;
    end
    wire signed [5:0] left = 6'(products[0]) + 6'(products[1]);
    wire signed [5:0] right = 6'(products[2]) + 6'(products[3]);
    logic signed [6:0] sum;
    always_ff @(posedge clk) if (pipe_valid[3]) sum <= 7'(left) + 7'(right);
    assign quads[g] = sum;
  end
  logic signed [7:0] octets [0:3];
  for (genvar g = 0; g < 4; g++) begin : octet
    always_ff @(posedge clk) if (pipe_valid[4]) octets[g] <= 8'(quads[2*g]) + 8'(quads[2*g+1]);
  end
  wire signed [8:0] subtotal_l = 9'(octets[0]) + 9'(octets[1]);
  wire signed [8:0] subtotal_r = 9'(octets[2]) + 9'(octets[3]);
  logic signed [9:0] total;
  logic signed [A-1:0] accumulator;
  wire signed [A-1:0] score = accumulator >>> @SHIFT2@;
  always_ff @(posedge clk) if (pipe_valid[5]) total <= 10'(subtotal_l) + 10'(subtotal_r);

  always_ff @(posedge clk) begin
    out_valid <= 0;
    out_last <= 0;
    if (rst) begin
      state <= IDLE;
      seen <= 0;
      seen_token <= 0;
      changed <= 0;
      event_valid <= 0;
      pipe_valid <= 0;
      commit_valid <= 0;
    end else begin
      if (receive) begin
        old_tokens[input_index] <= token_history[input_index];
        old_valid[input_index] <= seen_token[input_index];
        changed[input_index] <= !seen_token[input_index] || token_history[input_index] != incoming_token;
        if (!seen_token[input_index] || token_history[input_index] != incoming_token)
          token_history[input_index] <= incoming_token;
        seen_token[input_index] <= 1;
      end
      event_valid <= {event_valid[2:0],scan_active};
      event_sign <= {event_sign[2:0],scan_active && subtract};
      pipe_valid <= {pipe_valid[5:0],fetch};
      pipe_last <= {pipe_last[5:0],fetch && tile==15};
      commit_valid <= state == L1_COMMIT && !lane_done;
      if (pipe_valid[6]) begin
        if (total != 0) accumulator <= accumulator + A'(total);
        if (pipe_last[6]) state <= L2_COMMIT;
      end
      case (state)
        IDLE: if (start && !load_en) begin
          group_num <= 0;
          group_base <= 0;
          energy <= 0;
          state <= L1_READ;
        end
        L1_READ: state <= L1_INIT;
        L1_INIT: begin
          scan_tile <= 0;
          subtract <= 0;
          state <= L1_SCAN;
        end
        L1_SCAN: begin
          subtract <= !subtract;
          if (subtract) begin
            scan_tile <= scan_tile + 1'b1;
            if (scan_tile == 9) begin
              drain <= 4;
              state <= L1_DRAIN;
            end
          end
        end
        L1_DRAIN: begin
          drain <= drain - 1'b1;
          if (drain == 1) begin
            lane_index <= 0;
            lane_done <= 0;
            state <= L1_COMMIT;
          end
        end
        L1_COMMIT: begin
          if (!lane_done) begin
            activated <= activate(dots[lane_index]);
            commit_index <= lane_index;
            commit_select <= 32'b1 << lane_index;
            lane_index <= lane_index + 1'b1;
            if (lane_index == 31) lane_done <= 1;
          end
          if (commit_valid) begin
            if (activated != 0) energy <= energy + 17'(8'(activated)*8'(activated));
            if (write_hidden) begin
              group_num <= group_num + 1'b1;
              group_base <= group_base + 13'd320;
              state <= group_num == 15 ? NORMALIZE : L1_READ;
            end
          end
        end
        NORMALIZE: begin
          gain <= energy < 1024 ? 3'd0 : energy < 4096 ? 3'd1 :
                  energy < 16384 ? 3'd2 : energy < 65536 ? 3'd3 : 3'd4;
          row <= 0;
          weight_address <= 0;
          pin_addr <= 0;
          state <= L2_INIT;
        end
        L2_INIT: begin
          tile <= 0;
          accumulator <= 0;
          state <= L2_FETCH;
        end
        L2_FETCH: begin
          tile <= tile + 1'b1;
          if (pinned) pin_addr <= pin_addr + 1'b1;
          else weight_address <= weight_address + 1'b1;
          if (tile == 15) state <= L2_DRAIN;
        end
        L2_COMMIT: begin
          out_data <= score < -128 ? -8'sd128 : score > 127 ? 8'sd127 : score[7:0];
          out_valid <= 1;
          out_last <= row == 31;
          if (row == 31) begin
            seen <= 1;
            changed <= 0;
            state <= IDLE;
          end else begin
            row <= row + 1'b1;
            state <= L2_INIT;
          end
        end
        default: ;
      endcase
    end
  end
endmodule
