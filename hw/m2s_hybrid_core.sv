// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

// Specialized by m2s/codegen_hybrid.py before synthesis.
module m2s_hybrid_core (
  input wire clk, rst, start, load_en,
  input wire [15:0] load_addr,
  input wire [4*@LANES@-1:0] load_data,
  output wire ready,
  output logic out_valid, out_last,
  output logic signed [7:0] out_data
);
  localparam integer I = @INPUTS@, H = @HIDDEN@, O = @OUTPUTS@;
  localparam integer P = @LANES@, BANKS = P/8, L = $clog2(P), ACC = @ACC_BITS@;
  localparam integer IT = (I+P-1)/P, HT = (H+P-1)/P;
  localparam integer AW = IT > HT ? (IT > 1 ? $clog2(IT) : 1) : (HT > 1 ? $clog2(HT) : 1);
  localparam integer IW = IT > 1 ? $clog2(IT) : 1, HW = H > 1 ? $clog2(H) : 1, RW = $clog2(H+O);
  localparam integer WW1 = @WORDS1@ > 1 ? $clog2(@WORDS1@) : 1;
  localparam integer WW2 = @WORDS2@ > 1 ? $clog2(@WORDS2@) : 1;
  localparam integer PW = @PIN_WORDS@ > 1 ? $clog2(@PIN_WORDS@) : 1;
  localparam integer EW = $clog2(225*H+1), CW = @COUNT_BITS@;
  localparam integer BC1 = @BITS1@/BANKS, BC2 = @BITS2@/BANKS;
  localparam integer LO = -(1 << (@OUTPUT_BITS@-1)), HI = (1 << (@OUTPUT_BITS@-1))-1;
  localparam bit USE_RMS = @RMS@ != 0;
  localparam bit HAS_PINNED = @PIN_ROWS@ != 0;

  typedef enum logic [2:0] {IDLE, BEGIN_ROW, FETCH, DRAIN, COMMIT, NORMALIZE} state_t;
  state_t state;
  logic layer2, seen, load_prior;
  logic [RW-1:0] row;
  logic [WW1-1:0] ptr1;
  logic [WW2-1:0] ptr2;
  logic [PW-1:0] pin_addr;
  logic [CW-1:0] remaining;
  logic [6:0] valid_pipe, last_pipe;
  logic signed [ACC-1:0] accumulator, prior_dot_q;
  logic [EW-1:0] energy;
  logic energy_valid;
  logic [3:0] energy_input;
  logic [2:0] gain;
  wire [CW-1:0] row_count;
  wire issue = !rst && (state == FETCH || (state == BEGIN_ROW && row_count != 0));
  wire final_packet = state == BEGIN_ROW ? row_count == 1 : remaining == 1;
  wire last_hidden = row == RW'(H-1);
  wire pinned_row = HAS_PINNED && layer2 && 32'(row) < H+@PIN_ROWS@;

  (* ram_style = "block" *) logic [@BITS1@-1:0] weights1 [0:@WORDS1@-1];
  (* ram_style = "block" *) logic [@BITS2@-1:0] weights2 [0:@WORDS2@-1];
  logic [CW-1:0] counts [0:H+O-1];
  logic [@BITS1@-1:0] packet1;
  logic [@BITS2@-1:0] packet2, pin_q, pinned_word;
  (* keep *) logic [@BITS1@-1:0] packet_stage1;
  (* keep *) logic [@BITS2@-1:0] packet_stage2;
  assign row_count = counts[row];
  initial begin
    $readmemh("weights1.mem", weights1);
    $readmemh("weights2.mem", weights2);
    $readmemh("row_counts.mem", counts);
  end
  @PIN_ROM@
  @DECODE1@
  @DECODE2@

  (* ram_style = "block" *) logic [4*P-1:0] input_history [0:IT-1];
  (* ram_style = "block" *) logic signed [ACC-1:0] dots [0:H-1];
  logic [IT-1:0] initialized;
  logic load_pending, old_valid;
  logic [IW-1:0] load_index;
  logic [4*P-1:0] incoming, input_q;
  wire [4*P-1:0] retained;
  wire [5*P-1:0] delta;
  wire change = |delta;
  wire receive_tile = ready && load_en && load_addr < 16'(IT);
  assign ready = state == IDLE && !rst;

  always_ff @(posedge clk) begin
    if (receive_tile) input_q <= input_history[IW'(load_addr)];
    if (load_pending && change && !rst) input_history[load_index] <= retained;
    if (state == BEGIN_ROW && !layer2) prior_dot_q <= dots[HW'(row)];
    if (state == COMMIT && !layer2 && (!seen || accumulator != prior_dot_q) && !rst)
      dots[HW'(row)] <= accumulator;
    if (issue && !layer2) packet1 <= weights1[ptr1];
    if (issue && layer2 && !pinned_row) packet2 <= weights2[ptr2];
    if (issue && pinned_row) pin_q <= pinned_word;
    if (valid_pipe[0] && !layer2) packet_stage1 <= packet1;
    if (valid_pipe[0] && layer2) packet_stage2 <= pinned_row ? pin_q : packet2;
  end

  for (genvar g = 0; g < P; g++) begin : deadband
    wire [3:0] old = old_valid ? input_q[4*g +: 4] : 4'd0;
    wire signed [4:0] diff = 5'($signed(incoming[4*g +: 4])) - 5'($signed(old));
    wire active = diff > 5'sd@TAU@ || diff < -5'sd@TAU@;
    assign delta[5*g +: 5] = active ? diff : 5'd0;
    assign retained[4*g +: 4] = active ? incoming[4*g +: 4] : old;
  end

  function automatic [3:0] relu4(input logic signed [ACC-1:0] x);
    logic signed [ACC-1:0] scaled;
    scaled = x >>> @SHIFT1@;
    relu4 = scaled < 0 ? 4'd0 : scaled > 15 ? 4'd15 : scaled[3:0];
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

  wire signed [ACC-1:0] old_dot = seen ? prior_dot_q : ACC'(0);
  wire [3:0] hidden = relu4(accumulator);
  wire [7:0] square = 8'(energy_input) * 8'(energy_input);
  wire hidden_changed = hidden != relu4(old_dot);
  wire hidden_commit = state == COMMIT && !layer2 && !rst;
  wire [L-1:0] hidden_lane = L'(row);
  wire [AW-1:0] hidden_tile = AW'(row >> L);
  wire hidden_flush = hidden_commit && (last_hidden || (&hidden_lane));
  logic [4*P-1:0] hidden_word;
  wire [4*P-1:0] hidden_next;
  logic [BANKS-1:0] dirty;
  wire [BANKS-1:0] dirty_next = dirty | (hidden_changed ? BANKS'(1) << (hidden_lane >> 3) : '0);
  for (genvar lane = 0; lane < P; lane++) begin : hidden_slot
    assign hidden_next[4*lane +: 4] = hidden_lane == L'(lane) ? hidden : hidden_word[4*lane +: 4];
  end

  wire signed [7:0] bank_sum [0:3];
  for (genvar bank = 0; bank < BANKS; bank++) begin : activation_bank
    wire [BC1-1:0] payload1 = packet_stage1[BC1*bank +: BC1];
    wire [BC2-1:0] payload2 = packet_stage2[BC2*bank +: BC2];
    wire [AW-1:0] rd_addr = layer2 ? AW'(payload2[2*@CB2@ +: @ADDR2@]) : AW'(payload1[2*@CB1@ +: @ADDR1@]);
    wire live_packet = layer2 ? (|payload2[2*@CB2@-1:0]) : (|payload1[2*@CB1@-1:0]);
    logic [IT-1:0] delta_tiles;
    wire bank_changed = |delta[40*bank +: 40];
    wire read_active = live_packet && (layer2 || delta_tiles[IW'(rd_addr)]);
    (* keep *) logic [2*@CB1@-1:0] codes1;
    (* keep *) logic [2*@CB2@-1:0] codes2;
    logic active_q, selected_active;
    logic [AW:0] selected_addr;
    (* keep *) logic [15:0] decoded_q;
    wire [15:0] decoded1 = {decode1(codes1[@CB1@ +: @CB1@]), decode1(codes1[0 +: @CB1@])};
    wire [15:0] decoded2 = {decode2(codes2[@CB2@ +: @CB2@]), decode2(codes2[0 +: @CB2@])};
    logic [39:0] values_q;
    // Low addresses hold input deltas and high addresses hold hidden activations.
    (* ram_style = "block" *) logic [39:0] values [0:(1<<AW)+HT-1];
    wire [39:0] hidden_bank;
    for (genvar lane = 0; lane < 8; lane++) begin : extend_hidden
      assign hidden_bank[5*lane +: 5] = {1'b0, hidden_next[32*bank+4*lane +: 4]};
    end
    always_ff @(posedge clk) begin
      if (rst) delta_tiles <= '0;
      else if (load_pending) delta_tiles[load_index] <= bank_changed;
      if (load_pending && bank_changed && !rst)
        values[{1'b0,AW'(load_index)}] <= delta[40*bank +: 40];
      else if (hidden_flush && (!seen || dirty_next[bank]))
        values[{1'b1,hidden_tile}] <= hidden_bank;
      if (valid_pipe[1]) begin
        selected_active <= read_active;
        if (read_active) selected_addr <= {layer2,rd_addr};
        if (read_active && !layer2) codes1 <= payload1[2*@CB1@-1:0];
        if (read_active && layer2) codes2 <= payload2[2*@CB2@-1:0];
      end
      if (valid_pipe[2]) begin
        active_q <= selected_active;
        if (selected_active) begin
          values_q <= values[selected_addr];
          decoded_q <= layer2 ? decoded2 : decoded1;
        end
      end
    end
    wire signed [4:0] products [0:7];
    for (genvar lane = 0; lane < 8; lane++) begin : product
      wire [1:0] weight = decoded_q[2*lane +: 2];
      wire [4:0] value = values_q[5*lane +: 5];
      wire signed [4:0] x = layer2 && USE_RMS ? $signed({1'b0, normalized(value[3:0], gain)}) : $signed(value);
      wire active = active_q && (|weight) && x != 0;
      logic lane_valid;
      logic signed [4:0] term;
      always_ff @(posedge clk) if (valid_pipe[3]) begin
        lane_valid <= active;
        if (active) term <= weight[1] ? -x : x;
      end
      assign products[lane] = lane_valid ? term : '0;
    end
    wire signed [5:0] pairs [0:3];
    for (genvar pair = 0; pair < 4; pair++) begin : pair_sum
      assign pairs[pair] = 6'(products[2*pair]) + 6'(products[2*pair+1]);
    end
    wire signed [6:0] left = 7'(pairs[0]) + 7'(pairs[1]);
    wire signed [6:0] right = 7'(pairs[2]) + 7'(pairs[3]);
    logic signed [7:0] sum;
    always_ff @(posedge clk) if (valid_pipe[4]) sum <= 8'(left) + 8'(right);
    assign bank_sum[bank] = sum;
  end
  for (genvar unused_bank = BANKS; unused_bank < 4; unused_bank++) begin : padding_sum
    assign bank_sum[unused_bank] = '0;
  end
  wire signed [8:0] bank_left = 9'(bank_sum[0]) + 9'(bank_sum[1]);
  wire signed [8:0] bank_right = 9'(bank_sum[2]) + 9'(bank_sum[3]);
  logic signed [9:0] packet_sum;
  always_ff @(posedge clk) if (valid_pipe[5]) packet_sum <= 10'(bank_left) + 10'(bank_right);

  wire signed [ACC-1:0] score = accumulator >>> @SHIFT2@;
  always_ff @(posedge clk) begin
    out_valid <= 0;
    out_last <= 0;
    if (rst) begin
      state <= IDLE;
      seen <= 0;
      load_prior <= 0;
      load_pending <= 0;
      initialized <= '0;
      energy_valid <= 0;
      valid_pipe <= '0;
    end else begin
      energy_valid <= hidden_commit;
      load_prior <= state == BEGIN_ROW && !layer2;
      if (load_prior) accumulator <= old_dot;
      if (hidden_commit) energy_input <= hidden;
      if (energy_valid && square != 0) energy <= energy + EW'(square);
      load_pending <= receive_tile;
      if (receive_tile) begin
        load_index <= IW'(load_addr);
        old_valid <= initialized[IW'(load_addr)];
        incoming <= load_data;
      end
      if (load_pending && change) initialized[load_index] <= 1;
      valid_pipe <= {valid_pipe[5:0], issue};
      last_pipe <= {last_pipe[5:0], issue && final_packet};
      if (issue) begin
        if (!layer2) ptr1 <= ptr1 + 1'b1;
        else if (pinned_row) pin_addr <= pin_addr + 1'b1;
        else ptr2 <= ptr2 + 1'b1;
      end
      if (valid_pipe[6]) begin
        if (packet_sum != 0) accumulator <= accumulator + ACC'(packet_sum);
        if (last_pipe[6]) state <= COMMIT;
      end
      case (state)
        IDLE: if (start && !load_en) begin
          layer2 <= 0;
          row <= 0;
          ptr1 <= 0;
          ptr2 <= 0;
          pin_addr <= 0;
          energy <= 0;
          dirty <= 0;
          hidden_word <= 0;
          state <= BEGIN_ROW;
        end
        BEGIN_ROW: begin
          accumulator <= 0;
          remaining <= row_count - 1'b1;
          state <= row_count == 0 ? (layer2 ? COMMIT : DRAIN) : row_count == 1 ? DRAIN : FETCH;
        end
        FETCH: begin
          remaining <= remaining - 1'b1;
          if (remaining == 1) state <= DRAIN;
        end
        DRAIN: if (load_prior && row_count == 0) state <= COMMIT;
        COMMIT: begin
          row <= row + 1'b1;
          state <= BEGIN_ROW;
          if (!layer2) begin
            dirty <= hidden_flush ? '0 : dirty_next;
            hidden_word <= hidden_flush ? '0 : hidden_next;
            if (last_hidden) state <= NORMALIZE;
          end else begin
            out_valid <= 1;
            out_last <= row == RW'(H+O-1);
            out_data <= score < ACC'(LO) ? 8'(LO) : score > ACC'(HI) ? 8'(HI) : score[7:0];
            if (row == RW'(H+O-1)) begin
              seen <= 1;
              state <= IDLE;
            end
          end
        end
        NORMALIZE: if (!energy_valid) begin
          gain <= 32'(energy) < 2*H   ? 3'd0 :
                  32'(energy) < 8*H   ? 3'd1 :
                  32'(energy) < 32*H  ? 3'd2 :
                  32'(energy) < 128*H ? 3'd3 : 3'd4;
          layer2 <= 1;
          state <= BEGIN_ROW;
        end
        default: ;
      endcase
    end
  end
endmodule
