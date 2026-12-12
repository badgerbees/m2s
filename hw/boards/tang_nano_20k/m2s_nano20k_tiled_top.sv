// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

module m2s_nano20k_tiled_top (
  input wire clk, btn_s1, uart_rx,
  output wire uart_tx,
  output wire [5:0] led
);
  localparam integer BIT_CYCLES = (81_000_000 + 921_600/2) / 921_600;
  (* keep *) wire core_clk;
  wire pll_lock;
  rPLL #(.DEVICE("GW2A-18C"), .FCLKIN("27.0"), .IDIV_SEL(0), .FBDIV_SEL(2),
         .ODIV_SEL(8), .CLKFB_SEL("internal")) pll (
    .CLKIN(clk), .CLKOUT(core_clk), .LOCK(pll_lock), .CLKOUTP(), .CLKOUTD(), .CLKOUTD3(),
    .CLKFB(1'b0), .RESET(1'b0), .RESET_P(1'b0), .FBDSEL(6'b0), .IDSEL(6'b0),
    .ODSEL(6'b0), .DUTYDA(4'b0), .PSDA(4'b0), .FDLY(4'b0)
  );
  wire reset_n = !btn_s1 && pll_lock;
  (* async_reg = "true" *) logic [2:0] reset_sync;
  always_ff @(posedge core_clk or negedge reset_n)
    if (!reset_n) reset_sync <= '0;
    else reset_sync <= {reset_sync[1:0], 1'b1};
  wire rst = !reset_sync[2];

  typedef enum logic [2:0] {IDLE, LOAD, START, COLLECT, SEND, WAIT_TX} state_t;
  state_t state;
  wire [7:0] rx_byte;
  wire rx_valid, tx_ready;
  logic [4:0] best_token, output_index;
  logic signed [7:0] best_score;
  logic [49:0] history, load_history;
  logic [3:0] input_tile;
  wire core_ready, out_valid, out_last;
  wire signed [7:0] out_data;
  logic [23:0] heartbeat;

  uart_rx #(.BIT_CYCLES(BIT_CYCLES)) receiver (
    .clk(core_clk), .rst(rst), .rx(uart_rx), .data(rx_byte), .valid(rx_valid), .framing_error()
  );
  uart_tx #(.BIT_CYCLES(BIT_CYCLES)) transmitter (
    .clk(core_clk), .rst(rst), .send(state == SEND), .data({3'd0,best_token}),
    .ready(tx_ready), .tx(uart_tx)
  );

  // Each of the ten 32-lane input tiles is a one-hot character, oldest first.
  wire [127:0] one_hot = 128'h7 << {load_history[49:45], 2'b00};
`ifdef M2S_HYBRID
  m2s_hybrid_core core (
`else
  m2s_tiled_core core (
`endif
    .clk(core_clk), .rst(rst), .start(state == START), .load_en(state == LOAD),
    .load_addr({12'd0,input_tile}), .load_data(one_hot), .ready(core_ready),
    .out_valid(out_valid), .out_last(out_last), .out_data(out_data)
  );

  always_ff @(posedge core_clk) begin
    if (rst) begin
      state <= IDLE;
      history <= '0;
      best_token <= '0;
      heartbeat <= '0;
    end else begin
      heartbeat <= heartbeat + 1'b1;
      case (state)
        IDLE: if (core_ready && rx_valid && rx_byte < 32) begin
          history <= {history[44:0], rx_byte[4:0]};
          load_history <= {history[44:0], rx_byte[4:0]};
          input_tile <= '0;
          state <= LOAD;
        end
        LOAD: begin
          load_history <= load_history << 5;
          input_tile <= input_tile + 1'b1;
          if (input_tile == 9) state <= START;
        end
        START: begin
          output_index <= '0;
          state <= COLLECT;
        end
        COLLECT: if (out_valid) begin
          if (output_index == 0 || out_data > best_score) begin
            best_score <= out_data;
            best_token <= output_index;
          end
          output_index <= output_index + 1'b1;
          if (out_last) state <= SEND;
        end
        SEND: if (tx_ready) state <= WAIT_TX;
        WAIT_TX: if (tx_ready) state <= IDLE;
        default: state <= IDLE;
      endcase
    end
  end

  assign led = {~best_token[1:0], ~rx_valid, state == IDLE, ~pll_lock, ~heartbeat[23]};
endmodule
