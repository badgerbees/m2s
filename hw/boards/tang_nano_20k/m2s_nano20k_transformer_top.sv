// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

module m2s_nano20k_transformer_top (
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

  typedef enum logic [1:0] {IDLE, COLLECT, SEND, WAIT_TX} state_t;
  state_t state;
  wire [7:0] rx_byte;
  wire rx_valid, tx_ready, core_ready, out_valid, out_last;
  wire take = state == IDLE && rx_valid && rx_byte < 32 && core_ready;
  wire signed [7:0] score;
  logic [4:0] row, best_token;
  logic signed [7:0] best_score;
  logic [23:0] heartbeat;

  uart_rx #(.BIT_CYCLES(BIT_CYCLES)) receiver (
    .clk(core_clk), .rst(rst), .rx(uart_rx), .data(rx_byte), .valid(rx_valid), .framing_error()
  );
  uart_tx #(.BIT_CYCLES(BIT_CYCLES)) transmitter (
    .clk(core_clk), .rst(rst), .send(state == SEND), .data({3'd0,best_token}),
    .ready(tx_ready), .tx(uart_tx)
  );
  m2s_transformer_core core (
    .clk(core_clk), .rst(rst), .token_valid(take), .token(rx_byte[4:0]), .ready(core_ready),
    .out_valid(out_valid), .out_last(out_last), .out_data(score)
  );
  always_ff @(posedge core_clk) begin
    if (rst) begin
      state <= IDLE;
      heartbeat <= 0;
      best_token <= 0;
    end else begin
      heartbeat <= heartbeat + 1'b1;
      case (state)
        IDLE: if (take) begin row <= 0; state <= COLLECT; end
        COLLECT: if (out_valid) begin
          if (row == 0 || score > best_score) begin
            best_score <= score;
            best_token <= row;
          end
          row <= row + 1'b1;
          if (out_last) state <= SEND;
        end
        SEND: if (tx_ready) state <= WAIT_TX;
        WAIT_TX: if (tx_ready) state <= IDLE;
        default: state <= IDLE;
      endcase
    end
  end
  assign led = {~best_token[1:0], ~rx_valid, ~core_ready, ~pll_lock, ~heartbeat[23]};
endmodule
