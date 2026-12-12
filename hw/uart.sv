// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

module uart_rx #(
  parameter integer BIT_CYCLES = 146
) (
  input logic clk, rst, rx,
  output logic [7:0] data,
  output logic valid, framing_error
);
  localparam integer W = $clog2(BIT_CYCLES);
  typedef enum logic [1:0] {IDLE, START, DATA, STOP} state_t;
  state_t state;
  logic [W-1:0] timer;
  logic [2:0] index;
  logic [7:0] shift;
  (* async_reg = "true" *) logic [1:0] sync_rx;

  always_ff @(posedge clk) begin
    if (rst) sync_rx <= '1;
    else sync_rx <= {sync_rx[0], rx};
  end

  always_ff @(posedge clk) begin
    valid <= 1'b0;
    framing_error <= 1'b0;
    if (rst) begin
      state <= IDLE;
      timer <= '0;
      index <= '0;
      shift <= '0;
      data <= '0;
    end else if (state == IDLE) begin
      if (!sync_rx[1]) begin
        state <= START;
        timer <= W'(BIT_CYCLES / 2 - 1);
      end
    end else if (timer != 0) begin
      timer <= timer - 1'b1;
    end else begin
      timer <= W'(BIT_CYCLES - 1);
      case (state)
        START: begin
          state <= sync_rx[1] ? IDLE : DATA;
          index <= '0;
        end
        DATA: begin
          shift <= {sync_rx[1], shift[7:1]};
          index <= index + 1'b1;
          if (index == 7) state <= STOP;
        end
        STOP: begin
          state <= IDLE;
          data <= shift;
          valid <= sync_rx[1];
          framing_error <= !sync_rx[1];
        end
        default: state <= IDLE;
      endcase
    end
  end
endmodule

module uart_tx #(
  parameter integer BIT_CYCLES = 146
) (
  input logic clk, rst, send,
  input logic [7:0] data,
  output wire ready, tx
);
  localparam integer W = $clog2(BIT_CYCLES);
  logic [W-1:0] timer;
  logic [3:0] remaining;
  logic [9:0] shift;
  assign ready = remaining == 0;
  assign tx = shift[0];

  always_ff @(posedge clk) begin
    if (rst) begin
      timer <= '0;
      remaining <= '0;
      shift <= '1;
    end else if (ready) begin
      if (send) begin
        shift <= {1'b1, data, 1'b0};
        remaining <= 4'd10;
        timer <= W'(BIT_CYCLES - 1);
      end
    end else if (timer == 0) begin
      shift <= {1'b1, shift[9:1]};
      remaining <= remaining - 1'b1;
      timer <= W'(BIT_CYCLES - 1);
    end else begin
      timer <= timer - 1'b1;
    end
  end
endmodule
