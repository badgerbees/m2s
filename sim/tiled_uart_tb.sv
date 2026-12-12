// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

module tiled_uart_tb #(
  parameter integer FRAMES = 128,
  parameter integer TIMEOUT = 15000
);
  localparam integer CORE_HZ = 81_000_000, BAUD = 921_600;
  bit clk, btn_s1, uart_rx;
  wire uart_tx;
  wire [5:0] led;
  longint cycles;
  logic [15:0] stream [0:FRAMES-1];
  m2s_nano20k_tiled_top dut (.*);

  task tick;
    #1 clk = 1;
    #1 clk = 0;
    cycles++;
  endtask

  task wait_bits(input longint started, input int half_bits);
    // Sample the nominal host baud, independently of the RTL divider's rounding.
    while ((cycles-started) * (2*BAUD) < CORE_HZ * longint'(half_bits)) tick();
  endtask

  task send_byte(input [7:0] data);
    logic [9:0] bits;
    longint started;
    bits = {1'b1, data, 1'b0};
    started = cycles;
    for (int i=0; i<10; i++) begin
      uart_rx = bits[i];
      wait_bits(started, 2*i+2);
    end
  endtask

  task receive_byte(output [7:0] data);
    longint deadline, started;
    deadline = cycles + longint'(TIMEOUT);
    while (uart_tx && cycles < deadline) tick();
    if (uart_tx) $fatal(1, "UART timeout");
    started = cycles;
    wait_bits(started, 1);
    if (uart_tx) $fatal(1, "UART invalid start bit");
    for (int i=0; i<8; i++) begin
      wait_bits(started, 2*i+3);
      data[i] = uart_tx;
    end
    wait_bits(started, 19);
    if (!uart_tx) $fatal(1, "UART invalid stop bit");
    wait_bits(started, 20);
  endtask

  initial begin
    longint started;
    logic [7:0] response;
    $readmemh("uart_frames.mem", stream);
    uart_rx = 1;
    btn_s1 = 1;
    repeat (16) tick();
    btn_s1 = 0;
    repeat (16) tick();
    started = cycles;
    for (int i=0; i<FRAMES; i++) begin
      send_byte(stream[i][15:8]);
      receive_byte(response);
      if (response !== stream[i][7:0])
        $fatal(1, "UART token %0d expected %0d got %0d", i, stream[i][7:0], response);
    end
    $display("PASS: %0d exact UART tokens", FRAMES);
    $display("UART_CYCLES %0d", cycles-started);
    $finish;
  end
endmodule
