// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

module m2s_nano20k_top #(
  parameter integer UART_BAUD = 921600
) (
  input wire clk, btn_s1, uart_rx,
  output wire uart_tx,
  output wire [5:0] led
`ifdef TANG_PWM
  , output wire pwm
`endif
`ifdef TANG_NANO_PROBES
  , output wire probe_start, probe_valid
`endif
);
  // S1 connects to 3.3 V when pressed. The shared reset synchronizer
  // asserts asynchronously and releases on locked core-clock edges.
  wire rst_n = !btn_s1;
  m2s_primer20k_top #(.UART_BAUD(UART_BAUD), .LED_COUNT(6)) link (
    .clk(clk), .rst_n(rst_n), .uart_rx(uart_rx), .uart_tx(uart_tx), .led(led)
`ifdef TANG_PWM
    , .pwm(pwm)
`endif
`ifdef TANG_NANO_PROBES
    , .probe_start(probe_start), .probe_valid(probe_valid)
`endif
  );
endmodule
