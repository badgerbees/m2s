// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

// Registered serial stimulus exposes every core input without a 256-pin bus.
module gowin_bench #(
  parameter integer INPUT_BITS = 256,
  parameter integer OUTPUT_BITS = 128
) (
  input logic clk, rst, in_valid, serial_in,
  output logic out_valid, serial_out
);
  logic [INPUT_BITS - 1:0] stimulus;
  logic [OUTPUT_BITS - 1:0] result, captured;
  always_ff @(posedge clk) begin
    stimulus <= {stimulus[INPUT_BITS - 2:0], serial_in};
    captured <= result;
  end
  assign serial_out = ^captured;

  m2s_core core (
    .clk(clk), .rst(rst), .in_valid(in_valid), .in_data(stimulus),
    .out_valid(out_valid), .out_data(result)
  );
endmodule
