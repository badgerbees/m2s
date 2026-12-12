// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

module m2s_kv_cache #(
  parameter integer WIDTH = 128, MAX_SEQ = 128
) (
  input wire clk, write_en, read_en,
  input wire [$clog2(MAX_SEQ)-1:0] write_addr, read_addr,
  input wire [WIDTH-1:0] key_in, value_in,
  output logic [WIDTH-1:0] key_out, value_out
);
  (* ram_style = "block" *) logic [WIDTH-1:0] keys [0:MAX_SEQ-1];
  (* ram_style = "block" *) logic [WIDTH-1:0] values [0:MAX_SEQ-1];
  always_ff @(posedge clk) begin
    if (write_en) begin
      keys[write_addr] <= key_in;
      values[write_addr] <= value_in;
    end
    if (read_en) begin
      key_out <= keys[read_addr];
      value_out <= values[read_addr];
    end
  end
endmodule
