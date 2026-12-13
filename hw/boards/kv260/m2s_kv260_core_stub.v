// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

// Filled with the mapped, verified shared_5m core before implementation.
(* black_box *)
module m2s_kv260_top (
  input wire clk, rst_n,
  input wire [15:0] s_axis_tdata,
  input wire s_axis_tvalid, s_axis_tuser,
  output wire s_axis_tready,
  output wire [15:0] m_axis_tdata,
  output wire m_axis_tvalid, m_axis_tlast,
  input wire m_axis_tready
);
endmodule
