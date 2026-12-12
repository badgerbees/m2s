// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

// The testbench supplies ideal generated-clock edges at CLKIN.
module rPLL #(
  parameter DEVICE = "GW2A-18C", FCLKIN = "27.0",
  parameter integer IDIV_SEL = 0, FBDIV_SEL = 4, ODIV_SEL = 4,
  parameter CLKFB_SEL = "internal"
) (
  input logic CLKIN, CLKFB, RESET, RESET_P,
  input logic [5:0] FBDSEL, IDSEL, ODSEL,
  input logic [3:0] DUTYDA, PSDA, FDLY,
  output wire CLKOUT, CLKOUTP, CLKOUTD, CLKOUTD3, LOCK
);
  logic [3:0] startup = '0;
  initial begin
    if (DEVICE != "GW2A-18C" || FCLKIN != "27.0" || IDIV_SEL != 0 ||
`ifdef M2S_TILED_PLL
        FBDIV_SEL != 2 || ODIV_SEL != 8 || CLKFB_SEL != "internal")
`else
        FBDIV_SEL != 4 || ODIV_SEL != 4 || CLKFB_SEL != "internal")
`endif
      $fatal(1, "Unexpected rPLL configuration");
  end
  always_ff @(posedge CLKIN) startup <= RESET || RESET_P ? '0 : {startup[2:0], 1'b1};
  assign CLKOUT = CLKIN;
  assign CLKOUTP = 1'b0;
  assign CLKOUTD = 1'b0;
  assign CLKOUTD3 = 1'b0;
  assign LOCK = startup[3];
endmodule
