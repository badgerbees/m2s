// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

// Single-outstanding AXI4-Lite bridge to the M2S token stream.
module m2s_kv260_axil (
  (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK",
     X_INTERFACE_PARAMETER = "XIL_INTERFACENAME clk, ASSOCIATED_BUSIF S_AXI, ASSOCIATED_RESET rst_n" *)
  input wire clk,
  (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst_n RST",
     X_INTERFACE_PARAMETER = "XIL_INTERFACENAME rst_n, POLARITY ACTIVE_LOW" *)
  input wire rst_n,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWADDR",
     X_INTERFACE_PARAMETER = "XIL_INTERFACENAME S_AXI, PROTOCOL AXI4LITE, ADDR_WIDTH 16, DATA_WIDTH 32" *)
  input wire [15:0] s_axi_awaddr,
  input wire [2:0] s_axi_awprot,
  input wire s_axi_awvalid,
  output reg s_axi_awready,
  input wire [31:0] s_axi_wdata,
  input wire [3:0] s_axi_wstrb,
  input wire s_axi_wvalid,
  output reg s_axi_wready,
  output reg [1:0] s_axi_bresp,
  output reg s_axi_bvalid,
  input wire s_axi_bready,
  input wire [15:0] s_axi_araddr,
  input wire [2:0] s_axi_arprot,
  input wire s_axi_arvalid,
  output reg s_axi_arready,
  output reg [31:0] s_axi_rdata,
  output reg [1:0] s_axi_rresp,
  output reg s_axi_rvalid,
  input wire s_axi_rready
);
  localparam [15:0] TX=16'h0000, RX=16'h0004, STATUS=16'h0008;
  localparam [1:0] OKAY=2'b00, SLVERR=2'b10;

  reg [15:0] awaddr, araddr;
  reg [16:0] wdata;
  reg [2:0] wstrb;
  wire execute_write = !s_axi_awready && !s_axi_wready && !s_axi_bvalid;
  wire token_write = awaddr == TX && &wstrb[1:0];
  wire token_valid = execute_write && token_write;
  wire execute_read = !s_axi_arready && !s_axi_rvalid;
  wire reply_ready = execute_read && araddr == RX;
  wire token_ready, reply_valid, reply_last;
  wire [15:0] reply;

  m2s_kv260_top core (
    .clk(clk), .rst_n(rst_n),
    .s_axis_tdata(wdata[15:0]), .s_axis_tuser(token_valid && wstrb[2] && wdata[16]),
    .s_axis_tvalid(token_valid), .s_axis_tready(token_ready),
    .m_axis_tdata(reply), .m_axis_tvalid(reply_valid),
    .m_axis_tready(reply_ready), .m_axis_tlast(reply_last)
  );

  always @(posedge clk) begin
    if (!rst_n) begin
      s_axi_awready <= 1;
      s_axi_wready <= 1;
      s_axi_arready <= 1;
      s_axi_bvalid <= 0;
      s_axi_rvalid <= 0;
      s_axi_bresp <= OKAY;
      s_axi_rresp <= OKAY;
      s_axi_rdata <= 0;
      awaddr <= 0;
      wdata <= 0;
      wstrb <= 0;
      araddr <= 0;
    end else begin
      if (s_axi_awready && s_axi_awvalid) begin
        awaddr <= s_axi_awaddr;
        s_axi_awready <= 0;
      end
      if (s_axi_wready && s_axi_wvalid) begin
        wdata <= s_axi_wdata[16:0];
        wstrb <= s_axi_wstrb[2:0];
        s_axi_wready <= 0;
      end
      if (s_axi_arready && s_axi_arvalid) begin
        araddr <= s_axi_araddr;
        s_axi_arready <= 0;
      end
      if (execute_write && (!token_write || token_ready)) begin
        s_axi_bresp <= token_write ? OKAY : SLVERR;
        s_axi_bvalid <= 1;
      end
      if (s_axi_bvalid && s_axi_bready) begin
        s_axi_bvalid <= 0;
        s_axi_awready <= 1;
        s_axi_wready <= 1;
      end
      if (execute_read && (araddr != RX || reply_valid)) begin
        case (araddr)
          RX:     begin s_axi_rdata <= {15'b0, reply_last, reply}; s_axi_rresp <= OKAY; end
          STATUS: begin s_axi_rdata <= {30'b0, reply_valid, token_ready}; s_axi_rresp <= OKAY; end
          default: begin s_axi_rdata <= 0; s_axi_rresp <= SLVERR; end
        endcase
        s_axi_rvalid <= 1;
      end
      if (s_axi_rvalid && s_axi_rready) begin
        s_axi_rvalid <= 0;
        s_axi_arready <= 1;
      end
    end
  end
endmodule
