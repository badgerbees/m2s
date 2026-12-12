// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

module m2s_primer20k_top #(
  parameter integer UART_BAUD = 921600,
  parameter integer LED_COUNT = 4
) (
  input logic clk, rst_n, uart_rx,
  output wire uart_tx,
  output wire [LED_COUNT-1:0] led
`ifdef TANG_NANO_PROBES
  , output wire probe_start, probe_valid
`endif
`ifdef TANG_PWM
  , output wire pwm
`endif
);
  localparam integer CORE_HZ = 135_000_000;
  localparam integer BIT_CYCLES = (CORE_HZ + UART_BAUD / 2) / UART_BAUD;
  localparam integer REPLY_BYTES = 24;
  localparam integer RESPONSE_BITS = REPLY_BYTES * 8;
  localparam integer FRAME_TIMEOUT_TICKS = CORE_HZ / 250 / 4096;

  (* keep *) wire core_clk;
  wire pll_lock;
  rPLL #(
    .DEVICE("GW2A-18C"), .FCLKIN("27.0"),
    .IDIV_SEL(0), .FBDIV_SEL(4), .ODIV_SEL(4), .CLKFB_SEL("internal")
  ) pll (
    .CLKIN(clk), .CLKOUT(core_clk), .LOCK(pll_lock),
    .CLKOUTP(), .CLKOUTD(), .CLKOUTD3(), .CLKFB(1'b0),
    .RESET(1'b0), .RESET_P(1'b0), .FBDSEL(6'b0), .IDSEL(6'b0),
    .ODSEL(6'b0), .DUTYDA(4'b0), .PSDA(4'b0), .FDLY(4'b0)
  );

  wire reset_n = rst_n && pll_lock;
  (* async_reg = "true" *) logic [2:0] reset_sync;
  always_ff @(posedge core_clk or negedge reset_n) begin
    if (!reset_n) reset_sync <= '0;
    else reset_sync <= {reset_sync[1:0], 1'b1};
  end
  wire rst = !reset_sync[2];

  wire [7:0] rx_byte;
  wire rx_valid, rx_error, tx_ready;
  logic [RESPONSE_BITS-1:0] response;
  typedef enum logic [1:0] {REPLY_IDLE, FETCH_GROUPS, FETCH_BYTE, SEND_BYTE} reply_state_t;
  reply_state_t reply_state;
  logic [4:0] reply_index;
  logic [47:0] candidate_bytes;
  logic [7:0] reply_byte;
  wire send = reply_state == SEND_BYTE && tx_ready;
  uart_rx #(.BIT_CYCLES(BIT_CYCLES)) receiver (
    .clk(core_clk), .rst(rst), .rx(uart_rx),
    .data(rx_byte), .valid(rx_valid), .framing_error(rx_error)
  );
  uart_tx #(.BIT_CYCLES(BIT_CYCLES)) transmitter (
    .clk(core_clk), .rst(rst), .send(send), .data(reply_byte),
    .ready(tx_ready), .tx(uart_tx)
  );

  logic [255:0] frame;
  logic [4:0] received;
  logic [8:0] frame_deadline;
  logic collect;
  logic [7:0] pending_byte;
  logic core_start, in_flight;
  wire core_valid;
  wire [127:0] logits;
  wire busy = in_flight || reply_state != REPLY_IDLE || !tx_ready;
  m2s_core policy (
    .clk(core_clk), .rst(rst), .in_valid(core_start), .in_data(frame),
    .out_valid(core_valid), .out_data(logits)
  );

  logic [31:0] cycles, previous_cycle;
  logic [7:0] inference_cycles;
  for (genvar byte_index = 0; byte_index < 4; byte_index++) begin : cycle_counter
    wire increment;
    if (byte_index == 0) assign increment = 1'b1;
    else assign increment = &cycles[8*byte_index-1:0];
    always_ff @(posedge core_clk) begin
      if (rst) cycles[8*byte_index +: 8] <= '0;
      else if (increment) cycles[8*byte_index +: 8] <= cycles[8*byte_index +: 8] + 1'b1;
    end
  end

  wire [8:0] coarse_time = cycles[20:12];
  logic [8:0] inference_flash;
  logic [8:0] flash_deadline;
  always_ff @(posedge core_clk) begin
    if (rst) begin
      collect <= 1'b0;
      pending_byte <= '0;
    end else begin
      collect <= rx_valid && !busy;
      if (rx_valid) pending_byte <= rx_byte;
    end
  end

  // Keep the response stable while two narrow mux stages fetch each byte.
  for (genvar group = 0; group < REPLY_BYTES / 4; group++) begin : reply_mux
    always_ff @(posedge core_clk) if (reply_state == FETCH_GROUPS)
      candidate_bytes[8*group +: 8] <= response[32*group + 8*int'(reply_index[1:0]) +: 8];
  end
  always_ff @(posedge core_clk) begin
    if (rst) begin
      response <= '0;
      reply_index <= '0;
      reply_byte <= '0;
      reply_state <= REPLY_IDLE;
    end else begin
      case (reply_state)
        REPLY_IDLE: if (core_valid && in_flight) begin
          response <= {8'd0, inference_cycles, previous_cycle, logits, 16'h3149};
          reply_index <= '0;
          reply_state <= FETCH_GROUPS;
        end
        FETCH_GROUPS: reply_state <= FETCH_BYTE;
        FETCH_BYTE: begin
          reply_byte <= candidate_bytes[8*int'(reply_index[4:2]) +: 8];
          reply_state <= SEND_BYTE;
        end
        SEND_BYTE: if (tx_ready) begin
          reply_index <= reply_index + 1'b1;
          reply_state <= reply_index == 5'(REPLY_BYTES - 1) ? REPLY_IDLE : FETCH_GROUPS;
        end
        default: reply_state <= REPLY_IDLE;
      endcase
    end
  end

  always_ff @(posedge core_clk) begin
    core_start <= 1'b0;
    if (rst) begin
      received <= '0;
      frame <= '0;
      frame_deadline <= '0;
      in_flight <= 1'b0;
      previous_cycle <= '0;
      inference_cycles <= '0;
      inference_flash <= '0;
      flash_deadline <= '0;
    end else begin
      previous_cycle <= cycles;
      if (inference_flash != 0 && coarse_time == flash_deadline) inference_flash <= '0;
      if (rx_error) begin
        received <= '0;
      end else if (collect) begin
        frame <= {pending_byte, frame[255:8]};
        received <= received + 1'b1;
        frame_deadline <= coarse_time + 9'(FRAME_TIMEOUT_TICKS);
        if (received == 31) begin
          core_start <= 1'b1;
          in_flight <= 1'b1;
        end
      end else if (received != 0 && coarse_time == frame_deadline) begin
        received <= '0;
      end
      if (core_start) inference_cycles <= '0;
      else if (in_flight) inference_cycles <= inference_cycles + 1'b1;

      if (core_valid && in_flight) begin
        in_flight <= 1'b0;
        inference_flash <= 9'd1;
        flash_deadline <= coarse_time + 9'd400;
      end
    end
  end
  assign led[3:0] = {~busy, ~pll_lock, !(|inference_flash), ~cycles[26]};

  if (LED_COUNT == 6) begin : nano_status
    logic rx_flash, subtotal_valid, score_valid, action;
    logic [8:0] rx_deadline;
    logic signed [5:0] subtotal [0:7];
    logic signed [7:0] score [0:1];
    wire result_valid = core_valid && in_flight;

    for (genvar group = 0; group < 8; group++) begin : action_groups
      always_ff @(posedge core_clk) if (result_valid)
        subtotal[group] <= 6'($signed(logits[16*group    +: 4])) +
                           6'($signed(logits[16*group+4  +: 4])) +
                           6'($signed(logits[16*group+8  +: 4])) +
                           6'($signed(logits[16*group+12 +: 4]));
    end
    for (genvar side = 0; side < 2; side++) begin : action_scores
      always_ff @(posedge core_clk) if (subtotal_valid)
        score[side] <= 8'(subtotal[4*side])   + 8'(subtotal[4*side+1]) +
                       8'(subtotal[4*side+2]) + 8'(subtotal[4*side+3]);
    end
    always_ff @(posedge core_clk) begin
      if (rst) begin
        rx_flash <= 1'b0;
        rx_deadline <= '0;
        subtotal_valid <= 1'b0;
        score_valid <= 1'b0;
        action <= 1'b0;
      end else begin
        if (rx_valid) begin
          rx_flash <= 1'b1;
          rx_deadline <= coarse_time + 9'd400;
        end else if (coarse_time == rx_deadline) rx_flash <= 1'b0;
        subtotal_valid <= result_valid;
        score_valid <= subtotal_valid;
        if (score_valid) action <= score[1] > score[0];
      end
    end
    assign led[5:4] = {~action, ~rx_flash};
  end

`ifdef TANG_NANO_PROBES
  logic launch_probe;
  always_ff @(posedge core_clk) launch_probe <= !rst && core_start;
  assign probe_start = launch_probe;
  assign probe_valid = core_valid;
`endif

`ifdef TANG_PWM
  logic [3:0] duty;
  logic pwm_armed;
  always_ff @(posedge core_clk) begin
    if (rst) begin
      duty <= '0;
      pwm_armed <= 1'b0;
    end else if (core_valid && in_flight) begin
      duty <= logits[3:0] ^ 4'h8;
      pwm_armed <= 1'b1;
    end
  end
  assign pwm = pwm_armed && cycles[17:14] < duty;
`endif
endmodule
