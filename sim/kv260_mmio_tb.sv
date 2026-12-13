// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

module kv260_tb;
  localparam int TASKS=@TASKS@, FRAMES=@FRAMES@, BOOT_WORDS=@BOOT@, CONTEXT=@CONTEXT@;
  localparam int MAX_WAIT=2_000_000;
  localparam logic [15:0] TX=0, RX=4, STATUS=8, INVALID=12;
  bit clk, rst_n;
  bit [15:0] s_axi_awaddr, s_axi_araddr;
  wire [2:0] s_axi_awprot=0, s_axi_arprot=0;
  bit s_axi_awvalid, s_axi_wvalid, s_axi_bready, s_axi_arvalid, s_axi_rready;
  bit [31:0] s_axi_wdata;
  bit [3:0] s_axi_wstrb;
  wire s_axi_awready, s_axi_wready, s_axi_bvalid, s_axi_arready, s_axi_rvalid;
  wire [1:0] s_axi_bresp, s_axi_rresp;
  wire [31:0] s_axi_rdata;
  logic [31:0] tokens [0:FRAMES-1];
  logic [32767:0] expected [0:FRAMES-1];
  logic [47:0] tasks [0:TASKS-1];
  logic [15:0] boot [0:BOOT_WORDS-1];
  int ticks=0;

  m2s_kv260_axil dut (.*);

  task tick;
    #1 clk = 1;
    #1 clk = 0;
    ticks++;
  endtask

  // A signed skew exercises address-first and data-first writes; the
  // timed replay drives both channels together.
  task automatic write_reg(input logic [15:0] addr, input logic [31:0] data,
                           input logic [3:0] strb, input logic [1:0] response=0, input int skew=0);
    bit aw_done, w_done;
    s_axi_awaddr = addr;
    s_axi_wdata = data;
    s_axi_wstrb = strb;
    for (int i=0; !(aw_done && w_done); i++) begin
      if (i == MAX_WAIT) $fatal(1,"Write address/data handshake stalled");
      s_axi_awvalid = !aw_done && (skew <= 0 || i >= skew);
      s_axi_wvalid = !w_done && (skew >= 0 || i >= -skew);
      #1;
      aw_done |= s_axi_awvalid && s_axi_awready;
      w_done |= s_axi_wvalid && s_axi_wready;
      tick();
    end
    s_axi_awvalid = 0;
    s_axi_wvalid = 0;
    for (int i=0; !s_axi_bvalid; i++) begin
      if (i == MAX_WAIT) $fatal(1,"Write response stalled at %x",addr);
      tick();
    end
    repeat (skew == 0 ? 0 : 2) begin
      tick();
      if (!s_axi_bvalid || s_axi_bresp != response) $fatal(1,"B channel changed while stalled");
    end
    if (s_axi_bresp != response) $fatal(1,"Write response mismatch at %x",addr);
    s_axi_bready = 1;
    tick();
    s_axi_bready = 0;
  endtask

  task automatic read_reg(input logic [15:0] addr, output logic [31:0] data,
                          input int stalls=0, input logic [1:0] response=0);
    s_axi_araddr = addr;
    s_axi_arvalid = 1;
    #1;
    for (int i=0; !s_axi_arready; i++) begin
      if (i == MAX_WAIT) $fatal(1,"Read address handshake stalled");
      tick();
    end
    tick();
    s_axi_arvalid = 0;
    for (int i=0; !s_axi_rvalid; i++) begin
      if (i == MAX_WAIT) $fatal(1,"Read response stalled at %x",addr);
      tick();
    end
    data = s_axi_rdata;
    repeat (stalls) begin
      tick();
      if (!s_axi_rvalid || s_axi_rdata !== data || s_axi_rresp != response)
        $fatal(1,"R channel changed while stalled");
    end
    if (s_axi_rresp != response) $fatal(1,"Read response mismatch at %x",addr);
    s_axi_rready = 1;
    tick();
    s_axi_rready = 0;
  endtask

  initial begin
    int start_task, end_task, checked, suite_cycles, decode_cycles, decode_tokens, worst_decode, maximum;
    logic [31:0] data;
    checked=0; suite_cycles=0; decode_cycles=0; decode_tokens=0; worst_decode=0; maximum=0;
    if (!$value$plusargs("first_task=%d",start_task)) start_task = 0;
    if (!$value$plusargs("end_task=%d",end_task)) end_task = TASKS;
    if (start_task < 0 || start_task >= end_task || end_task > TASKS) $fatal(1,"Invalid task range");
    $readmemh("stim_tokens.mem",tokens);
    $readmemh("stim_logits.mem",expected);
    $readmemh("stim_tasks.mem",tasks);
    $readmemh("kv260_boot.mem",boot);
    tick();
    rst_n = 1;
    write_reg(INVALID,0,4'hf,2'b10,2);
    write_reg(TX,0,4'h1,2'b10,-2);
    read_reg(INVALID,data,2,2'b10);
    for (int i=0;i<BOOT_WORDS;i++) write_reg(TX,{16'b0,boot[i]},4'h3);
    read_reg(STATUS,data);
    if (data !== 32'd1) $fatal(1,"Expected an idle core after weight load");
    for (int trial=start_task;trial<end_task;trial++) begin
      int base, prefix, length, total, first, middle, last;
      logic [15:0] previous;
      total=0;
      base = int'(tasks[trial][47:32]);
      prefix = int'(tasks[trial][31:16]);
      length = int'(tasks[trial][15:0]);
      for (int index=0;index<length;index++) begin
        int frame, start_cycle, cycles, stalls;
        logic [15:0] token;
        frame = base+index;
        token = index < prefix ? tokens[frame][31:16] : previous;
        start_cycle = ticks;
        write_reg(TX,{15'b0,(index == 0),token},4'h7);
        stalls = frame%3;
        read_reg(RX,data,stalls);
        cycles = ticks-start_cycle-stalls;
        if (data !== {15'b0,1'b1,tokens[frame][15:0]}) $fatal(1,"Token mismatch at frame %0d",frame);
        if (dut.core.logits !== expected[frame]) $fatal(1,"Logit mismatch at frame %0d",frame);
        previous = data[15:0];
        checked++;
        total += cycles;
        if (index == 0) first = cycles;
        if (index == 94) middle = cycles;
        if (index == CONTEXT-1) last = cycles;
        if (cycles > maximum) maximum = cycles;
        if (trial<TASKS-1) begin
          suite_cycles += cycles;
          if (index >= prefix-1) begin
            decode_cycles += cycles;
            decode_tokens++;
            if (cycles > worst_decode) worst_decode = cycles;
          end
        end
      end
      if (length == CONTEXT) begin
        read_reg(STATUS,data);
        if (data !== 32'b0) $fatal(1,"Expected context limit backpressure");
        if (trial == TASKS-1) $display("CONTEXT_CYCLES %0d %0d %0d %0d",total,first,middle,last);
      end
    end
    $display("PASS %0d AXI token replies and %0d bit-exact logits",checked,2048*checked);
    $display("METRICS %0d %0d %0d %0d %0d",suite_cycles,decode_cycles,decode_tokens,worst_decode,maximum);
    $finish;
  end
endmodule
