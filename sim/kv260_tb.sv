// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

module kv260_tb;
  localparam integer TASKS=@TASKS@, FRAMES=@FRAMES@, WINDOW=@WINDOW@, TRACE=@TRACE@;
  localparam integer TOKEN_BITS=@TOKEN_BITS@, LOGIT_BITS=@LOGIT_BITS@, VOCAB=@VOCAB@, DROP_LAST=@DROP_LAST@;
  localparam integer CONTEXT=@CONTEXT@, MIDDLE=@MIDDLE@, BOOT_WORDS=@BOOT@;
  bit clk, rst_n;
  bit [TOKEN_BITS-1:0] s_axis_tdata;
  bit s_axis_tvalid, s_axis_tuser, m_axis_tready;
  wire [TOKEN_BITS-1:0] m_axis_tdata;
  wire s_axis_tready, m_axis_tvalid, m_axis_tlast;
  logic [2*TOKEN_BITS-1:0] tokens [0:FRAMES-1];
  logic [VOCAB*LOGIT_BITS-1:0] expected [0:FRAMES-1];
  logic [47:0] tasks [0:TASKS-1];
  logic [15:0] boot [0:(BOOT_WORDS > 0 ? BOOT_WORDS-1 : 0)];
  m2s_kv260_top dut (.*);

  task tick;
    #1 clk = 1;
    #1 clk = 0;
  endtask

  initial begin
    int suite_cycles, decode_cycles, decode_tokens, worst_decode, maximum;
    int first_task, end_task, checked_frames;
    if (!$value$plusargs("first_task=%d",first_task)) first_task = 0;
    if (!$value$plusargs("end_task=%d",end_task)) end_task = TASKS;
    if (first_task < 0 || first_task >= end_task || end_task > TASKS) $fatal(1,"Invalid task range");
    checked_frames = 0;
    if (TRACE != 0 && BOOT_WORDS == 0) begin
      $dumpfile("@TRACE_FILE@");
      $dumpvars(0,dut);
    end
    $readmemh("stim_tokens.mem",tokens);
    $readmemh("stim_logits.mem",expected);
    $readmemh("stim_tasks.mem",tasks);
    tick();
    rst_n = 1;
    if (BOOT_WORDS > 0) begin
      $readmemh("kv260_boot.mem",boot);
      for (int i=0;i<BOOT_WORDS;i++) begin
        s_axis_tdata = TOKEN_BITS'(boot[i]);
        s_axis_tvalid = 1;
        #1;
        if (!s_axis_tready || m_axis_tvalid) $fatal(1,"Boot word %0d refused",i);
        tick();
      end
      s_axis_tvalid = 0;
    end
    if (TRACE != 0 && BOOT_WORDS > 0) begin
      $dumpfile("@TRACE_FILE@");
      $dumpvars(0,dut);
    end
    m_axis_tready = TRACE != 0;
    tick();
    for (int trial=first_task;trial<end_task;trial++) begin
      int base, prefix, length;
      int context_cycles, first_cycles, middle_cycles, last_cycles;
      bit [TOKEN_BITS-1:0] previous_token;
      base = int'(tasks[trial][47:32]);
      prefix = int'(tasks[trial][31:16]);
      length = int'(tasks[trial][15:0]);
      checked_frames += length;
      context_cycles = 0;
      first_cycles = 0;
      middle_cycles = 0;
      last_cycles = 0;
      for (int index=0;index<length;index++) begin
        int cycles, frame, stalls;
        cycles = 0;
        frame = base+index;
        s_axis_tdata = index < prefix ? tokens[frame][2*TOKEN_BITS-1:TOKEN_BITS] : previous_token;
        s_axis_tuser = index == 0;
        s_axis_tvalid = 1;
        #1;
        if (!s_axis_tready) $fatal(1,"Input refused, task %0d index %0d",trial,index);
        tick();
        s_axis_tuser = 0;
        s_axis_tvalid = 0;
        while (!m_axis_tvalid && cycles < (BOOT_WORDS > 0 ? 2_000_000 : 65_536)) begin
          tick();
          cycles++;
        end
        if (!m_axis_tvalid || !m_axis_tlast || m_axis_tdata !== tokens[frame][TOKEN_BITS-1:0])
          $fatal(1,"Task %0d index %0d token expected %0d got %0d valid=%0d",trial,index,
                 tokens[frame][TOKEN_BITS-1:0],m_axis_tdata,m_axis_tvalid);
        if (dut.logits !== expected[frame]) begin
          for (int i=0;i<VOCAB;i++)
            if (dut.logits[LOGIT_BITS*i+:LOGIT_BITS] !== expected[frame][LOGIT_BITS*i+:LOGIT_BITS])
              $fatal(1,"Task %0d index %0d logit %0d expected %0d got %0d",trial,index,i,
                     $signed(expected[frame][LOGIT_BITS*i+:LOGIT_BITS]),$signed(dut.logits[LOGIT_BITS*i+:LOGIT_BITS]));
        end
        previous_token = m_axis_tdata;
        if (@CAPTURE@ && trial < TASKS-1 && index >= prefix-1)
          $display("RTL_REPLY %0d %0d",trial,m_axis_tdata);
        if (cycles+2 > maximum) maximum = cycles+2;
        if (trial == TASKS-1 && length == CONTEXT && TRACE == 0) begin
          context_cycles += cycles+2;
          case (index)
            0: first_cycles = cycles+2;
            MIDDLE-1: middle_cycles = cycles+2;
            CONTEXT-1: last_cycles = cycles+2;
            default: ;
          endcase
        end
        if (trial<TASKS-1 || TRACE != 0) begin
          suite_cycles += cycles+2;
          if (index >= prefix-1 && index < length-DROP_LAST) begin
            decode_cycles += cycles+2;
            decode_tokens++;
            if (cycles+2 > worst_decode) worst_decode = cycles+2;
          end
        end
        // Hold READY low through different numbers of clocks and test the AXI
        // stability rule. These injected stalls are outside the benchmark.
        stalls = TRACE == 0 ? frame%3 : 0;
        repeat (stalls) begin
          tick();
          if (!m_axis_tvalid || !m_axis_tlast || m_axis_tdata !== previous_token || s_axis_tready)
            $fatal(1,"AXI output changed while backpressured");
        end
        m_axis_tready = 1;
        tick();
        if (TRACE == 0) m_axis_tready = 0;
        if (WINDOW != 0) begin
          if (cycles+2 > WINDOW) $fatal(1,"Trace window too short");
          repeat (WINDOW-cycles-2) tick();
        end
      end
      if (length == CONTEXT) begin
        #1;
        if (s_axis_tready) $fatal(1,"Accepted an unmarked token beyond the context limit");
        s_axis_tuser = 1;
        #1;
        if (!s_axis_tready) $fatal(1,"Refused sequence restart at context limit");
        if (trial == TASKS-1 && TRACE == 0)
          $display("CONTEXT_CYCLES %0d %0d %0d %0d",
                   context_cycles,first_cycles,middle_cycles,last_cycles);
      end
    end
    $display("PASS %0d AXI token replies and %0d bit-exact logits",checked_frames,VOCAB*checked_frames);
    $display("METRICS %0d %0d %0d %0d %0d",suite_cycles,decode_cycles,decode_tokens,worst_decode,maximum);
    $finish;
  end
endmodule
