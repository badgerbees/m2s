# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Check all logits and feed the hardware argmax back during generation."""

from hashlib import sha256
import json
import re

from .tiled import simulate


def model_hashes(build):
    files = ("m2s_transformer_core.sv","m2s_kv_cache.sv","embedding.mem","transformer_weights.mem")
    return {name: sha256((build/name).read_bytes()).hexdigest() for name in files}


def verify_transformer(build, trajectory):
    data = json.loads(trajectory.read_text(encoding="utf-8"))
    frames, prompt = data["frames"], data["prompt_length"]
    if len(frames) != 128 or not 1 <= prompt < len(frames):
        raise ValueError("Expected a prompt followed by greedy generation through all 128 positions")
    for i, frame in enumerate(frames):
        logs = frame["logits"]
        if (len(logs) != 32 or not all(type(v) is int and -128 <= v <= 127 for v in logs) or
                not 0 <= frame["token"] < 32 or frame["next_token"] != logs.index(max(logs)) or
                (i >= prompt and frame["token"] != frames[i-1]["next_token"])):
            raise ValueError(f"Invalid Transformer golden frame {i}")
    (build/"tokens.mem").write_text("".join(f"{row['token']:02x}{row['next_token']:02x}\n" for row in frames),encoding="ascii")
    (build/"logits.mem").write_text("".join(f"{v&255:02x}\n" for row in frames for v in row["logits"]),encoding="ascii")
    tb = build/"transformer_tb.sv"
    tb.write_text(f"""module transformer_tb;
  bit clk, rst, token_valid;
  bit [4:0] token;
  wire ready, out_valid, out_last;
  wire signed [7:0] out_data;
  logic [15:0] tokens [0:127];
  logic signed [7:0] logits [0:4095];
  m2s_transformer_core dut (.*);
  task tick;
    #1 clk = 1;
    #1 clk = 0;
  endtask
  task run_token(input int frame, input logic [4:0] actual_token, output int best, output int ticks);
    int index;
    logic signed [7:0] best_score;
    if (!ready || actual_token != tokens[frame][12:8]) $fatal(1,"Invalid input token at %0d",frame);
    token = actual_token;
    token_valid = 1;
    tick();
    token_valid = 0;
    index = 0;
    ticks = 0;
    best = 0;
    while (index < 32 && ticks < 12000) begin
      tick();
      ticks++;
      if (out_valid) begin
        if (out_data !== logits[32*frame+index] || out_last != (index == 31))
          $fatal(1,"Frame %0d logit %0d expected %0d got %0d",frame,index,logits[32*frame+index],out_data);
        if (index == 0 || out_data > best_score) begin
          best_score = out_data;
          best = index;
        end
        index++;
      end
    end
    if (index != 32 || best != int'(tokens[frame][4:0])) $fatal(1,"Token mismatch at frame %0d",frame);
  endtask
  initial begin
    int best, ticks, total, first_ticks, last_ticks;
    $readmemh("tokens.mem",tokens);
    $readmemh("logits.mem",logits);
    rst=1;
    tick();
    rst=0;
    tick();
    total=0;
    for (int frame=0; frame<128; frame++) begin
      run_token(frame,frame<{prompt} ? tokens[frame][12:8] : 5'(best),best,ticks);
      if (frame == 0) first_ticks=ticks;
      last_ticks=ticks;
      total+=ticks;
    end
    if (ready) $fatal(1,"Full cache accepted an extra token");
    rst=1;
    tick();
    rst=0;
    tick();
    run_token(0,tokens[0][12:8],best,ticks);
    $display("PASS: 128 Transformer tokens, 4096 exact logits, cached autoregressive feedback and reset");
    $display("CYCLES %0d %0d %0d",total,first_ticks,last_ticks);
    $finish;
  end
endmodule
""",encoding="utf-8")
    output = simulate(build,"transformer_tb",("m2s_kv_cache.sv","m2s_transformer_core.sv",tb))
    print(output,end="")
    cycles = re.search(r"^CYCLES (\d+) (\d+) (\d+)$",output,re.MULTILINE)
    total, first, last = map(int,cycles.groups())
    (build/"verified.json").write_text(json.dumps({"tokens":128,"logits":4096,"generated_tokens":128-prompt,
                                                  "cycles_total":total,"first_cycles":first,"last_cycles":last,
                                                  "model_sources":model_hashes(build),
                                                  "trajectory_sha256":sha256(trajectory.read_bytes()).hexdigest()})+"\n",
                                       encoding="utf-8")
