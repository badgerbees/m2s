# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Check every tiled core logit and the fixed latency in Verilator."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from shutil import which
import subprocess


def simulate(build, top, sources, *, object_directory=None, jobs=4, invocations=((),)):
    compiler = which("verilator")
    if compiler is None:
        raise FileNotFoundError("verilator was not found on PATH")
    # Verilator's generated Make dependencies record absolute tool and source paths.
    location = sha256(f"{Path(compiler).resolve()}\n{build.resolve()}".encode()).hexdigest()[:10]
    objects = object_directory or f"obj_{top}_{location}"
    with (build / f"{top}.log").open("w", encoding="utf-8") as log:
        status = subprocess.run([compiler, "--binary", "--timing", "-j", str(jobs), "--top-module", top,
                                 "--Mdir", str(objects), *map(str, sources)],
                                cwd=build, stdout=log, stderr=subprocess.STDOUT)
    if status.returncode:
        raise RuntimeError(f"Verilator build failed. See {log.name}")
    def replay(arguments):
        result = subprocess.run([build / objects / f"V{top}",*arguments], cwd=build, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(result.stdout.rstrip())
        return result.stdout

    if len(invocations) == 1:
        return replay(invocations[0])
    with ThreadPoolExecutor(max_workers=len(invocations)) as workers:
        return "".join(workers.map(replay,invocations))


def verify_tiled(build, trajectory, *, trace_cycles=None, limit=None):
    config = json.loads((build / "rtl.json").read_text(encoding="utf-8"))
    core = f"m2s_{config['mode']}_core"
    frames = json.loads(trajectory.read_text(encoding="utf-8"))[:limit]
    if not frames:
        raise ValueError("Golden trajectory is empty")
    inputs, outputs = config["input_channels"], config["output_channels"]
    lanes, tiles, cycles = config["lanes"], config["input_tiles"], config["latency_cycles"]
    if trace_cycles is not None and trace_cycles < cycles:
        raise ValueError("Trace window must cover the complete inference")
    dump = '$dumpfile("activity.vcd"); $dumpvars(0, dut);' if trace_cycles is not None else ""
    idle = f"repeat ({trace_cycles-cycles}) tick();" if trace_cycles and trace_cycles > cycles else ""
    signed_limit = 1 << (config["output_bits"] - 1)
    packed, expected = [], []
    for i, frame in enumerate(frames):
        x, y = frame["input"], frame["output"]
        if (len(x) != inputs or len(y) != outputs or
                any(type(v) is not int or not -8 <= v < 8 for v in x) or
                any(type(v) is not int or not -signed_limit <= v < signed_limit for v in y)):
            raise ValueError(f"Frame {i} does not match the tiled input/output shape or format")
        if config.get("input_encoding") == "onehot7" and (
                any(v not in (0,7) for v in x) or any(x[j:j+lanes].count(7) != 1 for j in range(0,inputs,lanes))):
            raise ValueError(f"Frame {i} needs one activation of 7 per one-hot tile")
        packed.extend(f"{sum((v & 15) << (4*j) for j, v in enumerate(x[t:t+lanes])):0{lanes}x}"
                      for t in range(0, inputs, lanes))
        expected.extend(f"{v & 255:02x}" for v in y)
    for name, values in (("inputs.mem", packed), ("expected.mem", expected)):
        (build / name).write_text("\n".join(values) + "\n", encoding="ascii")
    tb = build / "tiled_tb.sv"
    tb.write_text(f"""module tiled_tb;
  bit clk, rst, start, load_en;
  bit [15:0] load_addr;
  bit [{lanes*4-1}:0] load_data;
  wire ready, out_valid, out_last;
  wire signed [7:0] out_data;
  logic [{lanes*4-1}:0] stimuli [0:{len(packed)-1}];
  logic signed [7:0] expected [0:{len(expected)-1}];
  {core} dut (.*);
  task tick;
    #1 clk = 1;
    #1 clk = 0;
  endtask
  initial begin
    {dump}
    $readmemh("inputs.mem", stimuli);
    $readmemh("expected.mem", expected);
    rst = 1;
    tick();
    rst = 0;
    for (int frame=0; frame<{len(frames)}; frame++) begin
      int index;
      index = 0;
      for (int tile=0; tile<{tiles}; tile++) begin
        load_en = 1;
        load_addr = 16'(tile);
        load_data = stimuli[frame*{tiles}+tile];
        tick();
      end
      load_en = 0;
      start = 1;
      tick();
      start = 0;
      for (int cycle=1; cycle<={cycles}; cycle++) begin
        tick();
        if (out_valid) begin
          if (index >= {outputs} || out_data !== expected[frame*{outputs}+index])
            $fatal(1, "Frame %0d logit %0d expected %0d got %0d", frame, index,
                   expected[frame*{outputs}+index], out_data);
          index++;
        end
        if (out_last != (cycle == {cycles}) || ready != (cycle == {cycles}))
          $fatal(1, "Unexpected latency at frame %0d cycle %0d", frame, cycle);
      end
      if (index != {outputs}) $fatal(1, "missing logits");
      {idle}
    end
    $display("PASS: {len(frames)} {config['mode']} frames, {len(expected)} bit-exact logits, {cycles} core cycles per frame");
    $finish;
  end
endmodule
""", encoding="utf-8")
    flags = ("--trace-vcd",) if trace_cycles is not None else ()
    print(simulate(build, "tiled_tb", (*flags, f"{core}.sv", tb)), end="")
