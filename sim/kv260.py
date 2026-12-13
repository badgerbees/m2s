# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Replay held-out completions through AXI4-Stream and check every logit."""

import argparse
from hashlib import sha256
import gzip
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from m2s.codegen_kv260 import MEMORIES, SOURCES, write_mem, LEGACY_SHARED_5M, SHARED_5M
from .tiled import simulate
from .toggles import count

MMIO_WRAPPER = Path(__file__).resolve().parents[1]/"hw/boards/kv260/m2s_kv260_axil.v"


def fingerprint(build):
    metadata = json.loads((build/"rtl.json").read_text(encoding="utf-8"))
    files = (*metadata.get("sources",SOURCES),*metadata.get("memories",MEMORIES),"rtl.json")
    if metadata.get("boot_image"):
        files = (*files,metadata["boot_image"])
    return {file:sha256((build/file).read_bytes()).hexdigest() for file in files}


def verify_kv260(build, trajectory, *, trace_window=0, trace_limit=0, capture_tokens=False, workers=1, mmio=False):
    metadata = json.loads((build/"rtl.json").read_text(encoding="utf-8"))
    shared = metadata.get("model_type") in (SHARED_5M, LEGACY_SHARED_5M)
    bpe = shared or metadata.get("model_type") == "kv260_bpe"
    vocab, token_bits, logit_bits = (2048,16,16) if bpe else (64,8,8)
    context_size = metadata["max_seq"]
    middle = 95 if shared else 256
    open_trajectory = gzip.open if trajectory.suffix == ".gz" else open
    with open_trajectory(trajectory,"rt",encoding="utf-8") as stream:
        golden = json.load(stream)
    trace = trace_window or trace_limit
    if mmio and (not shared or trace or capture_tokens):
        raise ValueError("MMIO replay needs the shared_5m model and plain parity mode")
    if workers < 1 or (trace and (capture_tokens or workers > 1)):
        raise ValueError("Use full replay for token capture or multiple workers")
    tasks = golden["tasks"][:1] if trace else [*golden["tasks"],golden["stress"]]
    if trace_limit:
        tasks = [{"prompt_length":min(trace_limit,tasks[0]["prompt_length"]),
                  "frames":tasks[0]["frames"][:trace_limit]}]
    if not tasks or len(tasks) >= 65536:
        raise ValueError("Expected held-out tasks and a cache-boundary task")
    tokens, logits, specs = [], [], []
    token_mask = (1<<token_bits)-1
    logit_mask = (1<<logit_bits)-1
    bound = 1<<(logit_bits-1)
    for task in tasks:
        prefix = task["prompt_length"]
        frames = task["frames"]
        if not 0 < prefix <= len(frames) <= context_size or len(tokens)+len(frames) >= 65536:
            raise ValueError("Invalid prompt or completion length")
        specs.append((len(tokens)<<32) | (prefix<<16) | len(frames))
        for index,frame in enumerate(frames):
            token, expected, output = (frame[key] for key in ("token","logits","next_token"))
            if (type(token) is not int or not 0 <= token < vocab or len(expected) != vocab
                    or any(type(v) is not int or not -bound <= v < bound for v in expected)
                    or output != max(range(vocab),key=expected.__getitem__)
                    or (index >= prefix and (tokens[-1]&token_mask) != token)):
                raise ValueError(f"Invalid token or logit data at frame {index}")
            tokens.append((token<<token_bits)|output)
            packed_logits = b"".join((v&logit_mask).to_bytes(logit_bits//8,"little") for v in expected)
            logits.append(int.from_bytes(packed_logits,"little"))
    write_mem(build/"stim_tokens.mem",tokens,2*token_bits)
    write_mem(build/"stim_logits.mem",logits,vocab*logit_bits)
    write_mem(build/"stim_tasks.mem",specs,48)
    bench = build/"kv260_tb.sv"
    template = Path(__file__).with_name("kv260_mmio_tb.sv" if mmio else "kv260_tb.sv")
    tb = (template.read_text(encoding="utf-8")
          .replace("@TASKS@",str(len(specs))).replace("@FRAMES@",str(len(tokens)))
          .replace("@WINDOW@",str(trace_window)).replace("@TRACE@",str(int(bool(trace))))
          .replace("@TOKEN_BITS@",str(token_bits)).replace("@LOGIT_BITS@",str(logit_bits))
          .replace("@VOCAB@",str(vocab)).replace("@DROP_LAST@",str(int(not bpe)))
          .replace("@CONTEXT@",str(context_size)).replace("@MIDDLE@",str(middle))
          .replace("@CAPTURE@",str(int(capture_tokens)))
          .replace("@BOOT@",str(metadata.get("boot_words",0)))
          .replace("@TRACE_FILE@","activity.saif" if shared else "activity.vcd"))
    bench.write_text(tb,encoding="utf-8")
    flags = (("--trace-saif" if shared else "--trace-vcd"),"--trace-depth","4" if bpe else "5") if trace else ()
    wide = shared and metadata["lanes"] == 2048
    if wide:
        flags += ("--output-groups","0","--output-split","6000")
    if mmio:
        flags += (MMIO_WRAPPER,)
    workers = min(workers,len(tasks))
    invocations = tuple((f"+first_task={len(tasks)*i//workers}",f"+end_task={len(tasks)*(i+1)//workers}")
                        for i in range(workers))
    with TemporaryDirectory(prefix="m2s-kv260-") as objects:
        stdout = simulate(build,"kv260_tb",(*flags,*metadata.get("sources",SOURCES),bench),
                          object_directory=Path(objects),jobs=2 if wide else 4,invocations=invocations)
    print(re.sub(r"^RTL_REPLY [^\n]*\n","",stdout,flags=re.MULTILINE),end="")
    matches = re.findall(r"^METRICS (\d+) (\d+) (\d+) (\d+) (\d+)$",stdout,re.MULTILINE)
    checked = re.findall(r"^PASS (\d+) AXI token replies and (\d+) bit-exact logits$",stdout,re.MULTILINE)
    if (len(matches) != workers or len(checked) != workers or
            tuple(map(sum,zip(*(map(int,row) for row in checked)))) != (len(tokens),len(tokens)*vocab)):
        raise RuntimeError("Missing KV260 simulation metrics")
    suite,decode,generated,worst,maximum = zip(*(map(int,row) for row in matches))
    stats = {
        "frames":len(tokens),"logits":len(tokens)*vocab,"prompts":len(golden["tasks"]),
        "completion_cycles":sum(decode),"completion_tokens":sum(generated),"suite_cycles":sum(suite),
        "max_completion_token_cycles":max(worst),"max_context_token_cycles":max(maximum),
        "trajectory_sha256":sha256(trajectory.read_bytes()).hexdigest(),"rtl":fingerprint(build),
    }
    if capture_tokens:
        replies = [[] for _ in golden["tasks"]]
        for task,token in re.findall(r"^RTL_REPLY (\d+) (\d+)$",stdout,re.MULTILINE):
            replies[int(task)].append(int(token))
        expected_replies = [[frame["next_token"] for frame in task["frames"][task["prompt_length"]-1:]]
                            for task in golden["tasks"]]
        if replies != expected_replies:
            raise RuntimeError("Captured RTL completion tokens differ from the reference")
        stats["reply_token_ids"] = replies
    if not trace and len(tasks[-1]["frames"]) == context_size:
        context = re.search(r"^CONTEXT_CYCLES (\d+) (\d+) (\d+) (\d+)$",stdout,re.MULTILINE)
        if not context:
            raise RuntimeError("Missing measured cycle counts for the full-context replay")
        total,first,middle_cycles,last = map(int,context.groups())
        if min(first,middle_cycles,last) <= 0 or not sum((first,middle_cycles,last)) <= total <= context_size*max(maximum):
            raise RuntimeError("Invalid measured cycle counts for the full-context replay")
        stats["context_cycles"] = {
            "tokens":context_size,"total":total,
            "at_positions":{"1":first,str(middle):middle_cycles,str(context_size):last},
        }
    if trace and shared:
        saif = (build/"activity.saif").read_text(encoding="ascii")
        start = re.search(r"^( *)\(INSTANCE dut\s*$",saif,re.MULTILINE)
        if not start:
            raise RuntimeError("Missing DUT activity in Verilator SAIF")
        closing = re.search(rf"^{start[1]}\)$",saif[start.end():],re.MULTILINE)
        duration = re.search(r"\(DURATION (\d+)\)",saif)
        if not closing or not duration:
            raise RuntimeError("Incomplete Verilator SAIF")
        events = re.findall(r"\(TC (\d+)\)",saif[start.end():start.end()+closing.start()])
        if not events:
            raise RuntimeError("Missing signal activity counters")
        stats.update(transitions=sum(map(int,events)),trace_duration=int(duration[1]),
                     trace_signals=len(events))
        filename = "activity.json"
    elif trace:
        transitions,duration,signals,stimulus = count(
            build/"activity.vcd",
            input_names=("clk","rst_n","s_axis_tdata","s_axis_tvalid","s_axis_tuser","m_axis_tready"),
            scope="dut")
        stats.update(transitions=transitions,trace_duration=duration,trace_signals=signals,stimulus=stimulus,
                     trace_window=trace_window)
        filename = "activity.json"
    else:
        filename = "verified_mmio.json" if mmio else "verified.json"
        if mmio:
            stats["mmio_wrapper_sha256"] = sha256(MMIO_WRAPPER.read_bytes()).hexdigest()
            stats["mmio_harness_sha256"] = sha256(template.read_bytes()).hexdigest()
    (build/filename).write_text(json.dumps(stats,indent=2)+"\n",encoding="utf-8")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build",type=Path)
    parser.add_argument("trajectory",type=Path)
    parser.add_argument("--trace-limit",type=int,default=0)
    parser.add_argument("--capture-tokens",action="store_true")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--mmio",action="store_true",help="Replay through the registered KV260 AXI4-Lite bridge")
    args = parser.parse_args()
    verify_kv260(args.build.resolve(),args.trajectory,trace_limit=args.trace_limit,
                 capture_tokens=args.capture_tokens,workers=args.workers,mmio=args.mmio)
