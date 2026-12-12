# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Route verified Tiny Transformer designs and report cache and core metrics."""

import argparse
from hashlib import sha256
import json

from sim.transformer import model_hashes
from .tiled_board import BOARD_DIR, CORE_HZ, FAMILY, PART, PINS, TIMING
from .run import BUILD, ROOT, read_json, run


TOP = "m2s_nano20k_transformer_top"
OUT = BUILD/"tiny_transformer"
DEMO = ROOT/"examples/tiny_transformer"


def route(mode):
    build = OUT/mode
    meta = read_json(build/"rtl.json")
    checks = read_json(build/"verified.json")
    digest = sha256((DEMO/"trajectory.json").read_bytes()).hexdigest()
    if (meta["mode"] != mode or checks["model_sources"] != model_hashes(build) or
            checks["trajectory_sha256"] != digest or checks["tokens"] != 128):
        raise ValueError("Verify the compiled Transformer and frozen 128-token trajectory before routing")
    command = 'read_verilog -lib +/gowin/cells_sim.v; read_verilog -sv m2s_kv_cache.sv m2s_transformer_core.sv '
    command += f'"{(ROOT/"hw/uart.sv").as_posix()}" "{(BOARD_DIR/f"{TOP}.sv").as_posix()}"; '
    command += f'synth_gowin -family gw2a -top {TOP} -nodsp -nolutram -json mapped.json; check -assert'
    run(["yosys","-p",command],build/"yosys.log",cwd=build)
    cells = read_json(build/"mapped.json")["modules"][TOP]["cells"]
    cache = {bank: sum(f"cache.{bank}." in name and cell["type"].startswith(("SP","SDP","DP"))
                       for name,cell in cells.items()) for bank in ("keys","values")}
    if not all(cache.values()):
        raise RuntimeError(f"The keys and values must both map to BSRAM. Mapped blocks {cache}")
    run(["nextpnr-himbaechel","--device",PART,"--vopt",f"family={FAMILY}","--vopt",f"cst={PINS}",
         "--sdc",str(TIMING),"--freq",str(CORE_HZ/1e6),"--seed","1","--json","mapped.json",
         "--write","routed.json","--report","nextpnr_report.json","--timing-allow-fail"],build/"nextpnr.log",cwd=build)
    result = read_json(build/"nextpnr_report.json")
    timing, = result["fmax"].values()
    if abs(timing["constraint"]-CORE_HZ/1e6) > 0.01 or timing["achieved"] <= CORE_HZ/1e6:
        raise RuntimeError(f"{mode} Transformer did not close timing at {CORE_HZ/1e6:g} MHz")
    util = result["utilization"]
    if util["BSRAM"]["used"] > 44:
        raise RuntimeError("Transformer exceeded the 44-block BSRAM budget")
    temporary = build/"m2s_nano20k.tmp.fs"
    run(["gowin_pack","-d",FAMILY,"-o",temporary.name,"routed.json"],build/"gowin_pack.log",cwd=build)
    artifact = build/"m2s_nano20k.fs"
    temporary.replace(artifact)
    summary = {**meta,**checks,"core_hz":CORE_HZ,"part":PART,"fmax_mhz":timing["achieved"],
               "lut4":util["LUT4"]["used"]+util["ALU"]["used"],"lut4_total":util["LUT4"]["available"],
               "bsram":util["BSRAM"]["used"],"available_bsram":util["BSRAM"]["available"],
               "kv_bsram":sum(cache.values()),"bitstream_sha256":sha256(artifact.read_bytes()).hexdigest()}
    artifact.with_suffix(".json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")


def report():
    entries = [read_json(OUT/mode/"m2s_nano20k.json") for mode in ("tiled","hybrid")]
    fields = (
        ("Ternary projection weights",lambda m:f"{m['weight_count']:,}"),
        ("Logical projection ROM bits",lambda m:f"{m['weight_rom_bits']:,}"),
        ("BSRAM blocks",lambda m:f"{m['bsram']} / {m['available_bsram']}"),
        ("KV cache BSRAM blocks",lambda m:str(m["kv_bsram"])),
        ("LUT4 sites",lambda m:f"{m['lut4']:,} ({100*m['lut4']/m['lut4_total']:.2f}%)"),
        ("Post-route Fmax",lambda m:f"{m['fmax_mhz']:.2f} MHz"),
        ("Core clock",lambda m:f"{m['core_hz']/1e6:g} MHz"),
        ("First to last token cycles",lambda m:f"{m['first_cycles']:,}–{m['last_cycles']:,}"),
        ("Mean core throughput",lambda m:f"{m['core_hz']*m['tokens']/m['cycles_total']:,.1f} tok/s"),
        ("Verified logits",lambda m:f"{m['logits']:,}"),
        ("Verified greedy tokens after prompt",lambda m:str(m["generated_tokens"])),
    )
    rows = ["| Metric | Tiled | Hybrid |","|---|---:|---:|"]
    rows.extend(f"| {label} | " + " | ".join(fmt(m) for m in entries) + " |" for label,fmt in fields)
    text = ("# Tiny causal Transformer on Tang Nano 20K\n\n" + "\n".join(rows) + "\n\n"
            "The cache holds 128 int8 key/value pairs. The Verilator test fills the cache, feeds back "
            "the hardware argmax after the prompt, and checks a fresh token after reset. Core throughput "
            "uses the fixed board clock and the measured 128-token simulation cycle count.\n")
    (OUT/"benchmark.md").write_text(text,encoding="utf-8")
    print(text,end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("tiled","hybrid","report"))
    args = parser.parse_args()
    if args.phase == "report":
        report()
    else:
        route(args.phase)


if __name__ == "__main__":
    main()
