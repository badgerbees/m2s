# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Verify and route the Tiny LM's Tang Nano 20K UART image."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from sim.tiled import simulate
from .run import BOARD_ASSETS, ROOT, read_json, run


CORE_HZ = 81_000_000
BAUD = 921_600
TOP = "m2s_nano20k_tiled_top"
PART = "GW2AR-LV18QN88C8/I7"
FAMILY = "GW2A-18C"
BOARD_DIR = ROOT / BOARD_ASSETS / "tang_nano_20k"
SOURCES = (ROOT / "hw/uart.sv", BOARD_DIR / f"{TOP}.sv")
PINS = BOARD_DIR / "tang_nano_20k.cst"
TIMING = BOARD_DIR / "tang_nano_20k_tiled.sdc"


def design_hashes(build, mode):
    config = read_json(build / "rtl.json")
    defaults = ("weights1.mem", "weights2.mem", "row_counts.mem") if mode == "hybrid" else ("weights.mem",)
    memories = config.get("memory_files", defaults)
    files = (build / f"m2s_{mode}_core.sv", *(build / m for m in memories), *SOURCES, PINS, TIMING)
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in files}


def uart(build, trajectory, config):
    mode = config["mode"]
    frames = read_json(trajectory)
    if not frames or any(not 0 <= f[k] < 32 for f in frames for k in ("token", "predicted")):
        raise ValueError("Expected a nonempty trajectory using the 32-character vocabulary")
    (build / "uart_frames.mem").write_text(
        "".join(f"{f['token']:02x}{f['predicted']:02x}\n" for f in frames), encoding="ascii")
    flags = ("-DM2S_HYBRID",) if mode == "hybrid" else ()
    result = simulate(build, "tiled_uart_tb", (*flags,
        "-DM2S_TILED_PLL", f"-GFRAMES={len(frames)}", f"-GTIMEOUT={config['latency_cycles'] + 3000}",
        f"m2s_{mode}_core.sv", *SOURCES, ROOT / "sim/gowin_rpll_model.sv", ROOT / "sim/tiled_uart_tb.sv",
    ))
    print(result, end="")
    cycles = int(re.search(r"^UART_CYCLES (\d+)$", result, re.MULTILINE).group(1))
    summary = {"frames": len(frames), "cycles": cycles, "tokens_per_second_simulated": len(frames) * CORE_HZ / cycles,
               "comparison_trajectory_sha256": sha256(trajectory.read_bytes()).hexdigest(),
               "sources": design_hashes(build, mode)}
    (build / "uart.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def route(build, seed, mode):
    flags = "-D M2S_HYBRID " if mode == "hybrid" else ""
    command = f'read_verilog -lib +/gowin/cells_sim.v; read_verilog -sv {flags}m2s_{mode}_core.sv '
    command += " ".join(f'"{p.as_posix()}"' for p in SOURCES)
    command += f"; synth_gowin -family gw2a -top {TOP} -nodsp -nolutram -json mapped.json; check -assert"
    run(["yosys", "-p", command], build / "yosys.log", cwd=build)
    cells = read_json(build / "mapped.json")["modules"][TOP]["cells"].values()
    initialized = sum(any("1" in value for name, value in cell["parameters"].items() if name.startswith("INIT_RAM"))
                      for cell in cells if cell["type"].startswith(("SP", "pROM")))
    if not initialized:
        raise RuntimeError("Yosys did not map any initialized weight BSRAM blocks")
    run(["nextpnr-himbaechel", "--device", PART, "--vopt", f"family={FAMILY}",
         "--vopt", f"cst={PINS}", "--sdc", str(TIMING), "--seed", str(seed), "--freq", str(CORE_HZ / 1e6),
         "--timing-allow-fail", "--json", "mapped.json", "--write", "routed.json", "--report", "nextpnr_report.json"],
        build / "nextpnr.log", cwd=build)
    results = read_json(build / "nextpnr_report.json")
    timing, = results["fmax"].values()
    if abs(timing["constraint"] - CORE_HZ / 1e6) > 0.01:
        raise RuntimeError("The routed clock constraint did not match the demo's PLL clock")
    util = results["utilization"]
    summary = {"device": PART, "seed": seed, "core_hz": CORE_HZ,
               "fmax_mhz": timing["achieved"], "lut4": util["LUT4"]["used"] + util["ALU"]["used"],
               "lut4_total": util["LUT4"]["available"], "bsram": util["BSRAM"]["used"],
               "bsram_total": util["BSRAM"]["available"], "initialized_weight_bsram": initialized,
               "sources": design_hashes(build, mode)}
    (build / "route.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def pack(build, output, config):
    routed = read_json(build / "route.json")
    verified = read_json(build / "uart.json")
    if routed["sources"] != design_hashes(build, config["mode"]) or routed["sources"] != verified["sources"]:
        raise RuntimeError("Route and verify the same design before packing")
    if routed["fmax_mhz"] <= CORE_HZ / 1e6:
        raise RuntimeError("This design did not meet the programmed PLL clock")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.fs")
    run(["gowin_pack", "-d", FAMILY, "-o", str(temporary), "routed.json"], build / "gowin_pack.log", cwd=build)
    temporary.replace(output)
    stats = {**config, **routed, "baud": BAUD, "verified_uart_tokens": verified["frames"],
             "uart_tokens_per_second_simulated": verified["tokens_per_second_simulated"],
             "comparison_trajectory_sha256": verified["comparison_trajectory_sha256"],
             "bitstream_sha256": sha256(output.read_bytes()).hexdigest()}
    output.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    fmax = stats["fmax_mhz"]
    lut, total = stats["lut4"], stats["lut4_total"]
    ram, ram_total = stats["bsram"], stats["bsram_total"]
    report = (
        "# M2S Tiny LM on Tang Nano 20K\n\n"
        "| Metric | Result |\n|---|---:|\n"
        f"| Ternary weights | {stats['weight_count']:,} |\n"
        f"| Routed BSRAM blocks | {ram} / {ram_total} ({100*ram/ram_total:.2f}%) |\n"
        f"| Initialized weight BSRAM blocks | {stats['initialized_weight_bsram']} |\n"
        f"| Routed LUT4 sites | {lut:,} / {total:,} ({100*lut/total:.2f}%) |\n"
        f"| Routed Fmax | {fmax:.2f} MHz |\n"
        f"| Configured core clock | {CORE_HZ/1e6:g} MHz |\n"
        f"| Core cycles per token | {stats['latency_cycles']:,} |\n"
        f"| Exact UART token replies | {verified['frames']} |\n"
        f"| Simulated UART at {BAUD:,} baud | {stats['uart_tokens_per_second_simulated']:,.1f} tokens/sec |\n\n"
        "UART performance uses a clocked Verilator replay and includes both 8N1 wire frames and inference. "
        "Physical USB bridge and host scheduling time require a hardware run.\n"
    )
    (output.parent / "benchmark.md").write_text(report, encoding="utf-8")
    print(report)


def main():
    demo = ROOT / "examples/tiny_lm"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="?", choices=("all", "uart", "route", "pack"), default="all")
    parser.add_argument("--build", type=Path, default=ROOT / "build/tiny_lm/core")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trajectory", type=Path, default=demo / "trajectory.json")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    build = args.build.resolve()
    config = read_json(build / "rtl.json")
    mode = config["mode"]
    if mode not in ("tiled", "hybrid"):
        parser.error("the Tiny LM UART wrapper needs a tiled or hybrid core")
    default_output = "build/hybrid_lm" if mode == "hybrid" else "build/tiny_lm"
    output = args.output or ROOT / default_output / "m2s_nano20k.fs"
    shape = tuple(config[key] for key in ("input_channels", "hidden_channels", "output_channels", "lanes"))
    if shape != (320, 512, 32, 32):
        parser.error("the Tiny LM UART wrapper expects 320 -> 512 -> 32 with 32 lanes")
    if args.phase in ("uart", "all"):
        uart(build, args.trajectory.resolve(), config)
    if args.phase in ("route", "all"):
        route(build, args.seed, mode)
    if args.phase in ("pack", "all"):
        pack(build, output.resolve(), config)


if __name__ == "__main__":
    main()
