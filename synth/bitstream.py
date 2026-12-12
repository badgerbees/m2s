# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Route a Tang 20K board design and pack a verified .fs image."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

from run import BOARD_ASSETS, ROOT, read_json, run


TOPS = {"dock": "m2s_primer20k_top", "nano20k": "m2s_nano20k_top"}
PARTS = {"dock": "GW2A-LV18PG256C8/I7", "nano20k": "GW2AR-LV18QN88C8/I7"}
CONSTRAINTS = {"dock": "tang_primer_20k", "nano20k": "tang_nano_20k"}
IMAGES = {"dock": "build/m2s_primer20k.fs", "nano20k": "build/m2s_nano20k.fs"}
CHIP = "GW2A-18C"
CORE_MHZ = 135.0
HARDWARE = (
    "hw/uart.sv",
    (BOARD_ASSETS / "tang_primer_20k/m2s_primer20k_top.sv").as_posix(),
)


def hardware(board):
    return HARDWARE if board == "dock" else (
        *HARDWARE, (BOARD_ASSETS / "tang_nano_20k/m2s_nano20k_top.sv").as_posix())


def defines(board, pwm):
    if not pwm:
        return ()
    return ("TANG_PWM", "TANG_NANO_PROBES") if board == "nano20k" else ("TANG_PWM",)


def default_core(board):
    return ROOT / ("build/hw/ce/tau1" if board == "nano20k" else "build/hw/ce/tau0")


def build_dir(board, phase, baud, pwm):
    root = ROOT / "build/hw"
    if board == "nano20k":
        root /= board
    return root / f"{phase}-{baud}{'-pwm' if pwm else ''}"


def source_hashes(core, board="dock"):
    # Keep the keys used in existing verification and routing manifests.
    sources = [("core", core / "m2s_core.sv")]
    sources.extend((f"hw/{Path(file).name}", ROOT / file) for file in hardware(board))
    return {name: sha256(path.read_bytes()).hexdigest() for name, path in sources}


def route(core, build, baud, pwm, seed, reuse_netlist=False, board="dock"):
    top = TOPS[board]
    stem = CONSTRAINTS[board]
    assets = BOARD_ASSETS / stem
    net = build / "mapped.json"
    routed = build / "routed.json"
    report = build / "nextpnr_report.json"
    pins = (assets / f"{stem}.cst").as_posix()
    flags = " ".join(f"-D {name}" for name in defines(board, pwm))
    if pwm:
        combined = build / "pins.cst"
        combined.write_text((ROOT / pins).read_text() +
                            (ROOT / assets / f"{stem}_pwm.cst").read_text())
        pins = str(combined)
    command = (
        "read_verilog -lib +/gowin/cells_sim.v; "
        f'read_verilog -sv {flags} "{core / "m2s_core.sv"}" {" ".join(hardware(board))}; '
        f'chparam -set UART_BAUD {baud} {top}; '
        f"hierarchy -check -top {top}; proc; flatten; opt_expr; opt_share; "
        "opt_clean; techmap -dont_map $add -dont_map $sub -dont_map $alu -dont_map $macc; "
        "opt; abc -lut 4; opt_clean; "
        f"synth_gowin -top {top} -family gw2a -nodsp -nobram -nolutram "
        f'-noalu -nowidelut -json "{net}"; check -assert'
    )
    if reuse_netlist:
        prior = read_json(build / "summary.json")
        if (prior["sources"] != source_hashes(core, board) or
                prior["uart_baud"] != baud or prior["pmod_pwm"] != pwm):
            raise RuntimeError("The cached netlist uses different sources or options")
    else:
        run(["yosys", "-p", command], build / "yosys.log")
    routing_flags = ["--vopt", "sspi_as_gpio"] if board == "dock" else []
    run(["nextpnr-himbaechel", "--device", PARTS[board], "--vopt", f"family={CHIP}",
         "--vopt", f"cst={pins}", *routing_flags,
         "--seed", str(seed), "--freq", str(CORE_MHZ), "--sdc", (assets / f"{stem}.sdc").as_posix(),
         "--timing-allow-fail", "--json", str(net), "--write", str(routed),
         "--report", str(report)], build / "nextpnr.log")
    results = read_json(report)
    clock_name, timing = next(iter(results["fmax"].items()))
    if len(results["fmax"]) != 1 or not math.isclose(timing["constraint"], CORE_MHZ, abs_tol=0.01):
        raise RuntimeError("Expected one constrained 135 MHz core clock")
    event = f"posedge {clock_name}"
    delays = [sum(segment["delay"] for segment in path["path"]) for path in results["critical_paths"]
              if path["from"] == path["to"] == event]
    if not delays:
        raise RuntimeError("Missing routed core timing path")
    capacity = results["utilization"]
    module = read_json(net)["modules"][top]
    ff = Counter(cell["type"] for cell in module["cells"].values())
    flop_ce = {kind: n for kind, n in ff.items() if kind.startswith("DFF") and kind.endswith("E")}
    rtl = read_json(core / "rtl.json")
    summary = {
        "board": board, "part": PARTS[board], "chip": CHIP,
        "clock_mhz": CORE_MHZ, "uart_baud": baud, "pmod_pwm": pwm,
        "tau": rtl["tau"], "core_latency_cycles": rtl["latency_cycles"],
        "seed": seed, "fmax_mhz": timing["achieved"],
        "critical_path_ns": max(delays),
        "setup_slack_ns": 1000 / CORE_MHZ - max(delays),
        "lut4_sites": capacity["LUT4"]["used"] + capacity["ALU"]["used"],
        "lut4_available": capacity["LUT4"]["available"],
        "flip_flops": capacity["DFF"]["used"],
        "clock_enable_cells": flop_ce,
        "sources": source_hashes(core, board),
    }
    summary["lut4_utilization_percent"] = 100 * summary["lut4_sites"] / summary["lut4_available"]
    (build / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Routed LUT4 sites {summary['lut4_sites']:,}/{summary['lut4_available']:,} "
          f"({summary['lut4_utilization_percent']:.2f}%)")
    print(f"Fmax {summary['fmax_mhz']:.2f} MHz, "
          f"setup slack {summary['setup_slack_ns']:+.3f} ns at {CORE_MHZ:g} MHz")
    print(f"Mapped CE flip-flops {sum(flop_ce.values()):,}")


def pack(core, build, baud, pwm, output, board="dock"):
    summary = read_json(build / "summary.json")
    verification = build_dir(board, "uart", baud, pwm) / "verified.json"
    checked = read_json(verification)
    current = source_hashes(core, board)
    if summary["sources"] != current or checked["sources"] != current or checked["frames"] != 200:
        raise RuntimeError("The routed sources need a matching 200-frame UART verification")
    if summary.get("chip") != CHIP or summary["part"] != PARTS[board]:
        raise RuntimeError(f"The routed design must use {PARTS[board]} and the {CHIP} chip database")
    if summary["setup_slack_ns"] <= 0 or summary["fmax_mhz"] <= CORE_MHZ:
        raise RuntimeError("The routed design missed the 135 MHz setup target")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.fs")
    pack_flags = ["--sspi_as_gpio"] if board == "dock" else []
    run(["gowin_pack", "-d", CHIP, *pack_flags, "-o", str(temporary),
         str(build / "routed.json")], build / "gowin_pack.log")
    if not temporary.stat().st_size:
        raise RuntimeError("gowin_pack returned an empty image")
    temporary.replace(output)
    summary["uart_verified_frames"] = checked["frames"]
    summary["sha256"] = sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    display = output.relative_to(ROOT) if output.is_relative_to(ROOT) else output
    print(f"Packed {display} ({output.stat().st_size:,} bytes)")
    if board == "nano20k":
        print(f'openFPGALoader -b tangnano20k "{display}"')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("route", "pack", "all"), default="all", nargs="?")
    parser.add_argument("--board", choices=TOPS, default="dock")
    parser.add_argument("--core", type=Path)
    parser.add_argument("--baud", type=int, choices=(115200, 921600), default=921600)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--reuse-netlist", action="store_true")
    parser.add_argument("--pwm", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    core = ROOT / args.core if args.core else default_core(args.board)
    output = ROOT / (args.output or IMAGES[args.board])
    build = build_dir(args.board, "route", args.baud, args.pwm)
    build.mkdir(parents=True, exist_ok=True)
    meta = read_json(core / "rtl.json")
    if args.board == "nano20k" and (meta["tau"] != 1 or not meta["clock_enable"]):
        parser.error("The Nano 20K image uses the tau=1 clock-enable core")
    if args.phase in ("route", "all"):
        default_seed = 2 if args.board == "nano20k" and not args.pwm else 1
        seed = args.seed if args.seed is not None else default_seed
        route(core, build, args.baud, args.pwm, seed, args.reuse_netlist, args.board)
    if args.phase in ("pack", "all"):
        pack(core, build, args.baud, args.pwm, output, args.board)


if __name__ == "__main__":
    main()
