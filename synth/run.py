# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Map and route the inference core on ECP5 or the Tang Primer 20K."""

import argparse
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
BOARD_ASSETS = Path("hw/boards")
TANG_LUT4S = 20_736
TARGETS = {
    "ecp5": "ECP5-85F",
    "gowin": "Gowin GW2A-18",
}


def run(command, log, cwd=ROOT):
    display = log.relative_to(ROOT) if log.is_relative_to(ROOT) else log
    print(f"Running {command[0]} ({display})", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        subprocess.run(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, check=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def output_dir(target, variant):
    if target == "ecp5" and variant == "baseline":
        return BUILD
    return BUILD / "comparison" / target / variant


def summarize(report, rtl, target, routed):
    util = report["utilization"]
    lut, ff = ("LUT4", "DFF") if target == "gowin" else ("TRELLIS_COMB", "TRELLIS_FF")
    if target == "gowin" and util[lut]["available"] != TANG_LUT4S:
        raise ValueError("nextpnr reported an unexpected Tang Primer LUT4 capacity")
    lut_used = util[lut]["used"]
    # Gowin's pack-only report includes the LUT blockers reserved for ALUs.
    # The router removes those placeholders before reporting final utilization.
    if target == "gowin" and routed:
        lut_used += util["ALU"]["used"]
    fmax = None
    path_ns = None
    delays = [
        sum(segment["delay"] for segment in path["path"])
        for path in report["critical_paths"]
        if path["from"] == path["to"] and path["from"].startswith("posedge ")
    ]
    if routed:
        if len(report["fmax"]) != 1 or not delays:
            raise ValueError("Expected timing for one synchronous clock")
        fmax = next(iter(report["fmax"].values()))["achieved"]
        if fmax <= 0:
            raise ValueError("nextpnr did not report valid synchronous core timing")
        path_ns = max(delays)
    return {
        "status": "routed" if routed else "over_capacity",
        "lut4_sites": lut_used,
        "lut4_available": TANG_LUT4S if target == "gowin" else util[lut]["available"],
        "native_lut6_sites": 0,
        "flip_flops": util[ff]["used"],
        "bsram_blocks": util.get("BSRAM" if target == "gowin" else "DP16KD", {}).get("used", 0),
        "critical_path_ns": path_ns,
        "fmax_mhz": fmax,
        "latency_cycles": rtl["latency_cycles"],
        "latency_ns": rtl["latency_cycles"] * 1000 / fmax if routed else None,
        "initiation_interval": rtl["initiation_interval"],
        "peak_inferences_per_sec": round(fmax * 1_000_000 / rtl["initiation_interval"])
        if routed else None,
    }


def build_target(target, variant, source, seed, route_packed=False, results=None, frequency=100):
    build = results or output_dir(target, variant)
    build.mkdir(parents=True, exist_ok=True)
    rtl = read_json(source / "rtl.json")
    netlist = build / ("net_gowin.json" if target == "gowin" else "ecp5.json")
    rtl_path = os.path.relpath(source / "m2s_core.sv", ROOT)
    if target == "ecp5" and variant == "baseline" and rtl_path == "build/m2s_core.sv":
        sv = f"read_verilog -sv {rtl_path}"
    else:
        sv = f'read_verilog -sv "{source / "m2s_core.sv"}"'
    common = f'-nodsp -nobram -nolutram -json "{netlist}"'
    router = ["--seed", str(seed), "--freq", str(frequency), "--timing-allow-fail",
              "--json", str(netlist)]
    if target == "gowin":
        board = BOARD_ASSETS / "tang_primer_20k"
        pins = (board / "tang_primer_20k_bench.cst").as_posix()
        sv += f' "{(board / "gowin_bench.sv").as_posix()}"'
        sv += (f'; chparam -set INPUT_BITS {4 * rtl["input_channels"]} '
               f'-set OUTPUT_BITS {4 * rtl["output_channels"]} gowin_bench')
        top = "gowin_bench"
        synthesis = f"synth_gowin -top {top} -family gw2a {common}"
        if variant == "opt" and rtl["initiation_interval"] == 2:
            synthesis += " -noalu -nowidelut"
        router = ["nextpnr-himbaechel", "--device", "GW2A-LV18PG256C8/I7",
                  "--vopt", "family=GW2A-18", "--vopt", f"cst={pins}", *router]
    else:
        top = "m2s_core"
        synthesis = f"synth_ecp5 -top {top} {common}"
        router = ["nextpnr-ecp5", "--85k", "--package", "CABGA381", "--speed", "6",
                  "--out-of-context", *router]
    if variant == "opt":
        # Preserve word-level adders for each vendor's native carry-chain mapper.
        sv += (f"; hierarchy -check -top {top}; proc; flatten; opt_expr; opt_share; opt_clean; "
               "techmap -dont_map $add -dont_map $sub -dont_map $alu -dont_map $macc; "
               "opt; abc -lut 4; opt_clean")
    if not route_packed:
        run(["yosys", "-p", f"{sv}; {synthesis}; check -assert"], build / "yosys.log")

    routed = True
    if target == "gowin":
        packed = build / "packed_report.json"
        run([*router, "--pack-only", "--report", str(packed)], build / "pack.log")
        report = read_json(packed)
        metrics = summarize(report, rtl, target, routed=False)
        routed = metrics["lut4_sites"] <= TANG_LUT4S
        routed &= metrics["flip_flops"] <= report["utilization"]["DFF"]["available"]
    if routed:
        report_path = build / "nextpnr_report.json"
        net = build / ("ecp5_routed.json" if target == "ecp5" else "routed.json")
        run([*router, "--write", str(net), "--report", str(report_path)], build / "nextpnr.log")
        metrics = summarize(read_json(report_path), rtl, target, routed=True)
    (build / "summary.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print_table([(f"{TARGETS[target]} {variant}", metrics)])


def comparison_table(entries):
    rows = [
        ("Status", "status", lambda v: v.replace("_", " ")),
        ("LUT4 sites", "lut4_sites", lambda v: f"{v:,}"),
        ("Flip-flops", "flip_flops", lambda v: f"{v:,}"),
        ("Block RAMs", "bsram_blocks", str),
        ("Critical path (ns)", "critical_path_ns", lambda v: f"{v:.3f}"),
        ("Fmax (MHz)", "fmax_mhz", lambda v: f"{v:.2f}"),
        ("Latency (cycles)", "latency_cycles", str),
        ("Latency (ns)", "latency_ns", lambda v: f"{v:.2f}"),
        ("Initiation interval", "initiation_interval", str),
        ("Peak inferences/sec", "peak_inferences_per_sec", lambda v: f"{v:,}"),
    ]
    if any("jitter_ns" in stats for _, stats in entries):
        rows.insert(-2, ("Latency jitter (ns)", "jitter_ns", lambda v: f"{v:.2f}"))
    if any("toggle_reduction" in stats for _, stats in entries):
        rows.append(("VCD bit-toggle reduction", "toggle_reduction", lambda v: f"{v:.4f}%"))
    lines = [
        "| Metric | " + " | ".join(name for name, _ in entries) + " |",
        "|---|" + "---:|" * len(entries),
    ]
    cells = [
        f"{100 * stats['lut4_sites'] / TANG_LUT4S:.1f}%" if "Gowin" in name else "—"
        for name, stats in entries
    ]
    for label, key, format_value in rows:
        values = [format_value(stats[key]) if stats.get(key) is not None else "—"
                  for _, stats in entries]
        lines.append(f"| {label} | " + " | ".join(values) + " |")
        if key == "lut4_sites":
            lines.append("| Tang Primer LUT utilization | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def print_table(entries):
    print("\n" + comparison_table(entries))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=TARGETS, default="ecp5")
    parser.add_argument("--variant", choices=("baseline", "opt"), default="baseline")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--freq", type=float, default=100)
    parser.add_argument("--route-existing", action="store_true")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.compare:
        entries = []
        for target, label in TARGETS.items():
            for variant, heading in (("baseline", "Baseline"), ("opt", "Optimized")):
                metrics = read_json(output_dir(target, variant) / "summary.json")
                if "status" not in metrics:
                    metrics.update(status="routed",
                                   latency_ns=metrics["latency_cycles"] * 1000 / metrics["fmax_mhz"])
                entries.append((f"{label} {heading}", metrics))
        print_table(entries)
    else:
        source = args.source or (BUILD / "opt" if args.variant == "opt" else BUILD)
        results = ROOT / args.results if args.results else None
        build_target(args.target, args.variant, source.resolve(), args.seed, args.route_existing,
                     results, args.freq)


if __name__ == "__main__":
    main()
