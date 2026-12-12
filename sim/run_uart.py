# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Build and bit-bang the physical UART wrapper in Verilator."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "synth"))
from hil_serial_benchmark import read_frames
from bitstream import TOPS, build_dir, default_core, defines, hardware, source_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", choices=TOPS, default="dock")
    parser.add_argument("--core", type=Path)
    parser.add_argument("--vectors", type=Path)
    parser.add_argument("--baud", type=int, choices=(115200, 921600), default=921600)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--pwm", action="store_true")
    args = parser.parse_args()
    board = args.board
    top = TOPS[board]
    core = ROOT / args.core if args.core else default_core(board)
    trajectory = "golden_trajectory_tau1.json" if board == "nano20k" else "golden_trajectory.json"
    frames = read_frames(ROOT / (args.vectors or (Path("model/robotics") / trajectory)))
    count = args.limit if args.limit is not None else len(frames)
    if not 0 < count <= len(frames):
        parser.error("--limit must be within the trajectory length")
    meta = json.loads((core / "rtl.json").read_text())
    build = build_dir(board, "uart", args.baud, args.pwm)
    build.mkdir(parents=True, exist_ok=True)
    vectors = build / "frames.bin"
    vectors.write_bytes(b"".join(request + reply for request, reply in frames[:count]))
    macros = defines(board, args.pwm)
    flags = [f"-D{name}" for name in macros]
    if board == "nano20k":
        flags += ["-CFLAGS", "-DTANG_NANO_20K"]
        if "TANG_NANO_PROBES" in macros:
            flags += ["-CFLAGS", "-DTANG_NANO_PROBES"]
    with (build / "verilator.log").open("w") as log:
        subprocess.run([
            "verilator", "--cc", "--exe", "--build", "-j", "4", *flags,
            "--top-module", top, f"-GUART_BAUD={args.baud}",
            "--Mdir", str(build / "obj"), str(core / "m2s_core.sv"),
            *hardware(board), "sim/gowin_rpll_model.sv",
            str(ROOT / "sim/uart_testbench.cpp"),
        ], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    result = subprocess.run([build / "obj" / f"V{top}", vectors, str(args.baud),
                             str(meta["latency_cycles"]), str(count)], check=True,
                            text=True, stdout=subprocess.PIPE)
    (build / "result.txt").write_text(result.stdout)
    if count == 200:
        (build / "verified.json").write_text(json.dumps({
            "frames": count, "sources": source_hashes(core, board),
        }, indent=2) + "\n")
    print(result.stdout, end="")


if __name__ == "__main__":
    main()
