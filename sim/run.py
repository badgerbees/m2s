# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Build the Verilated core and replay the exported PyTorch vectors."""

import argparse
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def verify(build, trajectory, trace=False):
    rtl = json.loads((build / "rtl.json").read_text(encoding="utf-8"))
    vectors = json.loads(trajectory.read_text(encoding="utf-8"))
    inputs, outputs = rtl["input_channels"], rtl["output_channels"]
    latency = rtl["latency_cycles"]
    if not vectors:
        raise ValueError("Golden vectors are empty")
    with (build / "vectors.txt").open("w", encoding="utf-8") as stream:
        print(inputs, outputs, latency, rtl["initiation_interval"], len(vectors), file=stream)
        for i, vector in enumerate(vectors):
            x, y = vector["input"], vector["output"]
            if len(x) != inputs or len(y) != outputs:
                raise ValueError(f"Vector {i} has incorrect channel counts")
            if any(type(value) is not int or not -8 <= value <= 7 for value in x + y):
                raise ValueError(f"Vector {i} has a value outside int4")
            if rtl.get("binary_seven_inputs") and any(value not in (0,7) for value in x):
                raise ValueError(f"Vector {i} has an invalid binary feature value")
            print(*x, *y, file=stream)

    log = build / "verilator.log"
    print(f"Building Verilator testbench ({log})", flush=True)
    trace_flags = ["--trace-vcd"] if trace else []
    action_flags = []
    if "action_latency_cycles" in rtl:
        action_flags = ["-CFLAGS",f"-DM2S_ACTION_DELAY={rtl['action_latency_cycles']-latency}"]
    with log.open("w", encoding="utf-8") as stream:
        subprocess.run([
            "verilator", "--cc", "--exe", "--build", "-j", "4",
            *trace_flags, *action_flags,
            "--top-module", "m2s_core", "--Mdir", str(build / "sim"),
            str(build / "m2s_core.sv"), str(ROOT / "sim/testbench.cpp"),
        ], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
    trace_path = [build / "trajectory.vcd"] if trace else []
    subprocess.run([build / "sim/Vm2s_core", build / "vectors.txt", *trace_path],
                   cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", nargs="?", default="build")
    parser.add_argument("--vectors", type=Path, default=ROOT / "model/golden_vectors.json")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    verify(ROOT / args.build, ROOT / args.vectors, args.trace)


if __name__ == "__main__":
    main()
