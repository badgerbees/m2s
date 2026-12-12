# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Replay a trained policy trajectory over an M2S board's UART."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
import struct
from time import perf_counter_ns


ROOT = Path(__file__).resolve().parents[1]
CORE_HZ = 135_000_000
REPLY = struct.Struct("<2s16sIH")


def pack_int4(values, count):
    if len(values) != count or any(type(v) is not int or not -8 <= v <= 7 for v in values):
        raise ValueError(f"Expected {count} signed int4 values")
    return bytes((lo & 15) | ((hi & 15) << 4) for lo, hi in zip(values[::2], values[1::2]))


def unpack_int4(packed):
    values = [n for byte in packed for n in (byte & 15, byte >> 4)]
    return [n - 16 if n >= 8 else n for n in values]


def read_frames(path):
    trajectory = json.loads(path.read_text(encoding="utf-8"))
    if not trajectory:
        raise ValueError("The trajectory is empty")
    return [(pack_int4(frame["input"], 64), pack_int4(frame["output"], 32))
            for frame in trajectory]


def benchmark(port, frames, expected_cycles):
    records = []
    prior = None
    for index, (request, golden) in enumerate(frames):
        start = perf_counter_ns()
        if port.write(request) != len(request):
            raise RuntimeError(f"Short write on frame {index}")
        reply = port.read(REPLY.size)
        elapsed = perf_counter_ns() - start
        if len(reply) != REPLY.size:
            raise RuntimeError(f"Frame {index} timed out after receiving {len(reply)} reply bytes")
        marker, output, timestamp, cycles = REPLY.unpack(reply)
        if marker != b"I1":
            raise RuntimeError(f"Frame {index} has an invalid response marker")
        if golden != output:
            expected, actual = unpack_int4(golden), unpack_int4(output)
            lane = next(i for i, (a, b) in enumerate(zip(expected, actual)) if a != b)
            raise RuntimeError(f"Frame {index}, logit {lane}: expected {expected[lane]}, got {actual[lane]}")
        if cycles != expected_cycles:
            raise RuntimeError(f"Frame {index}: expected {expected_cycles} core cycles, got {cycles}")
        spacing = None if prior is None else (timestamp - prior) & 0xffffffff
        if spacing == 0:
            raise RuntimeError(f"Frame {index} repeated the FPGA timestamp")
        records.append({"frame": index, "round_trip_ns": elapsed, "fpga_cycles": cycles,
                        "fpga_timestamp": timestamp, "fpga_spacing_cycles": spacing})
        prior = timestamp
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="board's USB-UART serial device")
    parser.add_argument("--baud", type=int, choices=(115200, 921600), default=921600)
    parser.add_argument("--vectors", type=Path, default=ROOT / "model/robotics/golden_trajectory.json")
    parser.add_argument("--expected-cycles", type=int, default=15)
    parser.add_argument("--timeout", type=float, default=2.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.timeout <= 0 or args.expected_cycles <= 0:
        parser.error("--timeout and --expected-cycles must be positive")
    import serial

    frames = read_frames(args.vectors)
    with serial.Serial(port=args.port, baudrate=args.baud, timeout=args.timeout,
                       write_timeout=args.timeout, rtscts=False, dsrdtr=False) as port:
        port.reset_input_buffer()
        records = benchmark(port, frames, args.expected_cycles)
    times = sorted(record["round_trip_ns"] for record in records)
    summary = {
        "port": args.port, "baud": args.baud, "frames": len(frames),
        "mismatches": 0, "core_cycles": args.expected_cycles,
        "core_latency_ns": args.expected_cycles * 1e9 / CORE_HZ,
        "round_trip_ns": {"min": times[0], "median": median(times),
                          "p95": times[math.ceil(0.95 * len(times)) - 1], "max": times[-1]},
    }
    if args.output:
        args.output.write_text(json.dumps({"summary": summary, "records": records}, indent=2) + "\n",
                               encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        raise SystemExit(str(exc)) from exc
