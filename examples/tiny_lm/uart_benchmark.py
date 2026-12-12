# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Measure stop-and-wait token throughput over a connected Tang Nano 20K."""

import argparse
import json
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--trajectory", type=Path, default=Path(__file__).with_name("trajectory.json"))
    args = parser.parse_args()
    import serial

    frames = json.loads(args.trajectory.read_text(encoding="utf-8"))
    if not frames:
        parser.error("trajectory is empty")
    with serial.Serial(args.port, 921600, timeout=2, write_timeout=2) as port:
        port.reset_input_buffer()
        start = perf_counter()
        for i, frame in enumerate(frames):
            if port.write(bytes([frame["token"]])) != 1:
                raise RuntimeError(f"Short write on token {i}")
            actual = port.read(1)
            expected = bytes([frame["predicted"]])
            if actual != expected:
                raise RuntimeError(f"Token {i} expected {expected.hex()} got {actual.hex() or 'timeout'}")
        elapsed = perf_counter() - start
    print(f"PASS {len(frames)} tokens at {len(frames)/elapsed:.1f} tokens/sec over physical UART")


if __name__ == "__main__":
    main()
