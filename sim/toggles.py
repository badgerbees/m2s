# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Count known 0↔1 bit transitions once per VCD identifier."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


VALUE_BITS = str.maketrans("xz", "00")
KNOWN_BITS = str.maketrans("01xz", "1100")


def count(path, input_names=("clk", "rst", "in_valid", "in_data"), scope=None):
    widths = {}
    previous = {}
    inputs = {}
    input_hash = {}
    total = 0
    timestamp = 0
    scopes = []
    with path.open(encoding="ascii") as stream:
        for line in stream:
            line = line.strip()
            if line.startswith("$scope "):
                scopes.append(line.split()[2])
                continue
            if line.startswith("$upscope "):
                scopes.pop()
                continue
            if line.startswith("$var "):
                if scope is not None and scope not in scopes:
                    continue
                _, _, width, identifier, name, *_ = line.split()
                widths[identifier] = int(width)
                if name in input_names:
                    inputs.setdefault(identifier, name)
                    input_hash.setdefault(name, sha256())
                continue
            elif line.startswith("#"):
                timestamp = int(line[1:])
                continue
            elif line.startswith(("b", "B")):
                bits, identifier = line[1:].split()
            elif line and line[0] in "01xXzZ":
                bits, identifier = line[0], line[1:]
            else:
                continue
            if identifier not in widths:
                continue
            total += update(bits, identifier, widths, previous)
            if identifier in inputs:
                input_hash[inputs[identifier]].update(f"{timestamp}:{bits}\n".encode("ascii"))
    if not timestamp or set(input_hash) != set(input_names):
        raise ValueError(f"Missing timed signal data in {path}")
    signature = {name: value.hexdigest() for name, value in input_hash.items()}
    return total, timestamp, len(widths), signature


def update(bits, identifier, widths, previous):
    bits = bits.lower()
    width = widths[identifier]
    if "x" in bits or "z" in bits:
        bits = bits.rjust(width, bits[0] if bits[0] in "xz" else "0")
        value = int(bits.translate(VALUE_BITS), 2)
        known = int(bits.translate(KNOWN_BITS), 2)
    else:
        value = int(bits, 2)
        known = (1 << width) - 1
    old_value, old_known = previous.get(identifier, (0, 0))
    previous[identifier] = value, known
    return ((value ^ old_value) & old_known & known).bit_count()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ungated", type=Path)
    parser.add_argument("gated", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    off, duration, off_signals, off_inputs = count(args.ungated)
    on, gated_duration, on_signals, on_inputs = count(args.gated)
    if not off or duration != gated_duration or off_inputs != on_inputs:
        raise ValueError("VCD traces must cover identical stimulus over the same nonempty window")
    result = {
        "ungated_transitions": off, "gated_transitions": on,
        "reduction_percent": 100 * (off - on) / off,
        "ungated_vcd_identifiers": off_signals, "gated_vcd_identifiers": on_signals,
        "last_timestamp": duration,
    }
    payload = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
