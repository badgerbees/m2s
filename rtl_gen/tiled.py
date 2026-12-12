# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Pack two ternary layers into BRAM words and specialize the tiled core."""

import json
from pathlib import Path

from .gen_baseline import load_weights


def bsram_blocks(words, bits):
    # Each Gowin block holds 16,384 data bits plus the parity-bit capacity.
    port_width = min(32, bits)
    depth = 16384 // port_width
    return ((words + depth - 1) // depth) * (bits // port_width)


def compile_tiled(weights, output, lanes, accumulator_bits):
    if lanes not in (4, 8, 16, 32, 64) or accumulator_bits not in (16, 24):
        raise ValueError("Use 4, 8, 16, 32 or 64 lanes and a 16- or 24-bit accumulator")
    layers, shifts = load_weights(weights)
    options = json.loads(weights.read_text(encoding="utf-8"))
    inputs, hidden, outputs = len(layers[0][0]), len(layers[0]), len(layers[1])
    rms = options.get("rms_norm", False)
    output_bits = options.get("output_bits", 4)
    if type(rms) is not bool or type(output_bits) is not int or output_bits not in (4, 8):
        raise ValueError("Expected boolean rms_norm and output_bits of 4 or 8")
    if max(8 * inputs, 15 * hidden) >= 1 << (accumulator_bits - 1):
        raise ValueError("Dot product can overflow the selected accumulator width")

    input_tiles, hidden_tiles = ((width + lanes - 1) // lanes for width in (inputs, hidden))
    encode = {0: 0, 1: 1, -1: 2}
    words = [sum(encode[w] << (2 * i) for i, w in enumerate(row[start:start + lanes]))
             for layer in layers for row in layer for start in range(0, len(row), lanes)]
    weight_blocks = bsram_blocks(len(words), 2 * lanes)
    activation_blocks = 2 * bsram_blocks(max(input_tiles, hidden_tiles), 4 * lanes)
    if weight_blocks + activation_blocks > 46:
        raise ValueError("Packed weights and activation tiles exceed the Nano 20K BRAM budget")

    output.mkdir(parents=True, exist_ok=True)
    (output / "weights.mem").write_text(
        "".join(f"{word:0{lanes // 2}x}\n" for word in words), encoding="ascii")
    rtl = Path(__file__).with_name("tiled_core.sv.in").read_text(encoding="utf-8")
    for name, value in {"INPUTS": inputs, "HIDDEN": hidden, "OUTPUTS": outputs,
                        "LANES": lanes, "ACC_BITS": accumulator_bits, "WORDS": len(words),
                        "SHIFT1": shifts[0], "SHIFT2": shifts[1], "RMS": int(rms),
                        "OUTPUT_BITS": output_bits}.items():
        rtl = rtl.replace(f"@{name}@", str(value))
    (output / "m2s_tiled_core.sv").write_text(rtl, encoding="utf-8")
    row_overhead = lanes.bit_length() - 1 + 3
    metadata = {
        "mode": "tiled", "target": "tangnano20k", "input_channels": inputs,
        "hidden_channels": hidden, "output_channels": outputs, "output_bits": output_bits,
        "lanes": lanes, "accumulator_bits": accumulator_bits, "rms_norm": rms,
        "weight_count": inputs * hidden + hidden * outputs, "weight_words": len(words),
        "input_tiles": input_tiles, "weight_init": "weights.mem", "clock_enable": True,
        "latency_cycles": hidden * (input_tiles + row_overhead) + 1 + outputs * (hidden_tiles + row_overhead),
    }
    (output / "rtl.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata
