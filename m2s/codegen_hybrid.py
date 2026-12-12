# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Compile bank-sparse ternary packets for the hybrid Tang Nano 20K core."""

from collections import Counter
import json
from pathlib import Path

from rtl_gen.gen_baseline import load_weights


ZERO = (0, 0, 0, 0)
ENCODE = {0: 0, 1: 1, -1: 2}


def direct(pattern):
    return sum(ENCODE[v] << (2 * i) for i, v in enumerate(pattern))


def write_mem(path, words, bits):
    path.write_text("".join(f"{w:0{(bits + 3)//4}x}\n" for w in words or [0]), encoding="ascii")


def schedule(matrix, lanes):
    banks = lanes // 8
    columns = (len(matrix[0]) + lanes - 1) // lanes
    addr = max(1, (columns - 1).bit_length())
    rows = []
    frequency = Counter()
    skipped = 0
    for row in matrix:
        streams = [[] for _ in range(banks)]
        for i in range(columns * banks):
            chunk = tuple(row[8*i:8*i+8])
            chunk += (0,) * (8-len(chunk))
            if not any(chunk):
                skipped += 1
                continue
            left, right = chunk[:4], chunk[4:]
            streams[i % banks].append((i // banks, left, right))
            frequency.update((left, right))
        rows.append(streams)

    patterns = [ZERO, *(v for v, _ in frequency.most_common() if v != ZERO)]
    code_bits = max(1, (len(patterns) - 1).bit_length())
    if code_bits >= 8 or (8-code_bits) * sum(frequency.values()) <= 8*len(patterns):
        patterns, code_bits = [], 8
    codes = {pattern: i for i, pattern in enumerate(patterns)}
    encode = codes.__getitem__ if codes else direct
    bank_width = addr + 2*code_bits
    packets = []
    for streams in rows:
        length = max(map(len, streams))
        words = []
        for i in range(length):
            word = 0
            for bank, stream in enumerate(streams):
                if i < len(stream):
                    index, left, right = stream[i]
                    word |= (encode(left) | (encode(right) << code_bits) |
                             (index << (2*code_bits))) << (bank*bank_width)
            words.append(word)
        packets.append(words)
    return packets, patterns, code_bits, addr, bank_width*banks, skipped, columns


def decoder(name, patterns, bits):
    if not patterns:
        return f"function automatic [7:0] {name}(input [7:0] id); {name} = id; endfunction"
    entries = "\n".join(f"      {bits}'d{i}: {name} = 8'h{direct(pattern):02x};"
                        for i, pattern in enumerate(patterns))
    return (f"function automatic [7:0] {name}(input [{bits-1}:0] id);\n"
            f"    case (id)\n{entries}\n      default: {name} = 0;\n    endcase\n  endfunction")


def pin_rom(words, bits):
    if not words:
        return "assign pinned_word = '0;"
    # Bit-select constants are LUT truth tables and have no inferred RAM port.
    depth = 1 << max(1, (len(words)-1).bit_length())
    tables = []
    for bit in range(bits):
        truth = sum(((word >> bit) & 1) << index for index, word in enumerate(words))
        tables.append(f"localparam [{depth-1}:0] PIN_{bit} = {depth}'h{truth:x};\n"
                      f"  assign pinned_word[{bit}] = PIN_{bit}[pin_addr];")
    return "\n  ".join(tables)


def compile_hybrid(weights, output, lanes, accumulator_bits, tau, pin_outputs):
    if lanes not in (8, 16, 32) or accumulator_bits not in (16, 24) or not 0 <= tau <= 1:
        raise ValueError("Hybrid supports 8, 16 or 32 lanes, a 16- or 24-bit accumulator, and tau 0 or 1")
    layers, shifts = load_weights(weights)
    options = json.loads(weights.read_text(encoding="utf-8"))
    inputs, hidden, outputs = len(layers[0][0]), len(layers[0]), len(layers[1])
    rms, output_bits = options.get("rms_norm", False), options.get("output_bits", 4)
    if type(rms) is not bool or type(output_bits) is not int or output_bits not in (4, 8):
        raise ValueError("Expected boolean rms_norm and output_bits of 4 or 8")
    if max(15*inputs, 15*hidden) >= 1 << (accumulator_bits-1):
        raise ValueError("Hybrid delta accumulation can overflow the selected accumulator width")
    if options.get("input_encoding") == "onehot7":
        from .codegen_onehot import compile_onehot
        return compile_onehot(layers, shifts, options, output, lanes, accumulator_bits, tau, pin_outputs)
    p1, table1, cb1, addr1, bits1, skipped1, tiles1 = schedule(layers[0], lanes)
    p2, table2, cb2, addr2, bits2, skipped2, tiles2 = schedule(layers[1], lanes)
    if pin_outputs is None:
        pin_outputs = max(n for n in range(min(4, outputs)+1) if sum(map(len, p2[:n]))*bits2 <= 4096)
    if not 0 <= pin_outputs <= outputs:
        raise ValueError("Pin a number of leading output rows between zero and the output width")
    words1 = [word for row in p1 for word in row]
    words2 = [word for row in p2[pin_outputs:] for word in row]
    pinned = [word for row in p2[:pin_outputs] for word in row]
    # Keep the hardwired projection small enough to preserve room for the datapath.
    if len(pinned) * bits2 > 4096:
        raise ValueError("Pinned output rows exceed the 4096-bit LUT weight budget")
    counts = [len(row) for row in p1+p2]
    count_bits = max(1, max(counts).bit_length())
    output.mkdir(parents=True, exist_ok=True)
    for name, words, bits in (("weights1.mem", words1, bits1), ("weights2.mem", words2, bits2),
                               ("row_counts.mem", counts, count_bits)):
        write_mem(output/name, words, bits)

    template = Path(__file__).resolve().parents[1]/"hw/m2s_hybrid_core.sv"
    rtl = template.read_text(encoding="utf-8")
    values = {"INPUTS": inputs, "HIDDEN": hidden, "OUTPUTS": outputs, "LANES": lanes,
              "ACC_BITS": accumulator_bits, "CB1": cb1, "CB2": cb2, "ADDR1": addr1, "ADDR2": addr2,
              "BITS1": bits1, "BITS2": bits2, "WORDS1": max(1,len(words1)), "WORDS2": max(1,len(words2)),
              "PIN_WORDS": max(1,len(pinned)), "PIN_ROWS": pin_outputs, "COUNT_BITS": count_bits,
              "SHIFT1": shifts[0], "SHIFT2": shifts[1], "RMS": int(rms), "OUTPUT_BITS": output_bits,
              "TAU": tau, "DECODE1": decoder("decode1", table1, cb1), "DECODE2": decoder("decode2", table2, cb2),
              "PIN_ROM": pin_rom(pinned, bits2)}
    for name, value in values.items():
        rtl = rtl.replace(f"@{name}@", str(value))
    (output/"m2s_hybrid_core.sv").write_text(rtl, encoding="utf-8")
    overhead = 8
    metadata = {"mode": "hybrid", "target": "tangnano20k", "input_channels": inputs,
                "hidden_channels": hidden, "output_channels": outputs, "output_bits": output_bits,
                "lanes": lanes, "accumulator_bits": accumulator_bits, "rms_norm": rms, "tau": tau,
                "input_tiles": tiles1, "weight_count": inputs*hidden + hidden*outputs,
                "nonzero_weights": sum(v != 0 for layer in layers for row in layer for v in row),
                "pinned_output_rows": pin_outputs, "weight_packets": sum(counts),
                "dense_packets": tiles1*hidden + tiles2*outputs,
                "skipped_zero_vectors": skipped1 + skipped2,
                "codebook_patterns": [len(table1),len(table2)], "code_bits": [cb1,cb2],
                "weight_packet_bits": [bits1,bits2], "clock_enable": True,
                "packed_weight_bits": len(words1)*bits1 + len(words2)*bits2,
                "direct_sparse_weight_bits": (lanes//8) *
                    (len(words1)*(addr1+16) + len(words2)*(addr2+16)),
                "latency_cycles": 2 + sum(n+overhead if n else 2 for n in counts) +
                                  sum(not row for row in p1)}
    (output/"rtl.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    return metadata
