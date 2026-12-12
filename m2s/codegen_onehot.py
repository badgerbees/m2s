# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Lower one-hot character features to column reads in the hybrid engine."""

from collections import Counter
import json
from pathlib import Path


def compile_onehot(layers, shifts, options, output, lanes, accumulator_bits, tau, pin_outputs):
    from .codegen_hybrid import ZERO, decoder, direct, pin_rom, write_mem

    first, second = layers
    if (len(first[0]), len(first), len(second), lanes) != (320, 512, 32, 32):
        raise ValueError("onehot7 expects a 320 → 512 → 32 model with 32 lanes")
    if options.get("rms_norm") is not True or options.get("output_bits") != 8:
        raise ValueError("onehot7 expects RMS normalization and int8 logits")
    columns = [tuple(row[i] for row in first[h:h+32]) for h in range(0, 512, 32) for i in range(320)]
    rows = [tuple(row[i:i+32]) for row in second for i in range(0,512,32)]

    def encode(vectors):
        freq = Counter(v[i:i+4] for v in vectors for i in range(0,32,4))
        patterns = [ZERO, *(v for v, _ in freq.most_common() if v != ZERO)]
        width = max(1, (len(patterns)-1).bit_length())
        if (8-width)*sum(freq.values()) <= 8*len(patterns):
            width, patterns = 8, []
        ids = {v: i for i, v in enumerate(patterns)}
        code = ids.__getitem__ if ids else direct
        return [sum(code(v[i:i+4]) << ((i//4)*width) for i in range(0,32,4)) for v in vectors], width, patterns

    words1, cb1, dict1 = encode(columns)
    words2, cb2, dict2 = encode(rows)
    pin = 4 if pin_outputs is None else pin_outputs
    if not 0 <= pin <= 32 or pin*16*8*cb2 > 4096:
        raise ValueError("Pinned one-hot output rows exceed the 4096-bit LUT budget")
    pinned, words2 = words2[:pin*16], words2[pin*16:]
    output.mkdir(parents=True, exist_ok=True)
    write_mem(output/"weights1.mem", words1, 8*cb1)
    write_mem(output/"weights2.mem", words2, 8*cb2)
    template = Path(__file__).resolve().parents[1]/"hw/m2s_hybrid_onehot.sv"
    rtl = template.read_text(encoding="utf-8")
    table = "\n".join(f"      6'sd{i}: activate = 4'd{min(15, (7*i) >> shifts[0])};" for i in range(1,11))
    config = {"CB1": cb1, "CB2": cb2, "WORDS2": max(1,len(words2)), "PIN_ROWS": pin,
              "PIN_WORDS": max(1,len(pinned)), "ACC": accumulator_bits, "SHIFT2": shifts[1],
              "DECODE1": decoder("decode1",dict1,cb1), "DECODE2": decoder("decode2",dict2,cb2),
              "PIN_ROM": pin_rom(pinned,8*cb2), "RELU_TABLE": table}
    for key, value in config.items():
        rtl = rtl.replace(f"@{key}@",str(value))
    (output/"m2s_hybrid_core.sv").write_text(rtl,encoding="utf-8")

    metadata = {"mode":"hybrid", "target":"tangnano20k", "input_channels":320, "hidden_channels":512,
                "output_channels":32, "output_bits":8, "input_encoding":"onehot7", "input_tiles":10,
                "lanes":32, "accumulator_bits":accumulator_bits, "rms_norm":True, "tau":tau,
                "memory_files":["weights1.mem","weights2.mem"], "weight_count":180224,
                "nonzero_weights":sum(w != 0 for layer in layers for row in layer for w in row),
                "pinned_output_rows":pin, "clock_enable":True, "codebook_patterns":[len(dict1),len(dict2)],
                "code_bits":[cb1,cb2], "weight_packets":16*20+512, "dense_packets":5632,
                "skipped_zero_vectors":0, "packed_weight_bits":8*(len(words1)*cb1+len(words2)*cb2),
                "direct_sparse_weight_bits":64*(len(words1)+len(words2)), "latency_cycles":1745}
    (output/"rtl.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    return metadata
