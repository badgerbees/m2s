# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Lower frozen Tiny Transformer projections and embeddings to Gowin ROM files."""

from itertools import product
import json
from pathlib import Path

from .codegen_hybrid import decoder, write_mem


PROJECTIONS = ("q", "k", "v", "o", "ff_in", "ff_out", "head")
SHAPES = [(16,16)]*4 + [(32,16),(16,32),(32,16)]


def compile_transformer(model, output, mode):
    if (model["width"], model["ff_width"], model["max_seq"]) != (16,32,128):
        raise ValueError("The current Transformer engine requires width 16, FF width 32 and 128 cache entries")
    if len(model["vocabulary"]) != 32 or len(set(model["vocabulary"])) != 32:
        raise ValueError("Expected 32 distinct input/output tokens")
    embedding = model["embedding"]
    if len(embedding) != 32 or any(len(row) != 16 or any(type(v) is not int or not -8 <= v <= 7 for v in row)
                                   for row in embedding):
        raise ValueError("Expected a 32 × 16 signed int4 embedding table")
    weights = []
    for name, (rows, columns) in zip(PROJECTIONS, SHAPES):
        matrix = model["projections"][name]
        if len(matrix) != rows or any(len(row) != columns for row in matrix):
            raise ValueError(f"Projection {name} must have shape {rows} × {columns}")
        weights.extend(v for row in matrix for v in row)
    if any(type(v) is not int or v not in (-1,0,1) for v in weights):
        raise ValueError("Transformer projection weights must be ternary integers")

    codes = mode == "hybrid"
    if codes:
        patterns = list(product((0,1,-1), repeat=4))
        ids = {pattern: i for i, pattern in enumerate(patterns)}
        words = [ids[tuple(weights[i:i+4])] for i in range(0,len(weights),4)]
        bits, decode = 7, decoder("decode_weight", patterns, 7)
    else:
        words = [2 if v == -1 else v for v in weights]
        bits, decode = 2, "function automatic [7:0] decode_weight(input [1:0] id); decode_weight = 8'(id); endfunction"
    output.mkdir(parents=True, exist_ok=True)
    write_mem(output/"transformer_weights.mem", words, bits)
    write_mem(output/"embedding.mem", [sum((v & 15) << (4*i) for i,v in enumerate(row)) for row in embedding], 64)
    hw = Path(__file__).resolve().parents[1]/"hw"
    rtl = (hw/"m2s_transformer_core.sv").read_text(encoding="utf-8")
    for name,value in {"CODEBOOK":int(codes), "WEIGHT_WORDS":len(words), "WEIGHT_BITS":bits, "DECODE":decode}.items():
        rtl = rtl.replace(f"@{name}@",str(value))
    (output/"m2s_transformer_core.sv").write_text(rtl,encoding="utf-8")
    (output/"m2s_kv_cache.sv").write_bytes((hw/"m2s_kv_cache.sv").read_bytes())
    metadata = {"mode":mode,"model_type":"tiny_transformer","target":"tangnano20k",
                "max_seq":128,"head_width":16,"weight_count":len(weights),"weight_rom_bits":len(words)*bits,
                "kv_bits":2*128*16*8,"vocabulary":model["vocabulary"]}
    (output/"rtl.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    return metadata
