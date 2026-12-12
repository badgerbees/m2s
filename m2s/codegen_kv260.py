# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Pack the streamed KV260 Transformer and specialize its RTL."""

from hashlib import sha256
from itertools import product
import json
from base64 import b64decode
from pathlib import Path

from .codegen_hybrid import decoder, direct


DEVICE = "xck26-sfvc784-2lv-c"
TOP = "m2s_kv260_top"
SOURCES = ("m2s_kv260_dot.sv", "m2s_kv260_attention.sv", f"{TOP}.sv")
MEMORIES = ("kv260_weights.mem", "kv260_embeddings.mem")
PROJECTIONS = ("q", "k", "v", "o", "ff_in", "ff_out")
SHARED_HYBRID_LANES = 2048
SHARED_5M = "shared_5m"
LEGACY_SHARED_5M = "little_lamb_5m"


def shared_5m_weight_hashes(data):
    """Recognize fixture hashes from before the model-type rename."""
    current = f'"model_type":"{SHARED_5M}"'.encode("ascii")
    legacy = f'"model_type":"{LEGACY_SHARED_5M}"'.encode("ascii")
    return {sha256(data).hexdigest(), sha256(data.replace(current,legacy,1)).hexdigest()}


def validate_matrix(matrix, rows, columns, allowed):
    if (len(matrix) != rows or any(len(row) != columns for row in matrix)
            or any(type(value) is not int or value not in allowed for row in matrix for value in row)):
        raise ValueError(f"Expected a {rows}×{columns} matrix with values in {allowed}")


def pack(matrix, rows, bits, encode):
    for start in range(0, len(matrix), rows):
        for column in range(0, len(matrix[0]), 16):
            word = 0
            for lane, row in enumerate(matrix[start:start+rows]):
                for group in range(4):
                    begin = column+4*group
                    word |= encode(tuple(row[begin:begin+4])) << (bits*(4*lane+group))
            yield word


def write_mem(path, values, bits):
    digits = (bits+3)//4
    path.write_text("".join(f"{word:0{digits}x}\n" for word in values), encoding="ascii")


def compile_kv260(model, output, mode, tau=0):
    if mode not in ("tiled", "hybrid") or tau not in (0, 1) or (mode == "tiled" and tau):
        raise ValueError("KV260 requires tiled mode or hybrid mode with tau 0 or 1")
    if ((model["width"],model["heads"],model["ff_width"],model["max_seq"]) != (64,4,128,512)
            or len(model["layers"]) != 2 or model["bucket_shift"] != 4
            or len(set(model["vocabulary"])) != 64 or len(model["vocabulary"]) != 64):
        raise ValueError("KV260 export requires two 64-channel layers, four heads, FFN width 128, context 512 and 64 tokens")
    validate_matrix(model["embedding"],64,64,range(-8,8))
    validate_matrix(model["head"],64,64,(-1,0,1))
    matrices = []
    for layer in model["layers"]:
        for name in PROJECTIONS:
            matrix = layer[name]
            validate_matrix(matrix,128 if name == "ff_in" else 64,
                            128 if name == "ff_out" else 64,(-1,0,1))
            matrices.append(matrix)
    shifts = [model["shifts"][name] for name in (*PROJECTIONS,"head")]
    if any(type(i) is not int or not 0 <= i <= 7 for i in shifts):
        raise ValueError("KV260 projection shifts must be integers between 0 and 7")

    hybrid = mode == "hybrid"
    rows, bits = (32,7) if hybrid else (2,8)
    patterns = list(product((0,1,-1),repeat=4)) if hybrid else []
    codes = {pattern:index for index,pattern in enumerate(patterns)}
    encode = codes.__getitem__ if hybrid else direct
    words = [word for matrix in matrices for word in pack(matrix,rows,bits,encode)]
    head = list(pack(model["head"],rows,bits,encode))
    if not hybrid:
        words.extend(head)
    width = 4*rows*bits
    pins = ["assign pinned_packet = '0;"]
    if hybrid:
        pins = [f"localparam [7:0] PIN_{bit} = 8'h{sum(((x >> bit)&1) << i for i,x in enumerate(head)):02x}; "
                f"assign pinned_packet[{bit}] = PIN_{bit}[pin_ptr];"
                for bit in range(width)]
    constants = {
        "ROWS": rows, "CODE_BITS": bits, "WEIGHT_DEPTH": len(words),
        "WEIGHT_ADDR": (len(words)-1).bit_length(),
    }
    config = "\n  ".join([
        *(f"localparam integer {key} = {value};" for key,value in constants.items()),
        f"localparam HYBRID = 1'b{int(hybrid)};",
        f"localparam signed [8:0] TAU = 9'sd{tau};",
        *(f"localparam [2:0] SHIFT_{name} = 3'd{shift};" for name,shift in
          zip(("Q","K","V","O","F1","F2","HEAD"),shifts)),
    ])
    output.mkdir(parents=True,exist_ok=True)
    write_mem(output / MEMORIES[0],words,width)
    write_mem(output / MEMORIES[1],
              (sum((v&15) << (4*i) for i,v in enumerate(row)) for row in model["embedding"]),256)
    templates = Path(__file__).resolve().parents[1] / "hw"
    for name in SOURCES:
        rtl = (templates / name).read_text(encoding="utf-8")
        rtl = (rtl.replace("@CONFIG@",config).replace("@PINNED@","\n  ".join(pins))
                  .replace("@DECODE@",decoder("decode",patterns,bits)+"""
  function automatic [31:0] unpack(input [ROW_BITS-1:0] row_bits);
    for (int g=0;g<4;g++) unpack[8*g+:8] = decode(row_bits[g*CODE_BITS+:CODE_BITS]);
  endfunction"""))
        (output / name).write_text(rtl,encoding="utf-8")
    (output / "kv260.xdc").write_text("create_clock -name fabric -period 4.000 [get_ports clk]\n",encoding="ascii")
    metadata = {"target":"kv260","device":DEVICE,"mode":mode,"top":TOP,"lanes":rows*16,"tau":tau,
                "max_seq":512,"heads":4,"target_mhz":250,"weight_bits_per_four":bits,
                "weight_rom_bits":len(words)*width,"pinned_lm_head":hybrid,
                "ternary_weights":sum(len(m)*len(m[0]) for m in [*matrices,model["head"]])}
    (output / "rtl.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    return metadata


BPE_SOURCES = (SOURCES[0],"m2s_kv260_bpe_attention.sv","m2s_kv260_bpe_rom.sv","m2s_kv260_bpe_top.sv")


def bpe_matrix(encoded, rows, columns):
    unpacked = b64decode(encoded,validate=True)
    if len(unpacked)*4 != rows*columns:
        raise ValueError(f"Invalid packed matrix length for {rows}×{columns}")
    values = []
    ternary = (0,1,-1)
    for byte in unpacked:
        for shift in (0,2,4,6):
            code = (byte >> shift)&3
            if code == 3:
                raise ValueError("11 is reserved in the exported ternary format")
            values.append(ternary[code])
    return [values[i:i+columns] for i in range(0,len(values),columns)]


def bpe_packet_words(matrix, tiled=False, rows=32):
    codes = {pattern:i for i,pattern in enumerate(product((0,1,-1),repeat=3))}
    enc = {0:0,1:1,-1:2}
    for row in range(0,len(matrix),rows):
        for col in range(0,len(matrix[0]),16):
            word = 0
            for i in range(rows):
                lane = matrix[row+i][col:col+16]
                if tiled:
                    word |= direct(lane) << (32*i)
                else:
                    packed = sum(codes[tuple(lane[j:j+3])] << (5*(j//3)) for j in range(0,15,3))
                    word |= (packed | (enc[lane[15]]<<25)) << (27*i)
            yield word


def ternary_triplet_decoder():
    triples = list(product((0,1,-1),repeat=3))
    cases = "\n".join(f"      5'd{i}: triple = 6'h{direct(code):02x};" for i,code in enumerate(triples))
    return f"""function automatic [5:0] triple(input [4:0] code);
    case (code)
{cases}
      default: triple = '0;
    endcase
  endfunction"""


def bpe_decoder():
    return f"""{ternary_triplet_decoder()}
  function automatic [31:0] unpack(input [26:0] word);
    for (int i=0;i<5;i++) unpack[6*i+:6] = triple(word[5*i+:5]);
    unpack[31:30] = word[26:25];
  endfunction"""


TRIPLES = tuple(product((0,1,-1),repeat=3))
PAIRS = tuple(product((0,1,-1),repeat=2))
# The ninth pair uses the unused triplet codes as an escape for its first three trits.
TRIT_BYTES = {triple+pair: ((j<<5)|i) if j<8 else (((i&7)<<5)|(27+(i>>3)))
              for i,triple in enumerate(TRIPLES) for j,pair in enumerate(PAIRS)}


def five_trit_packets(matrix):
    columns = len(matrix[0])
    for row in range(0,len(matrix),128):
        tile = matrix[row:row+128]
        tile += [[0]*columns]*(128-len(tile))
        for col in range(0,columns,16):
            trits = [weight for values in tile for weight in values[col:col+16]] + [0,0]
            data = bytes(TRIT_BYTES[tuple(trits[i:i+5])] for i in range(0,len(trits),5))
            yield int.from_bytes(data,"little")


def five_trit_decoder():
    pairs = "\n".join(f"      3'd{i}: pair = 4'h{direct(pattern):x};" for i,pattern in enumerate(PAIRS[:8]))
    return f"""{ternary_triplet_decoder()}
  function automatic [9:0] unpack_five(input [7:0] code);
    /* verilator no_inline_task */
    logic escaped;
    logic [4:0] first;
    logic [3:0] pair;
    escaped = code[4:0] >= 5'd27;
    first = escaped ? {{2'(code[4:0]-5'd27),code[7:5]}} : code[4:0];
    case (code[7:5])
{pairs}
      default: pair = '0;
    endcase
    unpack_five = {{escaped ? 4'ha : pair,triple(first)}};
  endfunction"""


def compile_kv260_bpe(model, output):
    if (tuple(model[k] for k in ("width","heads","ff_width","max_seq","vocabulary_size","rank"))
            != (384,6,96,512,2048,64) or len(model["layers"]) != 4 or model["bucket_shift"] != 6):
        raise ValueError("Expected the four-layer, width-384 KV260 BPE export")
    shifts = model["shifts"]
    names = ("in",*PROJECTIONS,"out")
    if shifts["in"] != 2 or shifts["head"] != 0 or any(
            type(shifts[k]) is not int or not 0<=shifts[k]<=7 for k in names):
        raise ValueError("Unsupported BPE projection shifts")
    entry = bpe_matrix(model["entry"],384,64)
    if any(sum(weight != 0 for weight in row)>63 for row in entry):
        raise ValueError("Entry row can overflow int8 after the positional offset")
    matrices = [entry]
    for layer in model["layers"]:
        matrices.extend(bpe_matrix(layer[name],96 if name == "ff_in" else 384,96 if name == "ff_out" else 384)
                        for name in PROJECTIONS)
    matrices.append(bpe_matrix(model["exit"],64,384))
    weights = [word for matrix in matrices for word in bpe_packet_words(matrix)]
    head_base = len(weights)
    weights.extend(bpe_packet_words(bpe_matrix(model["embedding"],2048,64)))
    output.mkdir(parents=True,exist_ok=True)
    memories = []
    pages = (len(weights)+511)//512
    rom = ["""module m2s_kv260_bpe_rom(
  input wire clk,en,
  input wire [12:0] address,
  output wire [863:0] packet
);
  reg [3:0] page;
  always @(posedge clk) if (en) page <= address[12:9];"""]
    for index in range(pages):
        file = f"kv260_page_{index}.mem"
        memories.append(file)
        data = weights[512*index:512*(index+1)]
        write_mem(output/file,data+[0]*(512-len(data)),864)
        rom.append(f"""  (* ram_style="block" *) reg [863:0] page_{index} [0:511];
  reg [863:0] q_{index};
  initial $readmemh("{file}",page_{index});
  always @(posedge clk)
    if (en && address[12:9] == 4'd{index}) q_{index} <= page_{index}[address[8:0]];""")
    rom.append("  assign packet = " + " |\n                  ".join(
        f"(page==4'd{i} ? q_{i} : 864'b0)" for i in range(pages)) + ";\nendmodule")
    (output/BPE_SOURCES[2]).write_text("\n".join(rom)+"\n",encoding="ascii")
    config = f"localparam [12:0] HEAD_BASE = 13'd{head_base};\n  " + "\n  ".join(
        f"localparam [2:0] SHIFT_{rtl} = 3'd{shifts[key]};" for rtl,key in
        zip(("ENTRY","Q","K","V","O","F1","F2","EXIT"),names))
    templates = Path(__file__).resolve().parents[1]/"hw"
    for name in (BPE_SOURCES[0],BPE_SOURCES[1],BPE_SOURCES[3]):
        source = (templates/name).read_text(encoding="utf-8")
        rtl = source.replace("@DECODE@",bpe_decoder()).replace("@DECODE_EMBED@",bpe_decoder()).replace("@CONFIG@",config)
        (output/name).write_text(rtl,encoding="utf-8")
    (output/"kv260.xdc").write_text("create_clock -name fabric -period 4.000 [get_ports clk]\n",encoding="ascii")
    metadata = {
        "target":"kv260","device":DEVICE,"mode":"hybrid","top":TOP,"lanes":512,
        "model_type":"kv260_bpe","vocabulary_size":2048,"heads":6,"max_seq":512,
        "weight_rom_bits":len(weights)*864,"ternary_weights":len(weights)*512,
        "sources":BPE_SOURCES,"memories":memories,"target_mhz":250,
    }
    (output/"rtl.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    return metadata


def shared_5m_weights(model):
    fields = ("width","heads","ff_width","max_seq","vocabulary_size","rank","layers","bucket_shift")
    if tuple(model[k] for k in fields) != (512,8,1536,96,2048,64,6,6) or len(model["attention_groups"]) != 3:
        raise ValueError("Expected the six-layer, shared 4.92M-parameter KV260 export")
    entry = bpe_matrix(model["entry"],512,64)
    if any(sum(weight != 0 for weight in row)>63 for row in entry):
        raise ValueError("Entry row can overflow int8 after the positional offset")
    return (
        entry,
        [{name:bpe_matrix(group[name],512,512) for name in PROJECTIONS[:4]}
         for group in model["attention_groups"]],
        {"ff_in":bpe_matrix(model["shared_ff"]["ff_in"],1536,512),
         "ff_out":bpe_matrix(model["shared_ff"]["ff_out"],512,1536)},
        bpe_matrix(model["exit"],64,512),
        bpe_matrix(model["embedding"],2048,64),
    )


def compile_kv260_5m(model,output,mode,lanes=None):
    if mode not in ("tiled","hybrid"):
        raise ValueError("The shared KV260 model requires tiled or hybrid")
    entry,groups,ff,exit_weights,embedding = shared_5m_weights(model)
    if any(127*max(row.count(1),row.count(-1))>131071 for row in ff["ff_out"]):
        raise ValueError("The shared FFN output can overflow the signed 18-bit accumulator")
    tiled = mode == "tiled"
    lanes = (32 if tiled else SHARED_HYBRID_LANES) if lanes is None else lanes
    if lanes not in ((32,) if tiled else (512,1024,2048)):
        raise ValueError("Shared KV260 uses 32 tiled lanes or 512/1,024/2,048 hybrid lanes")
    fast = lanes == 2048
    wide = lanes >= 1024
    word_rows = lanes//16 if wide else 32
    row_bits = 32 if tiled else 27
    width = 46*72 if fast else word_rows*row_bits
    packets_for = five_trit_packets if fast else lambda matrix:bpe_packet_words(matrix,tiled,word_rows)
    words = []
    pinned = []
    bases = {}
    matrices = [("ENTRY",entry)]
    matrices.extend(("ATTN",matrix) for group in groups for matrix in group.values())
    matrices.extend((("F1",ff["ff_in"]),("F2",ff["ff_out"]),("EXIT",exit_weights),("HEAD",embedding)))
    weight_count = 0
    for name,matrix in matrices:
        weight_count += len(matrix)*len(matrix[0])
        bases.setdefault(name,len(words))
        packets = list(packets_for(matrix))
        if (wide and name in ("F1","F2")) or (fast and name == "ATTN"):
            stride = len(matrix[0])//16
            for idx in range(0,len(packets),stride):
                pinned.append(packets[idx])
                words.extend(packets[idx+1:idx+stride])
        else:
            words.extend(packets)
    if weight_count != 4_915_200 or len(pinned) != (64 if fast else 32 if wide else 0):
        raise ValueError("Wrong unique weight count for shared profile")
    shifts = model["shifts"]
    if shifts["in"] != 2 or shifts["head"] != 0 or any(
            type(shift) is not int or not 0<=shift<=7 for shift in shifts.values()):
        raise ValueError("Unsupported shared model shifts")

    output.mkdir(parents=True,exist_ok=True)
    resident = 0 if fast else 2048 if wide else 4096
    boot = "kv260_boot.mem"
    write_mem(output/boot,((word >> shift)&65535 for word in words[resident:]
                            for shift in range(0,width,16)),16)
    boot_packets = len(words)-resident
    boot_index_bits = (boot_packets-1).bit_length()
    top_templates = (SOURCES[0],BPE_SOURCES[1],"m2s_kv260_shared_top.sv")
    if wide:
        top_templates += ("m2s_kv260_hybrid.sv",)
        # These packets have no BRAM or UltraRAM address.
        tile_bits = (len(pinned)-1).bit_length()
        depth = len(pinned)
        pins = [f"module m2s_kv260_hybrid_pins(input wire enable, input wire [{tile_bits-1}:0] tile, "
                f"output wire [{width-1}:0] packet);"]
        for bit in range(width):
            truth = sum(((word>>bit)&1)<<tile for tile,word in enumerate(pinned))
            pins.append(f"  localparam [{depth-1}:0] P{bit}={depth}'h{truth:0{depth//4}x};")
            pins.append("`ifdef SYNTHESIS")
            lut_init = f"P{bit}" if fast else f"{{P{bit},32'b0}}"
            select = "tile[5]" if fast else "enable"
            pins.append(f"  LUT6 #(.INIT({lut_init})) pinned_{bit} "
                        f"(.I0(tile[0]),.I1(tile[1]),.I2(tile[2]),.I3(tile[3]),.I4(tile[4]),.I5({select}),.O(packet[{bit}]));")
            pins.append("`else")
            pins.append(f"  assign packet[{bit}] = {'' if fast else 'enable && '}P{bit}[tile];")
            pins.append("`endif")
        pins.append("endmodule")
        (output/"m2s_kv260_hybrid_pins.sv").write_text("\n".join(pins)+"\n",encoding="ascii")
    sources = (*top_templates,"m2s_kv260_shared_weights.sv")
    if wide:
        sources += ("m2s_kv260_hybrid_pins.sv",)
    # Keep the 128-row packet width and shift six weight stripes into spare BRAM.
    ultra_width = 26*72 if fast else width
    ultra_read = "en" if fast else f"en && address >= {resident}"
    rom = [f"""module m2s_kv260_shared_weights(
  input wire clk,en,boot_write,
  input wire [13:0] address,
  input wire [12:0] boot_address,
  input wire [{width-1}:0] boot_data,
  output wire [{width-1}:0] packet
);
  logic [4:0] page;
  always @(posedge clk) if (en) page <= address[13:9];
  (* ram_style="ultra" *) logic [{ultra_width-1}:0] dynamic_weights [0:{boot_packets-1}];
  logic [{ultra_width-1}:0] dynamic_q;
  always @(posedge clk) begin
    if (boot_write) dynamic_weights[boot_address[{boot_index_bits-1}:0]] <= boot_data[{ultra_width-1}:0];
    if ({ultra_read}) dynamic_q <= dynamic_weights[{boot_index_bits}'(address-14'd{resident})];
  end"""]
    memories = []
    if fast:
        block_width = width-ultra_width
        rom.append(f"""  (* ram_style="block" *) logic [{block_width-1}:0] block_weights [0:{boot_packets-1}];
  logic [{block_width-1}:0] block_q;
  always @(posedge clk) begin
    if (boot_write) block_weights[boot_address[{boot_index_bits-1}:0]] <= boot_data[{ultra_width}+:{block_width}];
    if (en) block_q <= block_weights[address[{boot_index_bits-1}:0]];
  end
  assign packet = {{block_q,dynamic_q}};
endmodule""")
    for index in range(resident//512):
        file = f"kv260_page_{index}.mem"
        memories.append(file)
        write_mem(output/file,words[512*index:512*(index+1)],width)
        rom.append(f"""  (* ram_style="block" *) reg [{width-1}:0] page_{index} [0:511];
  reg [{width-1}:0] q_{index};
  initial $readmemh("{file}",page_{index});
  always @(posedge clk) if (en && address[13:9] == 5'd{index}) q_{index} <= page_{index}[address[8:0]];""")
    if not fast:
        rom.append("  assign packet = " + " |\n                  ".join(
            f"(page==5'd{i} ? q_{i} : {width}'b0)" for i in range(len(memories))) +
            f" | (page>=5'd{resident//512} ? dynamic_q : {width}'b0);\nendmodule")
    (output/"m2s_kv260_shared_weights.sv").write_text("\n".join(rom)+"\n",encoding="ascii")
    config = "\n  ".join([
        f"localparam integer ROWS={lanes//16}, ROW_BITS={row_bits}, WORD_ROWS={word_rows}, PACKET_BITS={width};",
        f"localparam [13:0] ATTN_WORDS=14'd{512//word_rows*(32-fast)};",
        f"localparam [12:0] BOOT_PACKETS=13'd{boot_packets};",
        *(f"localparam [13:0] {name}_BASE = 14'd{value};" for name,value in bases.items() if name != "ENTRY"),
        *(f"localparam [2:0] SHIFT_{rtl} = 3'd{shifts[key]};" for rtl,key in
          zip(("ENTRY","Q","K","V","O","F1","F2","EXIT"),("in",*PROJECTIONS,"out"))),
    ])
    unpack = ("function automatic [31:0] unpack(input [31:0] word); unpack = word; endfunction"
              if tiled else bpe_decoder())
    templates = Path(__file__).resolve().parents[1]/"hw"
    for name in top_templates:
        source = (templates/name).read_text(encoding="utf-8")
        rtl = source.replace("@DECODE@",unpack).replace("@DECODE_EMBED@",unpack).replace("@CONFIG@",config)
        if name == "m2s_kv260_hybrid.sv":
            rtl = rtl.replace("@DECODE_FIVE@",five_trit_decoder())
        (output/name).write_text(rtl,encoding="utf-8")
    (output/"kv260.xdc").write_text("create_clock -name fabric -period 4.000 [get_ports clk]\n",encoding="ascii")
    metadata = {
        "target":"kv260","device":DEVICE,"mode":mode,"top":TOP,"lanes":lanes,
        "model_type":SHARED_5M,"vocabulary_size":2048,"heads":8,"max_seq":96,
        "weight_rom_bits":len(words)*width,"ternary_weights":weight_count,
        "pinned_ffn_weights":32768 if wide else 0,
        "sources":sources,"memories":memories,"target_mhz":250,
        "boot_image":boot,"boot_words":boot_packets*width//16,
    }
    if fast:
        metadata.update(pinned_attention_weights=98304, trits_per_byte=5, packet_bits=width)
    (output/"rtl.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    return metadata
