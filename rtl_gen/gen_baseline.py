# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Compile two ternary linear layers into a registered SystemVerilog datapath."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PIPELINE_LATENCY = 4
CUT_DEPTH = 3


def load_weights(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    layers, shifts = data["layers"], data["right_shifts"]
    if len(layers) != 2 or len(shifts) != 2:
        raise ValueError("Expected two weight matrices and two right shifts")
    if any(type(shift) is not int or not 0 <= shift <= 31 for shift in shifts):
        raise ValueError("Right shifts must be integers in [0, 31]")
    if any(not layer or not layer[0] for layer in layers):
        raise ValueError("Weight matrices must be nonempty")
    widths = [len(layers[0][0]), len(layers[0])]
    for layer, inputs in zip(layers, widths):
        if any(len(row) != inputs for row in layer):
            raise ValueError("Weight matrices must be rectangular with matching layer sizes")
        if any(type(weight) is not int or weight not in (-1, 0, 1)
               for row in layer for weight in row):
            raise ValueError("Weights must be integers in {-1, 0, 1}")
    return layers, shifts


def reduce_tree(lines, prefix, terms, width, depth):
    for level in range(depth):
        if len(terms) == 1:
            break
        width += 1
        parents = []
        for i in range(0, len(terms), 2):
            parent = f"{prefix}_{level}_{i // 2}"
            # Widen every operand before addition, including an unpaired term.
            expr = " + ".join(f"{width}'({term})" for term in terms[i:i + 2])
            lines.append(f"  wire signed [{width - 1}:0] {parent} = {expr};")
            parents.append(parent)
        terms = parents
    return terms, width


def emit_layer(lines, prefix, matrix, source, destination, shift, input_signed, *, binary_seven=False):
    term_width = 2 if binary_seven else 5
    for row, weights in enumerate(matrix):
        neuron = f"{prefix}_{row}"
        bits = "".join(f"{weight & 3:02b}" for weight in reversed(weights))
        constant = f"{neuron}_weights"
        lines.append(f"  localparam [{len(bits) - 1}:0] {constant} = {len(bits)}'b{bits};")
        terms = []
        for column, weight in enumerate(weights):
            if weight == 0:
                continue
            term = f"{neuron}_term_{column}"
            if binary_seven:
                # Every active word feature contributes the same magnitude.
                value = f"$signed({{1'b0, {source}[{4 * column}]}})"
            else:
                lane = f"{source}[{4 * column} +: 4]"
                value = f"5'($signed({lane}))" if input_signed else f"$signed({{1'b0, {lane}}})"
            sign = f"{constant}[{2 * column} +: 2] == 2'b11"
            lines.append(f"  wire signed [{term_width-1}:0] {term} = {sign} ? -{value} : {value};")
            terms.append(term)

        terms, width = reduce_tree(lines, f"{neuron}_early", terms or [f"{term_width}'sd0"], term_width, CUT_DEPTH)
        partials = []
        for i, term in enumerate(terms):
            reg = f"{neuron}_partial_{i}"
            lines.append(f"  logic signed [{width - 1}:0] {reg};")
            lines.append(f"  always_ff @(posedge clk) {reg} <= {term};")
            partials.append(reg)
        depth = (len(partials) - 1).bit_length()
        [total], width = reduce_tree(lines, f"{neuron}_late", partials, width, depth)
        if binary_seven:
            width += 3
            numerator = f"{neuron}_numerator"
            lines.append(f"  wire signed [{width-1}:0] {numerator} = ({width}'({total}) <<< 3) - {width}'({total});")
            total = numerator
        scaled = f"{neuron}_scaled"
        lines.append(f"  wire signed [{width - 1}:0] {scaled} = {total} >>> {shift};")
        # The first layer clamps to uint4 and the second clamps to int4.
        lo, hi = (0, 15) if input_signed else (-8, 7)
        lo_literal = f"{width}'sd0" if lo == 0 else f"-{width}'sd8"
        lines.append(
            f"  always_ff @(posedge clk) {destination}[{4 * row} +: 4] <= "
            f"{scaled} < {lo_literal} ? 4'h{lo & 15:x} : "
            f"{scaled} > {width}'sd{hi} ? 4'h{hi:x} : {scaled}[3:0];"
        )
        lines.append("")


def emit_action_head(lines, outputs, bits):
    def winner(items):
        if len(items) == 1:
            return items[0]
        middle = len(items)//2
        return f"pick({winner(items[:middle])}, {winner(items[middle:])})"

    lines.extend([
        f"  typedef struct packed {{ logic [3:0] score; logic [{bits-1}:0] id; }} choice_t;",
        "  function automatic choice_t pick(input choice_t a, b);",
        "    pick = $signed(a.score) >= $signed(b.score) ? a : b;",
        "  endfunction",
    ])
    groups = []
    for start in range(0,outputs,4):
        candidates = [f"{{out_data[{4*i}+:4], {bits}'d{i}}}" for i in range(start,min(start+4,outputs))]
        group = f"group_winner_{start//4}"
        groups.append(group)
        lines.append(f"  choice_t {group};")
        lines.append(f"  always_ff @(posedge clk) if (out_valid) {group} <= {winner(candidates)};")
    lines.extend([
        "  choice_t winning_action;",
        f"  assign winning_action = {winner(groups)};",
        "  logic group_valid;",
        "  always_ff @(posedge clk) begin",
        "    group_valid <= !rst && out_valid;",
        "    action_valid <= !rst && group_valid;",
        "    if (group_valid) action_id <= winning_action.id;",
        "  end",
    ])


def emit_model(layers, shifts, *, action_head=False, binary_seven=False):
    inputs, hidden, outputs = len(layers[0][0]), len(layers[0]), len(layers[1])
    action_bits = max(1,(outputs-1).bit_length())
    lines = [
        "// Copyright 2026 Vyrgi Rapabel Fevalend",
        "// SPDX-License-Identifier: Apache-2.0",
        "// Generated by rtl_gen/gen_baseline.py.",
        "module m2s_core (",
        "  input logic clk, rst, in_valid,",
        f"  input logic [{4 * inputs - 1}:0] in_data,",
        "  output logic out_valid,",
        f"  output logic [{4 * outputs - 1}:0] out_data" + ("," if action_head else ""),
        *([f"  output logic [{action_bits-1}:0] action_id,", "  output logic action_valid"] if action_head else []),
        ");",
        f"  localparam integer LATENCY = {PIPELINE_LATENCY};",
        "  logic [LATENCY:0] valid;",
        f"  logic [{4 * inputs - 1}:0] input_q;",
        f"  logic [{4 * hidden - 1}:0] hidden_q;",
        "  always_ff @(posedge clk) begin",
        "    input_q <= in_data;",
        "    if (rst) valid <= '0;",
        "    else valid <= {valid[LATENCY - 1:0], in_valid};",
        "  end",
        "  assign out_valid = valid[LATENCY];",
        "",
    ]
    emit_layer(lines, "l1", layers[0], "input_q", "hidden_q", shifts[0], input_signed=True,binary_seven=binary_seven)
    emit_layer(lines, "l2", layers[1], "hidden_q", "out_data", shifts[1], input_signed=False)
    if action_head:
        emit_action_head(lines,outputs,action_bits)
    lines.append("endmodule\n")
    metadata = {
        "input_channels": inputs,
        "output_channels": outputs,
        "latency_cycles": PIPELINE_LATENCY,
        "initiation_interval": 1,
    }
    if action_head:
        metadata["action_latency_cycles"] = PIPELINE_LATENCY+2
    if binary_seven:
        metadata["binary_seven_inputs"] = True
    return "\n".join(lines), metadata


def write_model(output, rtl, metadata):
    output.mkdir(parents=True, exist_ok=True)
    (output / "m2s_core.sv").write_text(rtl, encoding="utf-8")
    (output / "rtl.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "model/weights.json")
    parser.add_argument("--output", type=Path, default=ROOT / "build")
    args = parser.parse_args()
    rtl, metadata = emit_model(*load_weights(ROOT / args.weights))
    write_model(ROOT / args.output, rtl, metadata)


if __name__ == "__main__":
    main()
