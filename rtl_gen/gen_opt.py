# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Compile a ternary MLP with shared bit-plane codebooks and a Wallace tree."""

import argparse
from collections import Counter
from pathlib import Path

if __package__:
    from .gen_baseline import ROOT, load_weights, write_model
else:
    from gen_baseline import ROOT, load_weights, write_model


class Layer:
    def __init__(self, lines, name, matrix, shift, planes, delta=False, tau=0, ce=False):
        self.lines = lines
        self.name = name
        self.matrix = matrix
        self.shift = shift
        self.planes = planes
        self.delta = delta
        self.tau = tau
        self.ce = ce
        self.quiet_bits = {"1'b0": 0, "1'b1": 1}
        self.digit_bits = planes + delta
        self.chunk = 4 // self.digit_bits
        fan_in = max(sum(weight != 0 for weight in row) for row in matrix)
        self.short_tree = planes == 2 and fan_in <= 16
        max_height = min(fan_in, (len(matrix[0]) + self.chunk - 1) // self.chunk) + delta
        heights = [2]
        while heights[-1] < max_height:
            heights.append(heights[-1] * 3 // 2)
        self.heights = list(reversed(heights[:-1]))
        interval = 2 if planes == 1 else 4
        self.cuts = set(range(interval, len(self.heights) + 1, interval))
        if self.short_tree:
            self.cuts = {len(self.heights) // 2} - {0}
            if delta and self.heights:
                self.cuts.add(len(self.heights))
        elif self.heights and (planes == 1 or delta):
            self.cuts.add(len(self.heights))
        elif self.heights:
            self.cuts.discard(len(self.heights))
        self.serial = 0
        self.registers = {}
        self.compressors = {}

    def emit(self, text):
        self.lines.append(f"  {text}")

    def signal(self, kind, width, expr, registered=False, quiet=0, active=None, phase=None):
        name = f"{self.name}_{kind}_{self.serial}"
        self.serial += 1
        span = f" [{width - 1}:0]" if width > 1 else ""
        if registered:
            self.emit(f"logic{span} {name};")
            self.capture(name, width, expr, quiet, active, phase)
        else:
            self.emit(f"wire{span} {name} = {expr};")
        return name

    def capture(self, name, width, expr, quiet=0, active=None, phase=None):
        enable = ""
        if self.ce:
            idle = f"{width}'d{quiet}"
            active = active or f"({expr}) != {idle}"
            # Take one clearing edge after activity before holding the quiet value.
            condition = f"({active}) || {name} != {idle}"
            if phase:
                condition = f"{phase} && ({condition})"
            enable = f"if ({condition}) "
        self.emit(f"always_ff @(posedge clk) {enable}{name} <= {expr};")

    def capture_cut(self, columns, stage):
        if not self.ce:
            return [[self.register_bit(bit, stage) for bit in col] for col in columns]
        locations = [(i, bit) for i, column in enumerate(columns) for bit in column]
        following = [[] for _ in columns]
        for start in range(0, len(locations), 4):
            group = locations[start:start + 4]
            operands = tuple(bit for _, bit in group)
            key = (operands, stage)
            quiet = sum(self.quiet_bits.get(bit, 0) << i for i, bit in enumerate(operands))
            if key not in self.registers:
                expression = "{" + ", ".join(reversed(operands)) + "}"
                self.registers[key] = self.signal("pipe", len(group), expression, True, quiet)
            register = self.registers[key]
            for j, (column, _) in enumerate(group):
                bit = f"{register}[{j}]" if len(group) > 1 else register
                self.quiet_bits[bit] = (quiet >> j) & 1
                following[column].append(bit)
        return following

    def register_bit(self, bit, stage):
        key = bit, stage
        if key not in self.registers:
            self.registers[key] = self.signal("pipe", 1, bit, registered=True)
        return self.registers[key]

    def codebook(self, weights, planes):
        mask = (1 << self.digit_bits) - 1
        radix = 1 << self.planes
        addresses = range(1 << (len(weights) * self.digit_bits))
        if self.delta:
            width = (len(weights) * (radix - 1)).bit_length() + 1
            table = [
                sum(sign * ((((address >> (i * self.digit_bits)) & mask) ^ radix) - radix)
                    for i, (_, sign) in enumerate(weights))
                for address in addresses
            ]
        else:
            width = (len(weights) * mask).bit_length()
            table = [
                sum(((address >> (i * self.digit_bits)) & mask) ^ (mask if sign < 0 else 0)
                    for i, (_, sign) in enumerate(weights))
                for address in addresses
            ]
        address = ", ".join(
            f"{plane}[{column}]" if len(self.matrix[0]) > 1 else plane
            for column, _ in reversed(weights) for plane in reversed(planes)
        )
        address = "{" + address + "}"
        # Each result bit is a truth table with at most four address bits.
        bits = []
        for bit in range(width):
            truth = sum(((result >> bit) & 1) << i for i, result in enumerate(table))
            if self.delta and bit == width - 1:
                truth ^= (1 << len(table)) - 1
            lut = self.signal("lut", len(table), f"{len(table)}'h{truth:x}")
            lookup = f"{lut}[{address}]"
            bits.append(lookup if self.ce else self.signal("code", 1, lookup, registered=True))
        if self.ce:
            quiet = 1 << (width - 1)
            expr = "{" + ", ".join(reversed(bits)) + "}"
            value = self.signal("code", width, expr, True, quiet, f"|{address}")
            bits = [f"{value}[{i}]" for i in range(width)]
            self.quiet_bits.update({bit: (quiet >> i) & 1 for i, bit in enumerate(bits)})
        return bits

    def compress(self, terms):
        key = tuple(sorted(terms))
        if key not in self.compressors:
            total = self.signal("sum", 1, " ^ ".join(key))
            pairs = (f"({a} & {b})" for i, a in enumerate(key) for b in key[i + 1:])
            carry = self.signal("carry", 1, " | ".join(pairs))
            if self.ce:
                idle = sum(self.quiet_bits.get(bit, 0) for bit in key)
                self.quiet_bits.update({total: idle % 2, carry: idle // 2})
            self.compressors[key] = total, carry
        return self.compressors[key]

    def carry_rows(self, chunks, width):
        columns = [[] for _ in range(width)]
        for chunk in chunks:
            for column, bit in zip(columns, chunk):
                column.append(bit)
        if self.delta:
            # A complemented sign bit equals the negative sign term plus
            # its place value. Cancel those constants inside the bit heap.
            correction = -sum(1 << (len(chunk) - 1) for chunk in chunks)
            for bit, column in enumerate(columns):
                if (correction >> bit) & 1:
                    column.append("1'b1")
        # Compress each weighted bit column to the next Dadda height.
        for stage, height in enumerate(self.heights, start=1):
            following = [[] for _ in columns]
            for bit, column in enumerate(columns):
                excess = max(0, len(column) + len(following[bit]) - height)
                full, half = divmod(excess, 2)
                sizes = [3] * full + [2] * half
                start = 0
                for size in sizes:
                    operands = column[start:start + size]
                    assert len(operands) == size
                    total, carry = self.compress(operands)
                    following[bit].append(total)
                    if bit + 1 < width:
                        following[bit + 1].append(carry)
                    start += size
                following[bit].extend(column[start:])
            columns = following
            if stage in self.cuts:
                columns = self.capture_cut(columns, stage)
        assert all(len(column) <= 2 for column in columns)
        rows = [
            "{" + ", ".join(column[i] if i < len(column) else "1'b0"
                            for column in reversed(columns)) + "}"
            for i in range(2)
        ]
        active = None
        if self.ce:
            idle = [
                sum(self.quiet_bits.get(col[j], 0) << bit
                    for bit, col in enumerate(columns) if j < len(col))
                for j in range(2)
            ]
            active = f"{rows[0]} != {width}'d{idle[0]} || {rows[1]} != {width}'d{idle[1]}"
        return self.signal("digit", width, " + ".join(rows), True, active=active)

    def build(self, inputs, valid, outputs, signed):
        lanes = len(self.matrix[0])
        cycles = 4 // self.planes
        # Pipeline indexes measured from acceptance of the first slice.
        accumulate = 4 + len(self.cuts) - self.short_tree
        activate = accumulate + (1 if self.short_tree else 2 + self.delta)
        output_cycle = activate + cycles - 1
        schedule = f"{self.name}_schedule"
        hold = f"{self.name}_hold"
        accept = f"{self.name}_accept"
        self.emit(f"logic [{output_cycle}:0] {schedule};")
        lane_width = self.digit_bits * cycles
        self.emit(f"logic [{lane_width * lanes - 1}:0] {hold};")
        busy = f"|{schedule}[{cycles - 2}:0]"
        direct = self.short_tree and self.delta
        enable = valid if direct else f"{valid} && !({busy})"
        self.emit(f"wire {accept} = {enable};")
        self.emit("always_ff @(posedge clk) begin")
        self.emit(f"  if (rst) {schedule} <= '0;")
        self.emit(f"  else {schedule} <= {{{schedule}[{output_cycle - 1}:0], {accept}}};")
        self.emit("end")
        if self.delta:
            seen = f"{self.name}_seen"
            self.emit(f"logic {seen};")
            self.emit(f"always_ff @(posedge clk) if (rst) {seen} <= 1'b0; "
                      f"else if ({accept}) {seen} <= 1'b1;")
            radix = 1 << self.planes
            values = [(i // radix - i % radix) % (2 * radix) for i in range(radix ** 2)]
            self.difference_luts = [
                self.signal("difference_lut", len(values),
                            f"{len(values)}'h{sum(((v >> bit) & 1) << i for i, v in enumerate(values)):x}")
                for bit in reversed(range(self.digit_bits))
            ]
        used = {column for row in self.matrix for column, weight in enumerate(row) if weight}
        for i in range(lanes):
            lane = f"{hold}[{lane_width * i} +: {lane_width}]"
            if i not in used:
                self.emit(f"assign {lane} = '0;")
                continue
            data = f"{inputs}[{4 * i} +: 4]"
            if self.delta:
                data = self.delta_digits(data, accept, seen, signed)
            elif signed:
                data += " ^ 4'h8"
            self.capture(lane, lane_width, f"{accept} ? ({data}) : ({lane} << {self.digit_bits})",
                         active=f"{accept} && (|({data}))")

        plane_wires = []
        for p in range(self.digit_bits):
            bit = lane_width - self.digit_bits + p
            bus = "{" + ", ".join(f"{hold}[{lane_width * i + bit}]"
                                  for i in reversed(range(lanes))) + "}"
            plane_wires.append(self.signal("plane", lanes, bus, registered=not self.short_tree))
        rows = [
            [tuple((j, weights[j]) for j in range(i, min(i + self.chunk, lanes)) if weights[j])
             for i in range(0, lanes, self.chunk)]
            for weights in self.matrix
        ]
        consumers = Counter(key for keys in rows for key in keys if key)
        patterns = {
            pattern: self.codebook(pattern, plane_wires)
            for pattern in consumers
        }

        radix = 1 << self.planes
        for row, (weights, keys) in enumerate(zip(self.matrix, rows)):
            nonzeros = sum(map(len, keys))
            # A full dot product and any delta between 4-bit inputs fit this width.
            width = max(5, (nonzeros * 15).bit_length() + 1)
            acc_width = width if self.delta else width - 1
            digit_width = max(1, (nonzeros * (radix - 1)).bit_length()) + self.delta
            digit = self.carry_rows([patterns[key] for key in keys if key], digit_width)
            accumulator_active = None
            if direct:
                previous_digit = self.signal("previous_digit", digit_width, digit, registered=True,
                                             phase=f"{schedule}[{accumulate - 1}]")
            if self.delta:
                digit = f"$signed({digit})"
            accumulator = f"{self.name}_acc_{row}"
            self.emit(f"logic [{acc_width - 1}:0] {accumulator};")
            if direct:
                # The low digit is always immediately after its high digit.
                # An explicit delay keeps the global phase select off the adder.
                prior = f"{acc_width}'($signed({previous_digit})) << {self.planes}"
                accumulator_active = f"{digit} != 0 || {previous_digit} != 0"
            else:
                prior = (f"{schedule}[{accumulate - 1}] ? {acc_width}'d0 : "
                         f"({accumulator} << {self.planes})")
            self.capture(accumulator, acc_width, f"{acc_width}'({digit}) + ({prior})",
                         active=accumulator_active,
                         phase=f"{schedule}[{accumulate}]" if direct else None)
            # Negative weights use complemented digits. Remove their all-ones
            # bias and the signed input's offset-binary bias after accumulation.
            bias = (8 * weights.count(1) + 7 * weights.count(-1)
                    if signed else 15 * weights.count(-1))
            scaled = f"{self.name}_scaled_{row}"
            corrected = f"{self.name}_corrected_{row}"
            raw = accumulator if self.delta else f"{{1'b0, {accumulator}}}"
            correction = f"$signed({raw})"
            if not self.delta:
                correction += f" - {width}'sd{bias}"
            if self.delta and self.short_tree:
                self.emit(f"wire signed [{width - 1}:0] {corrected} = {correction};")
            else:
                self.emit(f"logic signed [{width - 1}:0] {corrected};")
                self.emit(f"always_ff @(posedge clk) {corrected} <= {correction};")
            total = corrected
            if self.delta:
                total = f"{self.name}_previous_dot_{row}"
                self.emit(f"logic signed [{width - 1}:0] {total};")
                commit = accumulate + cycles - self.short_tree
                changed = f" && {corrected} != 0" if self.ce else ""
                self.emit(f"always_ff @(posedge clk) if (rst) {total} <= '0; "
                          f"else if ({schedule}[{commit}]{changed}) "
                          f"{total} <= {total} + {corrected};")
            self.emit(f"wire signed [{width - 1}:0] {scaled} = {total} >>> {self.shift};")
            lo = f"{width}'sd0" if signed else f"-{width}'sd8"
            hi = 15 if signed else 7
            output = f"{outputs}[{4 * row} +: 4]"
            drive = (f"assign {output} =" if self.short_tree else
                     f"always_ff @(posedge clk) {output} <=")
            self.emit(f"{drive} "
                      f"{scaled} < {lo} ? 4'h{0 if signed else 8:x} : "
                      f"{scaled} > {width}'sd{hi} ? 4'h{hi:x} : {scaled}[3:0];")
        self.emit(f"wire {self.name}_valid = {schedule}[{output_cycle}];")
        return output_cycle, {"unique_chunks": len(patterns), "chunk_uses": sum(consumers.values())}

    def delta_digits(self, data, accept, seen, signed):
        previous = f"{self.name}_previous_input_{self.serial}"
        self.emit(f"logic [3:0] {previous};")
        old = self.signal("effective_previous", 4, f"{seen} ? {previous} : 4'd0")
        sign_mask = " ^ 4'h8" if signed else ""
        new_value = self.signal("ordered_input", 4, data + sign_mask)
        old_value = self.signal("ordered_previous", 4, old + sign_mask)
        update = "1'b1"
        if self.tau:
            diff = f"{self.name}_difference_{self.serial}"
            self.emit(f"wire signed [4:0] {diff} = "
                      f"$signed({{1'b0, {new_value}}}) - $signed({{1'b0, {old_value}}});")
            update = self.signal("changed", 1,
                                 f"{diff} > 5'sd{self.tau} || {diff} < -5'sd{self.tau}")
        if self.ce:
            self.emit(f"always_ff @(posedge clk) if ({accept} && "
                      f"(!{seen} || ({update} && {data} != {old}))) "
                      f"{previous} <= {update} ? {data} : {old};")
        else:
            self.emit(f"always_ff @(posedge clk) if ({accept}) "
                      f"{previous} <= {update} ? {data} : {old};")
        # Subtract each digit with its own sign bit. Their radix-weighted sum
        # is the exact five-bit difference, with no cross-digit borrow.
        digits = []
        for offset in reversed(range(0, 4, self.planes)):
            new_digit = f"{new_value}[{offset} +: {self.planes}]"
            old_digit = f"{old_value}[{offset} +: {self.planes}]"
            address = f"{{{new_digit}, {old_digit}}}"
            difference = "{" + ", ".join(f"{lut}[{address}]" for lut in self.difference_luts) + "}"
            digits.append(self.signal("delta", self.digit_bits,
                                      f"{update} ? {difference} : {self.digit_bits}'d0"))
        return "{" + ", ".join(digits) + "}"


def emit_model(layers, shifts, planes, delta=False, tau=0, ce=False):
    inputs, hidden, outputs = len(layers[0][0]), len(layers[0]), len(layers[1])
    lines = [
        "// Copyright 2026 Vyrgi Rapabel Fevalend",
        "// SPDX-License-Identifier: Apache-2.0",
        "// Generated by rtl_gen/gen_opt.py.",
        "module m2s_core (",
        "  input logic clk, rst, in_valid,",
        f"  input logic [{4 * inputs - 1}:0] in_data,",
        "  output logic out_valid,",
        f"  output logic [{4 * outputs - 1}:0] out_data",
        ");",
        f"  logic [{4 * hidden - 1}:0] hidden;",
    ]
    first = Layer(lines, "l1", layers[0], shifts[0], planes, delta, tau, ce)
    second = Layer(lines, "l2", layers[1], shifts[1], planes, delta, ce=ce)
    latency1, statistics1 = first.build("in_data", "in_valid", "hidden", signed=True)
    latency2, statistics2 = second.build("hidden", "l1_valid", "out_data", signed=False)
    lines.extend(["  assign out_valid = l2_valid;", "endmodule\n"])
    return "\n".join(lines), {
        "input_channels": inputs,
        "output_channels": outputs,
        "latency_cycles": latency1 + 1 + latency2,
        "initiation_interval": 4 // planes,
        "delta_gating": delta,
        "clock_enable": ce,
        "tau": tau,
        "codebooks": [statistics1, statistics2],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bit-planes-per-cycle", "--planes", type=int, choices=(1, 2), default=1)
    parser.add_argument("--delta-gating", action="store_true")
    parser.add_argument("--ce-gating", action="store_true")
    parser.add_argument("--tau", type=int, choices=range(16), default=0)
    parser.add_argument("--weights", type=Path, default=ROOT / "model/weights.json")
    parser.add_argument("--output", type=Path, default=ROOT / "build/opt")
    args = parser.parse_args()
    if args.tau and not args.delta_gating:
        parser.error("--tau requires --delta-gating")
    if args.ce_gating and not args.delta_gating:
        parser.error("--ce-gating requires --delta-gating")
    rtl, metadata = emit_model(*load_weights(ROOT / args.weights), args.bit_planes_per_cycle,
                               args.delta_gating, args.tau, args.ce_gating)
    write_model(ROOT / args.output, rtl, metadata)
    print(f"Codebooks: {metadata['codebooks']}")


if __name__ == "__main__":
    main()
