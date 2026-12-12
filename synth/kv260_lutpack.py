# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Pack compatible logic in an UltraScale+ mapped JSON netlist into LUT6_2 cells."""

import argparse
from collections import defaultdict, deque
from itertools import combinations
import json
from pathlib import Path


def pins(cell, direction):
    return {bit for port, bits in cell["connections"].items()
            if cell["port_directions"][port] == direction for bit in bits if isinstance(bit,int)}


def logic_levels(combinational):
    drivers = {bit:name for name,cell in combinational.items() for bit in pins(cell,"output")}
    successors = defaultdict(list)
    pending = {}
    for name,cell in combinational.items():
        parents = {drivers[bit] for bit in pins(cell,"input") if bit in drivers}
        pending[name] = len(parents)
        for parent in parents:
            successors[parent].append(name)
    levels = {name:0 for name,count in pending.items() if count == 0}
    ready = deque(levels)
    while ready:
        name = ready.popleft()
        for child in successors[name]:
            levels[child] = max(levels.get(child,0), levels[name]+1)
            pending[child] -= 1
            if pending[child] == 0:
                ready.append(child)
    return {name:level for name,level in levels.items() if not pending[name]}


def expand_lut(cell, inputs):
    positions = {bit:index for index,bit in enumerate(inputs)}
    connections = cell["connections"]
    width = int(cell["type"][-1])
    order = [positions[connections[f"I{index}"][0]] for index in range(width)]
    truth = int(cell["parameters"]["INIT"],2)
    result = 0
    for address in range(32):
        original = sum(((address >> physical)&1) << logical for logical,physical in enumerate(order))
        result |= ((truth >> original)&1) << address
    return result


def pack_luts(cells):
    combinational = {name:cell for name,cell in cells.items()
                     if cell["type"].startswith(("LUT","CARRY","MUXF","INV"))}
    levels = logic_levels(combinational)
    reserved = {bit for cell in combinational.values()
                if cell["type"].startswith(("MUXF","CARRY")) for bit in pins(cell,"input")}
    candidates = {}
    groups = defaultdict(list)
    for name,cell in combinational.items():
        if (name not in levels or cell["type"] not in ("LUT2","LUT3","LUT4","LUT5") or
                pins(cell,"output") & reserved):
            continue
        inputs = pins(cell,"input")
        if len(inputs) != int(cell["type"][-1]) or set(cell["parameters"]["INIT"]) - {"0","1"}:
            continue
        candidates[name] = inputs
        for shared in combinations(sorted(inputs),2):
            groups[levels[name],shared].append(name)

    used = set()
    audit = []
    for group in sorted(groups.values(),key=len):
        for index,low in enumerate(group):
            if low in used:
                continue
            for high in group[index+1:]:
                inputs = sorted(candidates[low] | candidates[high])
                if high in used or len(inputs) > 5:
                    continue
                first,second = cells[low],cells[high]
                init = (expand_lut(second,inputs) << 32) | expand_lut(first,inputs)
                physical = inputs + ["0"]*(5-len(inputs)) + ["1"]
                for offset,source in ((0,first),(32,second)):
                    original = int(source["parameters"]["INIT"],2)
                    for address in range(32):
                        values = {bit:(address>>position)&1 for position,bit in enumerate(inputs)}
                        index_in = sum(values[source["connections"][f"I{i}"][0]] << i
                                       for i in range(int(source["type"][-1])))
                        if (init>>(offset+address))&1 != (original>>index_in)&1:
                            raise ValueError(f"Packed truth table differs for {low} and {high}")
                connections = {f"I{i}":[bit] for i,bit in enumerate(physical)}
                directions = dict.fromkeys(connections,"input")
                connections.update(O5=first["connections"]["O"],O6=second["connections"]["O"])
                directions.update(O5="output",O6="output")
                cells[low] = {**first,"type":"LUT6_2","connections":connections,
                              "port_directions":directions,"parameters":{"INIT":f"{init:064b}"}}
                del cells[high]
                used.update((low,high))
                audit.append({"o5":low,"o6":high,"shared_level":levels[low],"inputs":inputs})
                break
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--audit",type=Path,required=True)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("Use a separate output netlist")
    with args.source.open() as stream:
        design = json.load(stream)
    modules = design["modules"]
    if "LUT6_2" not in modules:
        raise ValueError("The mapped design is missing the UltraScale+ LUT6_2 primitive")
    audit = pack_luts(modules["m2s_kv260_top"]["cells"])
    with args.output.open("w",encoding="utf-8") as stream:
        json.dump(design,stream,separators=(",",":"))
    args.audit.write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    print(f"Packed {len(audit):,} LUT pairs and checked {64*len(audit):,} truth-table entries")


if __name__ == "__main__":
    main()
