# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Check KV260 memory feasibility and measure full-context AXI inference cycles."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256

from m2s.codegen_kv260 import DEVICE, compile_kv260_bpe
from sim.kv260 import verify_kv260
from synth.kv260 import BASELINE, BPE, OUT, shared_results, synthesize, verified
from synth.run import read_json


URAM_BLOCKS, BRAM_BLOCKS = 64, 144
URAM_BITS, BRAM_BITS = 288*1024, 36*1024
KV260_BLOCK_BITS = URAM_BLOCKS*URAM_BITS + BRAM_BLOCKS*BRAM_BITS


@dataclass(frozen=True)
class Profile:
    label: str
    width: int
    layers: int
    heads: int
    vocab: int
    context: int = 512

    @property
    def cache_bits(self):
        return 2*self.layers*self.width*self.context*8


PROFILES = (
    Profile("1 · Byte/char",512,6,8,256),
    Profile("2 · Compact BPE",384,4,6,2048),
    Profile("3 · Larger BPE",512,6,8,4096),
)


def benchmark_compact(profile):
    trajectory = BPE/"trajectory.json.gz"
    weights = BPE/"weights.json"
    checkpoint = read_json(weights)
    metrics = read_json(BPE/"metrics.json")
    shape = (checkpoint["width"],len(checkpoint["layers"]),checkpoint["heads"],
             checkpoint["vocabulary_size"],checkpoint["max_seq"])
    if shape != (profile.width,profile.layers,profile.heads,profile.vocab,profile.context):
        raise ValueError("The frozen compact checkpoint does not match Profile 2")
    for file in (weights,trajectory):
        payload = file.read_bytes()
        if file.suffix == ".json":
            payload = payload.replace(b"\r\n",b"\n")
        if sha256(payload).hexdigest() != metrics["fixture_sha256"][file.name]:
            raise ValueError(f"The frozen Profile 2 fixture {file.name} has changed")

    build = OUT/"sweep"/"compact"
    compile_kv260_bpe(checkpoint,build)
    with ThreadPoolExecutor(max_workers=2) as pool:
        sim = pool.submit(verify_kv260,build,trajectory)
        mapping = pool.submit(synthesize,"bpe",build=build)
        sim.result()
        resources = mapping.result()
    checks = verified(build,trajectory)
    if (checks["rtl"] != resources["rtl"] or checks["prompts"] != metrics["completion_prompts"]
            or checks["completion_tokens"] != metrics["generated_tokens"]
            or resources["lanes"] != 512 or checks["context_cycles"]["tokens"] != profile.context):
        raise RuntimeError("Profile 2 simulation and synthesis must cover the same 512-lane build")
    return checks,resources


def write_report(results, shared=None):
    resource_rows = [
        "| Profile | Width / layers / heads / vocab / context | Int8 K/V bits | URAM288 | BRAM36 equivalents | LUT6 | RTL parity |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    cycle_rows = [
        "| Profile | Cycles at pos 1 | Cycles at pos 256 | Uniform mean cycles | Cycles at pos 512 | Held-out mean cycles |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    rate_rows = [
        "| Profile | Workload | Projected steps/s at 200 MHz | Projected steps/s at 250 MHz |",
        "|---|---|---:|---:|",
    ]
    for profile in PROFILES:
        label = profile.label
        dims = f"{profile.width} / {profile.layers} / {profile.heads} / {profile.vocab:,} / {profile.context}"
        row = f"| {label} | {dims} | {profile.cache_bits:,}"
        if profile not in results:
            shortfall = profile.cache_bits-KV260_BLOCK_BITS
            resource_rows.append(f"{row} | — | — | — | Cache exceeds block memory by {shortfall:,} bits |")
            cycle_rows.append(f"| {label} | — | — | — | — | — |")
            rate_rows.append(f"| {label} | Exceeds block memory | — | — |")
            continue
        checks,resources = results[profile]
        cells = resources["cells"]
        uram = cells.get("URAM288",0)+cells.get("URAM288_BASE",0)
        resource_rows.append(
            f"{row} | {uram} / {URAM_BLOCKS} | {resources['bram36_equivalent']:g} / {BRAM_BLOCKS} | "
            f"{cells['LUT6']:,} | {checks['logits']:,} logits and {checks['frames']:,} token IDs matched |")
        context = checks["context_cycles"]
        positions = context["at_positions"]
        mean = context["total"]/context["tokens"]
        held_out_mean = checks["completion_cycles"]/checks["completion_tokens"]
        cycle_rows.append(
            f"| {label} | {positions['1']:,} | {positions['256']:,} | "
            f"{mean:,.1f} | {positions['512']:,} | {held_out_mean:,.1f} |")
        for workload,cycles in (
            ("Position 1",positions["1"]),("Position 256",positions["256"]),
            ("Uniform positions 1–512",mean),("Position 512",positions["512"]),
            ("Held-out greedy completions",held_out_mean),
        ):
            rate_rows.append(f"| {label} | {workload} | {200_000_000/cycles:,.0f} | {250_000_000/cycles:,.0f} |")

    lines = [
        "# KV260 workload sensitivity sweep",
        f"Kria KV260 part `{DEVICE}`, 512-lane M2S hybrid backend, zero external DDR for the measured profile. "
        f"Lamb Labs publishes **{BASELINE:,} FPGA token steps/s** for Little Lamb. Its public description leaves "
        "the tokenizer, context distribution and fabric clock unspecified. [Lamb Labs](https://lamb-labs.com/)",
        "## Memory feasibility and mapped utilization",
        "\n".join(resource_rows),
        "The existing cache stores one full-width int8 key and value per layer and position. Its size is "
        f"`2 × layers × width × context × 8` bits. The KV260 has {KV260_BLOCK_BITS:,} nominal bits across "
        f"{URAM_BLOCKS} URAM288 and {BRAM_BLOCKS} BRAM36 blocks. Both six-layer profiles exceed that budget "
        "with K/V alone, even when both memory types are pooled and all capacity is assigned to the cache. "
        "Profiles 1 and 3 stopped at memory preflight. "
        "[AMD K26 programmable logic specifications]"
        "(https://docs.amd.com/r/en-US/ds987-k26-som/Programmable-Logic)",
        "## Measured cycles per token",
        "\n".join(cycle_rows),
        "Positions are one-based. Position 1 attends to one token and position 512 attends to all 512 tokens. "
        "Verilator measures the frozen PyTorch fixture, including 32 held-out prompts and a separate full-cache replay. "
        "The uniform mean uses every token in that replay. The held-out completion rows use only greedy generation. "
        "The counts include the AXI input and output handshakes and exclude injected backpressure.",
        "## Clock projections",
        "\n".join(rate_rows),
        "KV260 throughput divides assumed fabric clocks by cycle-accurate Verilator counts. Resource counts "
        "come from `yosys synth_xilinx -family xcup -uram`. KV260 timing closure and on-board throughput remain "
        "unverified. The Tang Nano 20K results use timing closed after place-and-route. "
        "[Tang Nano 20K post-route benchmark](../tiny_transformer/benchmark.md)",
    ]
    if shared is not None:
        shared_rows = [
            "| Mode | URAM288 | BRAM36 equivalents | LUT6 | Cycles at pos 1 | Mean cycles | Cycles at pos 95 | 200 MHz tokens/s | 250 MHz tokens/s |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for mode,(sim,resources,_) in shared.items():
            context = sim["context_cycles"]
            pos = context["at_positions"]
            mean = context["total"]/context["tokens"]
            shared_rows.append(
                f"| {mode} | {resources['cells']['URAM288']} / 64 | {resources['bram36_equivalent']:g} / 144 | "
                f"{resources['cells']['LUT6']:,} | {pos['1']:,} | {mean:,.1f} | {pos['95']:,} | "
                f"{200e6/mean:,.0f} | {250e6/mean:,.0f} |")
        lines.extend((
            "## Shared 5M, 96-token workload",
            "The `shared_5m` profile executes six width-512 layers with eight heads and a 1,536-channel FFN. "
            "It has 4,915,200 unique ternary parameters through weight sharing, a 2,048-token BPE vocabulary, and "
            "a 96-token int8 cache. Each mode passed both full-context Verilator replays against PyTorch. "
            "See the [shared-profile report](shared_5m/benchmark.md) for exact parity totals, switching activity, and initialization.",
            "\n".join(shared_rows),
        ))
    content = "\n\n".join(lines)+"\n"
    (OUT/"workload_sweep.md").write_text(content,encoding="utf-8")
    print(content,end="")


def main():
    results = {}
    for profile in PROFILES:
        if profile.cache_bits > KV260_BLOCK_BITS:
            print(f"{profile.label} exceeds KV260 block memory before weights",flush=True)
        else:
            results[profile] = benchmark_compact(profile)
    write_report(results,shared_results())


if __name__ == "__main__":
    main()
