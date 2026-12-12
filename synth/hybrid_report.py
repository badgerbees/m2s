# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Replay equal trace windows and compare routed Tiny LM backends."""

from hashlib import sha256

from rtl_gen.tiled import compile_tiled
from sim.tiled import verify_tiled
from sim.toggles import count
from .run import BUILD, ROOT, read_json


TRACE_FRAMES = 32
INPUTS = ("clk", "rst", "start", "load_en", "load_addr", "load_data")


def main():
    folder = BUILD / "hybrid_lm"
    demo = ROOT / "examples/tiny_lm"
    trajectory = demo / "trajectory.json"
    baseline = read_json(BUILD / "tiny_lm/m2s_nano20k.json")
    hybrid = read_json(folder / "m2s_nano20k.json")
    digest = sha256(trajectory.read_bytes()).hexdigest()
    if any(item["comparison_trajectory_sha256"] != digest for item in (baseline, hybrid)):
        raise ValueError("Both UART builds must verify the same Tiny LM trajectory")

    reference, core = folder / "tiled_trace", folder / "core"
    compile_tiled(demo / "weights.json", reference, 32, 16)
    cycles = max(item["latency_cycles"] for item in (baseline, hybrid))
    verify_tiled(reference, trajectory, trace_cycles=cycles, limit=TRACE_FRAMES)
    verify_tiled(core, trajectory, trace_cycles=cycles, limit=TRACE_FRAMES)
    off, duration, _, stimulus = count(reference / "activity.vcd", INPUTS, "dut")
    on, hybrid_duration, _, hybrid_stimulus = count(core / "activity.vcd", INPUTS, "dut")
    if not off or duration != hybrid_duration or stimulus != hybrid_stimulus:
        raise ValueError("Activity traces must cover identical input and clock windows")
    reduction = 100 * (off-on) / off

    fields = (
        ("BSRAM blocks", lambda m: f"{m['bsram']} / {m['bsram_total']}"),
        ("LUT4 sites", lambda m: f"{m['lut4']:,} ({100*m['lut4']/m['lut4_total']:.2f}%)"),
        ("Routed Fmax", lambda m: f"{m['fmax_mhz']:.2f} MHz"),
        ("Core clock", lambda m: f"{m['core_hz']/1e6:g} MHz"),
        ("Core cycles/token", lambda m: f"{m['latency_cycles']:,}"),
        ("Core latency/token", lambda m: f"{m['latency_cycles']*1e6/m['core_hz']:.2f} µs"),
        ("Exact UART token replies", lambda m: str(m["verified_uart_tokens"])),
        ("Simulated tokens/sec at 921,600 baud", lambda m: f"{m['uart_tokens_per_second_simulated']:,.1f}"),
    )
    rows = [f"| {label} | {fmt(baseline)} | {fmt(hybrid)} |" for label, fmt in fields]
    rows.extend((f"| DUT VCD bit transitions | {off:,} | {on:,} |",
                 f"| VCD reduction versus tiled | — | {reduction:+.2f}% |"))
    if hybrid.get("input_encoding") == "onehot7":
        schedule = (f"The first projection selects only the old and new columns of changed one-hot tiles. "
                    f"There are at most {hybrid['weight_packets']:,} packet slots per token across both layers, "
                    f"and unused first-layer slots hold the ROM, codebook and lane registers. ")
    else:
        schedule = (f"It omitted {hybrid['skipped_zero_vectors']:,} zero vectors and issued "
                    f"{hybrid['weight_packets']:,} packets across both layers out of {hybrid['dense_packets']:,} dense row tiles. ")
    report = (
        "# M2S Tiny LM on Tang Nano 20K\n\n"
        "Both configurations use the same frozen 180,224-weight causal character MLP.\n\n"
        "| Metric | Tiled | Hybrid |\n|---|---:|---:|\n"
        + "\n".join(rows) + "\n\n"
        f"Hybrid used τ={hybrid['tau']} and pinned {hybrid['pinned_output_rows']} leading output rows in LUTs. "
        + schedule +
        f"Codebook index widths were {hybrid['code_bits'][0]} and {hybrid['code_bits'][1]} bits per four weights. "
        f"The stored packets use {hybrid['packed_weight_bits']:,} logical bits, versus "
        f"{hybrid['direct_sparse_weight_bits']:,} for the same layout with direct encoding.\n\n"
        f"The VCD totals count known DUT bit transitions across {TRACE_FRAMES} consecutive frames. "
        "Idle padding gives both simulations identical stimulus and clock windows. The trace includes RTL clock "
        "transitions. UART throughput includes both serial frames and inference in simulation.\n"
    )
    (folder / "benchmark.md").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
