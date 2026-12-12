# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Synthesize and compare the two verified KV260 AXI cores."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from m2s.codegen_kv260 import DEVICE, SHARED_HYBRID_LANES, SOURCES, TOP, compile_kv260_5m, LEGACY_SHARED_5M, SHARED_5M, shared_5m_weight_hashes
from sim.kv260 import fingerprint, verify_kv260
from .run import BUILD, ROOT, read_json, run


OUT = BUILD/"kv260_transformer"
DEMO = ROOT/"examples/kv260_transformer"
BPE = DEMO/"bpe"
SHARED = DEMO/"shared_5m"
SHARED_OUT = OUT/"shared_5m"
SHARED_BASELINE_BUILD = SHARED_OUT/"hybrid"
SHARED_HYBRID_BUILD = SHARED_OUT/"hybrid-2048"
MODES = ("tiled","hybrid")
BASELINE = 12000
SHARED_5M_BASELINES = """## Reference comparison

| System | Decode rate | Power and measurement scope |
|---|---:|---|
| M2S `shared_5m` on KV260 | 13,412 tokens/s calculated at 125 MHz from Verilator cycles. Post-route internal fabric closed (OOC core, not yet on-board). | 2.764 W estimated on-chip SAIF core power (7.7% net toggle coverage), yielding an estimated 4,852 tokens/J. |
| Unoptimized single-thread FP32 PyTorch reference, same checkpoint | 343 tokens/s measured on an i9-14900HX | Power unreported. [CPU benchmark](../../cpu_baseline/benchmark.md) |
| Lamb Labs KV260, architectural reference | 12,000 FPGA token steps/s reported on a physical KV260 | [Published throughput](https://lamb-labs.com/) |

`shared_5m` targets the same architectural envelope as the external reference: a sub-5M model with a 96-token context and zero external DRAM reads during decode on `xck26`. The checkpoints differ, and topology, token definitions, and workload may differ. The CPU row measures this FP32 reference implementation only."""


def verified(build,trajectory=DEMO/"trajectory.json"):
    checks = read_json(build/"verified.json")
    digest = sha256(trajectory.read_bytes()).hexdigest()
    if checks["trajectory_sha256"] != digest or checks["rtl"] != fingerprint(build):
        raise ValueError(f"Verilator results in {build} do not match the benchmark inputs")
    return checks


def synthesize(mode, *, build=None):
    build = OUT/mode if build is None else build
    meta = read_json(build/"rtl.json")
    shared = meta.get("model_type") in (SHARED_5M, LEGACY_SHARED_5M)
    bpe = mode == "bpe" or shared
    rtl = fingerprint(build) if bpe else verified(build)["rtl"]
    if meta["mode"] != ("hybrid" if mode == "bpe" else mode) or meta["device"] != DEVICE:
        raise ValueError("Expected the requested KV260 variant")
    command = f"read_verilog -sv {' '.join(meta.get('sources',SOURCES))}; synth_xilinx -family xcup -top {TOP} "
    command += "-flatten -uram -noiopad -noclkbuf"
    if shared and meta["lanes"] == 2048:
        command += " -widemux 5; setattr -mod -unset keep_hierarchy m2s_kv260_trit5; flatten"
    command += "; check -assert; write_json mapped.json"
    if bpe:
        # Keep the multi-megabyte ROM and technology-mapping logs off a host bind mount.
        with TemporaryDirectory(prefix="m2s-kv260-map-") as directory:
            working = Path(directory)
            for source in (*meta["sources"],*meta["memories"]):
                copyfile(build/source,working/source)
            try:
                run(["yosys","-p",command],working/"yosys.log",cwd=working)
                copyfile(working/"mapped.json",build/"mapped.json")
            finally:
                copyfile(working/"yosys.log",build/"yosys.log")
    else:
        run(["yosys","-p",command],build/"yosys.log",cwd=build)
    design = read_json(build/"mapped.json")
    cells = design["modules"][TOP]["cells"]
    counts = Counter(cell["type"] for cell in cells.values())
    bank_names = ("folded.cache",) if shared else ("keys","values")
    banks = {f"head{head}_{kind}":sum(name.startswith(f"attention.head[{head}].{kind}.")
                                   and cell["type"] == "URAM288" for name,cell in cells.items())
             for head in range(meta["heads"]) for kind in bank_names}
    if not all(banks.values()):
        raise RuntimeError(f"KV260 cache must map to dedicated UltraRAM banks per head, got {banks}")
    if counts["LUT6"] == 0 or counts["CARRY8"] == 0:
        raise RuntimeError("Missing the native LUT6 or CARRY8 projection cells")
    stats = {**meta,"rtl":rtl,"yosys":design.get("creator"),
             "lut_cells":sum(counts[f"LUT{i}"] for i in range(1,7)),
             "bram36_equivalent":counts["RAMB36E2"]+counts["RAMB18E2"]/2,
             "kv_uram_banks":banks,"cells":dict(counts)}
    if (stats["lut_cells"] > 117120 or stats["bram36_equivalent"] > 144 or
            counts["URAM288"]+counts["URAM288_BASE"] > 64):
        raise RuntimeError(f"KV260 mapping exceeds the fabric budget with {stats['lut_cells']:,} LUT cells, "
                           f"{stats['bram36_equivalent']:g} BRAM36 equivalents and {counts['URAM288']} URAM288s")
    if shared and meta["lanes"] >= 1024:
        pinned = Counter(cell["type"] for name,cell in cells.items()
                         if name.startswith(("wide.pins.pinned_","streaming.pins.pinned_")))
        stats["pinned_lut6"] = pinned["LUT6"]
        stats["pinned_luts"] = sum(pinned[f"LUT{i}"] for i in range(1,7))
        if meta["lanes"] == 2048:
            stats["dsp_four12"] = sum(cell["type"] == "DSP48E2" and
                                      cell["parameters"].get("USE_SIMD") == "FOUR12" for cell in cells.values())
            if stats["dsp_four12"] != 256 or counts["DSP48E2"] > 1248:
                raise RuntimeError("Expected two native quad-12-bit DSP stages for each of the 128 rows")
        lut6_limit = 75000 if meta["lanes"] == 2048 else 65000
        if not stats["pinned_luts"] or stats["bram36_equivalent"] > 140 or counts["LUT6"] >= lut6_limit:
            raise RuntimeError(f"Wide hybrid mapped {stats['pinned_luts']} pinned LUTs, "
                               f"{stats['bram36_equivalent']:g} BRAM36 equivalents and {counts['LUT6']} LUT6s")
    (build/"resources.json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf-8")
    return stats


def report():
    measured = read_json(DEMO/"metrics.json")
    sim = [verified(OUT/mode) for mode in MODES]
    maps = [read_json(OUT/mode/"resources.json") for mode in MODES]
    if any(resource["rtl"] != checks["rtl"] for resource,checks in zip(maps,sim)):
        raise ValueError("Synthesis metrics do not match the verified RTL")
    if any(checks["completion_tokens"] != measured["generated_characters"] for checks in sim):
        raise ValueError("Completion token counts disagree with the PyTorch evaluation")
    # The slower maximum in the real completion suite fits every token in the
    # shared trace. Padding keeps the clocks and AXI inputs identical.
    window = max(checks["max_completion_token_cycles"] for checks in sim)+4
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(verify_kv260,OUT/mode,DEMO/"trajectory.json",trace_window=window) for mode in MODES]
        trace = [job.result() for job in jobs]
    if trace[0]["stimulus"] != trace[1]["stimulus"] or trace[0]["trace_duration"] != trace[1]["trace_duration"]:
        raise RuntimeError("RTL activity must be compared under identical timed AXI inputs")
    reduction = 100*(1-trace[1]["transitions"]/trace[0]["transitions"])
    rows = [
        "| Metric | PyTorch integer reference | Tiled | Hybrid |",
        "|---|---:|---:|---:|",
    ]

    def row(label, reference, values):
        rows.append(f"| {label} | {reference} | {values[0]} | {values[1]} |")

    exact = f"{measured['completion_exact_matches']} / {measured['completion_prompts']}"
    row("Exact held-out continuations (64 character tokens)",exact,[exact]*2)
    row("Validation perplexity (teacher-forced)",f"{measured['validation_perplexity']:.3f}",["—"]*2)
    row("Validation next-character accuracy",f"{measured['validation_next_token_accuracy']:.2%}",["—"]*2)
    row("Bit-exact logits","Reference",[f"{s['logits']:,} / {s['logits']:,}" for s in sim])
    row("Bit-exact AXI token replies","Reference",[f"{s['frames']:,} / {s['frames']:,}" for s in sim])
    row("Generated-text parity","Reference",[f"{s['prompts']} / {s['prompts']} prompts" for s in sim])
    row("Ternary product lanes","—",[m["lanes"] for m in maps])
    row("Main projection ROM bits","—",[f"{m['weight_rom_bits']:,}" for m in maps])
    row("LUT1–LUT6 cells (117,120 sites available)","—",[f"{m['lut_cells']:,}" for m in maps])
    for cell in ("LUT6","CARRY8","CARRY4","FDRE","DSP48E2","RAMB36E2","RAMB18E2","URAM288"):
        row(cell,"—",[f"{m['cells'].get(cell,0):,}" for m in maps])
    row("BRAM36-equivalent blocks","—",[f"{m['bram36_equivalent']:g} / 144" for m in maps])
    row("URAM dedicated KV banks","—",[f"{sum(m['kv_uram_banks'].values())} / 64" for m in maps])
    averages = [s["completion_cycles"]/s["completion_tokens"] for s in sim]
    row("Mean cycles per generated token","—",[f"{n:,.1f}" for n in averages])
    row("Worst observed cycles at context 512","—",[f"{s['max_context_token_cycles']:,}" for s in sim])
    row("Traced RTL bit transitions","—",[f"{s['transitions']:,}" for s in trace])
    row("RTL transition reduction vs. tiled","—",["—",f"{reduction:+.2f}%"])
    for freq in (200,250):
        row(f"Projected latency at {freq} MHz (µs/token)","—",[f"{n/freq:.2f}" for n in averages])
        rates = [freq*1e6/n for n in averages]
        row(f"Projected character tokens/s at {freq} MHz","—",[f"{rate:,.0f}" for rate in rates])
        row(f"Numeric ratio to published 12,000 steps/s at {freq} MHz","—",
            [f"{rate/BASELINE:.2f}×" for rate in rates])
        row(f"Projected character tokens/s at context 512 and {freq} MHz","—",
            [f"{freq*1e6/s['max_context_token_cycles']:,.0f}" for s in sim])
    row("Measured PyTorch character tokens/s, batch 32, incl. prefill",
        f"{measured['generated_characters']/measured['pytorch_decode_seconds_batched']:,.0f}",["—"]*2)

    prose = [
        "# KV260 causal Transformer benchmark",
        f"Part `{DEVICE}`, AXI4-Stream, zero external DDR. The checkpoint has "
        f"{maps[0]['ternary_weights']:,} ternary projection weights, two 64-channel blocks, four 16-channel "
        "attention heads, 128-channel FFNs and a 512-token int8 KV cache. The validation corpus is "
        "lowercased WikiText-2 raw v1, using a fixed 64-character vocabulary. The QAT run used "
        f"{measured['steps']:,} training steps and the validation perplexity covers "
        f"{measured['eval_tokens']:,} teacher-forced targets. "
        f"[Pinned corpus](https://huggingface.co/datasets/Salesforce/wikitext/tree/{measured['revision']}/wikitext-2-raw-v1)",
        "\n".join(rows),
        "Verilator checks 32 held-out 32-character prompts and greedily generates 64 characters "
        "per prompt by feeding back each hardware argmax. It also checks a separate 512-entry cache task "
        "and stalled AXI output stability. Equality covers all logits from these runs. "
        "The full teacher-forced validation perplexity is computed in PyTorch. "
        "Equivalent completion accuracy here means both backends reproduce the same generated strings, "
        "including the same misses against the held-out continuation.",
        "Decode throughput uses the mean simulated handshake-to-handshake cycles over "
        "2,048 generated tokens. It excludes prompt prefill and deliberately injected backpressure. "
        "Both VCD runs use the first full prompt and completion with identical timed inputs and idle padding. "
        "Signal transitions are counted on distinct VCD identifiers across the traced RTL hierarchy. "
        "Board power requires a hardware measurement.",
        f"Synthesis uses `{maps[0]['yosys']}` with `synth_xilinx -family xcup -uram`. "
        "Resource counts are mapped primitives. The 200 and 250 MHz columns are cycle-based projections. "
        "Place-and-route, hardware timing closure, and physical AXI throughput are unverified. "
        "Lamb Labs quotes 12,000 FPGA token steps/s for Little Lamb. A like-for-like speed comparison "
        "requires a common model, token vocabulary and task on both systems. "
        "[Lamb Labs](https://lamb-labs.com/) · "
        "[AMD K26 programmable logic specifications](https://docs.amd.com/r/en-US/ds987-k26-som/Programmable-Logic)",
        "## Held-out completions",
    ]
    for sample in measured["samples"]:
        prompt, generated = (sample[k].replace("\n","\\n") for k in ("prompt","generated"))
        prose.append(f"```text\nPrompt     {prompt}\nGenerated  {generated}\n```")
    content = "\n\n".join(prose)+"\n"
    (OUT/"character-benchmark.md").write_text(content,encoding="utf-8")
    print(content,end="")


def bpe_report():
    build = OUT/"bpe"
    trajectory = BPE/"trajectory.json.gz"
    measured = read_json(BPE/"metrics.json")
    for name in ("weights.json","tokenizer.json","trajectory.json.gz"):
        data = (BPE/name).read_bytes()
        digest = sha256(data.replace(b"\r\n",b"\n") if name.endswith(".json") else data).hexdigest()
        if digest != measured["fixture_sha256"][name]:
            raise ValueError(f"BPE benchmark fixture {name} has changed since evaluation")
    resources = read_json(build/"resources.json")
    sim = verified(build,trajectory)
    if (sim["rtl"] != resources["rtl"] or sim["prompts"] != 32
            or sim["completion_tokens"] != measured["generated_tokens"]):
        raise ValueError("BPE compilation, reference and generated-token counts disagree")
    trace = read_json(build/"activity.json")
    if (trace["frames"] != 16 or trace["rtl"] != sim["rtl"]
            or trace["trajectory_sha256"] != sim["trajectory_sha256"]):
        raise ValueError("BPE trace does not match the first 16 tokens of the verified build")
    cycle_mean = sim["completion_cycles"]/sim["completion_tokens"]
    worst = sim["max_context_token_cycles"]
    chars_per_token = measured["generated_characters"]/sim["completion_tokens"]
    cell = resources["cells"]
    rows = [
        "| Metric | Result |",
        "|---|---:|",
        f"| Validation subword perplexity | {measured['perplexity']:.3f} |",
        f"| Exact 48-token held-out continuations | {measured['completion_exact_matches']} / 32 |",
        f"| Bit-exact logits and AXI replies | {sim['logits']:,} / {sim['logits']:,} logits, "
        f"{sim['frames']:,} / {sim['frames']:,} replies |",
        f"| Generated text parity | {sim['prompts']} / {sim['prompts']} prompts |",
        f"| LUT6 primitives | {cell['LUT6']:,} |",
        f"| LUT1–LUT6 cells | {resources['lut_cells']:,} / 117,120 |",
        f"| CARRY8 / FDRE / DSP48E2 | {cell['CARRY8']:,} / {cell['FDRE']:,} / {cell.get('DSP48E2',0):,} |",
        f"| BRAM36 equivalents | {resources['bram36_equivalent']:g} / 144 |",
        f"| URAM288 blocks | {cell['URAM288']} / 64 |",
        f"| Cycles per generated subword, mean / worst at context 512 | {cycle_mean:,.1f} / {worst:,} |",
        f"| Decoded character equivalents per subword | {chars_per_token:.3f} |",
        f"| RTL bit transitions, first {trace['frames']} AXI input tokens | {trace['transitions']:,} |",
        "",
        "| Throughput projected from RTL cycles | 200 MHz | 250 MHz |",
        "|---|---:|---:|",
    ]
    rates = [freq*1e6/cycle_mean for freq in (200,250)]
    metrics = [
        ("True BPE subwords/s",rates),
        ("Decoded character equivalents/s",[rate*chars_per_token for rate in rates]),
        ("True BPE subwords/s at context 512",[freq*1e6/worst for freq in (200,250)]),
        ("Numeric ratio to 12,000 FPGA token steps/s",[rate/BASELINE for rate in rates]),
        ("Mean latency in µs per subword",[cycle_mean/freq for freq in (200,250)]),
    ]
    for name,values in metrics:
        fmt = ",.2f" if name.startswith(("Numeric","Mean")) else ",.0f"
        rows.append(f"| {name} | {format(values[0],fmt)} | {format(values[1],fmt)} |")
    paragraphs = [
        "# Kria KV260 TinyStories BPE benchmark",
        "The hybrid configuration uses width 384, four layers, six 64-channel attention heads, "
        "a 96-channel FFN, a tied rank-64 embedding and output table, and a 2,048-token byte-level BPE "
        "vocabulary. The 512-token int8 KV cache and frozen weight ROM stay on chip. "
        f"The checkpoint has {resources['ternary_weights']:,} ternary weights and was trained for "
        f"{measured['steps']:,} QAT steps on TinyStories V2 GPT-4. "
        f"[Pinned TinyStories corpus](https://huggingface.co/datasets/roneneldan/TinyStories/tree/{measured['revision']})",
        "\n".join(rows),
        f"Verilator feeds the hardware greedy token back after each of 32 held-out prompts and checks "
        f"all 2,048 int16 logits per reply. The completion rate uses {sim['completion_tokens']:,} "
        f"generated BPE tokens, including {measured['generated_characters']:,} decoded Unicode characters "
        "with special tokens omitted from the character count. It excludes prompt prefill and "
        "injected output backpressure. The VCD uses the first 16 input tokens from the first task and "
        "counts distinct traced signal-bit transitions through four levels of hierarchy.",
        f"KV260 uses Verilator cycle counts and `{resources['yosys']}` UltraScale+ synthesis. "
        "The open-source throughput table uses assumed clocks at 200 and 250 MHz. "
        "The Tang Nano 20K Tiny Transformer numbers come from completed place-and-route. "
        "[Tang Nano post-route benchmark](../tiny_transformer/benchmark.md)",
        "Lamb Labs publishes 12,000 FPGA token steps/s for its Little Lamb KV260 demo. "
        "Its public description identifies the checkpoint as Little Lamb and leaves its tokenizer and "
        "held-out workload unspecified. This table compares rates numerically. A like-for-like result requires a shared tokenizer, "
        "checkpoint, workload and physical measurement. [Little Lamb demo description](https://lamb-labs.com/)",
        "Several held-out samples contain related sentences about the same characters. Other samples "
        "repeat phrases or lose narrative continuity. The exact-match row measures reproduction of the "
        "48-token reference continuation.",
        "## Held-out decoded completions",
    ]
    for sample in measured["samples"]:
        paragraphs.append(f"```text\nPrompt     {sample['prompt']}\nCompletion {sample['generated']}\n```")
    from scripts.run_kv260_vivado import render_section
    if vivado := render_section("bpe",OUT/"benchmark.md"):
        paragraphs.insert(1,vivado)
    content = "\n\n".join(paragraphs)+"\n"
    (OUT/"benchmark.md").write_text(content,encoding="utf-8")
    print(content,end="")


def shared_results(modes=MODES, *, hybrid_build=SHARED_HYBRID_BUILD):
    trajectory = SHARED/"trajectory.json.gz"
    fixture = read_json(SHARED/"metrics.json")["fixture_sha256"]
    for name,digest in fixture.items():
        data = (SHARED/name).read_bytes()
        if name.endswith(".json"):
            data = data.replace(b"\r\n",b"\n")
        hashes = shared_5m_weight_hashes(data) if name == "weights.json" else {sha256(data).hexdigest()}
        if digest not in hashes:
            raise ValueError(f"Shared profile fixture {name} has changed")
    results = {}
    for mode in modes:
        build = hybrid_build if mode == "hybrid" else SHARED_OUT/mode
        sim = verified(build,trajectory)
        resources = read_json(build/"resources.json")
        activity = read_json(build/"activity.json")
        if (resources["rtl"] != sim["rtl"] or resources["mode"] != mode
                or activity["rtl"] != sim["rtl"] or activity["frames"] != 1
                or activity["trajectory_sha256"] != sim["trajectory_sha256"]
                or sim["context_cycles"]["tokens"] != 96 or sim["frames"] != 192):
            raise ValueError(f"Shared {mode} results do not cover the frozen 96-token sequences")
        results[mode] = sim,resources,activity
    return results


def shared_report(modes=MODES, *, hybrid_build=SHARED_HYBRID_BUILD):
    results = shared_results(modes,hybrid_build=hybrid_build)
    if hybrid_build != SHARED_BASELINE_BUILD and (SHARED_BASELINE_BUILD/"resources.json").is_file():
        previous = shared_results(("hybrid",),hybrid_build=SHARED_BASELINE_BUILD)["hybrid"]
        results = {mode:result for mode,result in results.items() if mode != "hybrid"} | {
            "hybrid (prior)":previous,"hybrid":results["hybrid"],
        }
    model = read_json(SHARED/"metrics.json")
    rows = [
        "| Mode | Lanes | URAM288 | BRAM36 equivalents | LUT6 | All LUT cells | DSP48E2 | Cycles at pos 1 | Mean cycles | Cycles at pos 95 | Cycles at pos 96 | SAIF bit transitions |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    throughput = [
        "| Mode | Pos 1 at 200 MHz (tokens/s) | Pos 1 at 250 MHz (tokens/s) | Mean at 200 MHz (tokens/s) | Mean at 250 MHz (tokens/s) | Pos 96 at 200 MHz | Pos 96 at 250 MHz |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    parity = []
    for mode,(sim,resources,activity) in results.items():
        cycles = sim["context_cycles"]
        mean = cycles["total"]/cycles["tokens"]
        pos = cycles["at_positions"]
        cells = resources["cells"]
        rows.append(f"| {mode} | {resources['lanes']:,} | {cells['URAM288']} / 64 | {resources['bram36_equivalent']:g} / 144 | "
                    f"{cells['LUT6']:,} | {resources['lut_cells']:,} | {cells.get('DSP48E2',0):,} | "
                    f"{pos['1']:,} | {mean:,.1f} | {pos['95']:,} | {pos['96']:,} | "
                    f"{activity['transitions']:,} |")
        throughput.append(f"| {mode} | {200e6/pos['1']:,.0f} | {250e6/pos['1']:,.0f} | "
                          f"{200e6/mean:,.0f} | {250e6/mean:,.0f} | "
                          f"{200e6/pos['96']:,.0f} | {250e6/pos['96']:,.0f} |")
        parity.append(f"{mode} matched {sim['logits']:,} logits and {sim['frames']:,} greedy replies")
    hybrid = results.get("hybrid")
    pinned_note = ""
    if hybrid and hybrid[1].get("pinned_attention_weights"):
        stats = hybrid[1]
        pinned_note = (f" The 2,048-lane hybrid uses five trits per byte and reads 45 trits per 72-bit bank port. "
                       f"It maps {stats['pinned_attention_weights']:,} attention and {stats['pinned_ffn_weights']:,} "
                       f"FFN coefficients into {stats['pinned_luts']:,} dedicated LUT cells. "
                       "These are the first input tiles of each row group. The other attention tiles still read on-chip RAM. "
                       f"The projection reduction uses {stats['dsp_four12']:,} DSP48E2 slices in FOUR12 mode. "
                       "Consecutive row groups issue continuously and projection activations pass through registers. "
                       "Key scoring overlaps the V projection. The DSP divider retains signed remainders. "
                       "The checkpoint has no RMSNorm operator. "
                       "All 3,145,728 attention coefficients would occupy at least 78,644 LUT6 truth tables "
                       "with fixed five-trit packing, before decoding or computation.")
    elif hybrid and hybrid[1].get("pinned_ffn_weights"):
        stats = hybrid[1]
        pinned_note = (f" The hybrid maps {stats['pinned_ffn_weights']:,} shared FFN coefficients "
                       f"into {stats['pinned_luts']:,} dedicated LUT cells including {stats['pinned_lut6']:,} LUT6s. "
                       "It issues each pinned tile alongside the first memory fetch and overlaps FFN prefetch "
                       "with the preceding row group's writeback across all six layer passes.")
    paragraphs = [
        "# Flagship shared_5m KV260 benchmark",
        "M2S's flagship `shared_5m` is a compact proof-of-concept, 4.92M-parameter weight-shared ternary LM with a 96-token context "
        "and zero external DRAM reads during decode. It has 4,915,200 unique ternary parameters, six layer executions, width 512, "
        "eight heads, a 1,536-channel FFN, a tied rank-64 embedding and vocabulary projection, and 2,048 BPE tokens. "
        "Each consecutive layer pair shares its attention weights. All six layers share the FFN. "
        "The int8 KV cache keeps separate state for all six layers and 96 positions.",
        "Tiled uses direct ternary packing. Hybrid reads codebook packets from on-chip BRAM and UltraRAM banks."
        + pinned_note + " "
        "The 2,048-lane core loads its BRAM and UltraRAM weight banks once over AXI after reset. The other cores "
        "initialize their BRAM weight pages in configuration and load the remaining weights over AXI. "
        "Inference uses resident weights and "
        "cache with zero external DDR reads. [AMD UltraRAM initialization]"
        "(https://docs.amd.com/r/en-US/ug573-ultrascale-memory-resources/UltraRAM-Key-Features)",
        f"The original {model['steps']:,}-step checkpoint scored {model['perplexity']:.2f} PPL on the legacy validation "
        "prefix windows. The throughput harness checks two full 96-token sequences with greedy feedback. "
        f"{' and '.join(parity).capitalize()}.",
        "\n".join(rows),
        "\n".join(throughput),
        SHARED_5M_BASELINES,
        "Positions are one-based. Position 95 is the penultimate step. The mean uses every position of the "
        "full-context replay. Cycle counts include AXI token handshakes and exclude injected stalls and "
        "weight initialization. SAIF sums Verilator's named DUT bit transition counters through four hierarchy "
        "levels for the same first token after initialization. It includes the initial traced sample "
        "and counts signal aliases by name.",
        "Resource counts use `yosys synth_xilinx -family xcup -uram`. The LUT6 column counts that primitive type. "
        "All LUT cells includes LUT1 through LUT6 before physical packing. Assessing the 75,000-site budget "
        "requires a physical placement report. The open-source throughput table uses Verilator cycle "
        "projections at assumed clocks. "
        "The [Tang Nano 20K results](../../tiny_transformer/benchmark.md) use closed post-route timing.",
    ]
    from scripts.run_kv260_vivado import render_section
    if vivado := render_section("shared_5m",SHARED_OUT/"benchmark.md"):
        paragraphs.insert(1,vivado)
    from scripts.eval_task_quality import render_quality

    weight_hashes = shared_5m_weight_hashes((SHARED/"weights.json").read_bytes())
    baseline_quality = None
    evaluations = []
    for path in sorted(SHARED_OUT.glob("task_quality*/quality.json")):
        quality = read_json(path)
        build = path.parent
        training = quality.get("training")
        initial_weight_sha = training["initial_weight_sha256"] if training is not None else quality["weight_sha256"]
        if initial_weight_sha not in weight_hashes:
            continue
        replay = verified(build,build/"quality_trajectory.json.gz")
        if quality["rtl"] != replay["rtl"] or quality["trajectory_sha256"] != replay["trajectory_sha256"]:
            raise ValueError(f"Quality report does not match the verified replay in {build}")
        if training is not None:
            evaluations.append(quality)
        elif build.name == "task_quality":
            baseline_quality = quality
    if baseline_quality is not None:
        paragraphs.append(render_quality(baseline_quality,include_samples=not evaluations))
    if evaluations:
        best = min(evaluations,key=lambda quality:quality["training"]["monitor_perplexity"])
        paragraphs.append(render_quality(best,"TinyStories continued-QAT checkpoint"))
    text = "\n\n".join(paragraphs)+"\n"
    (SHARED_OUT/"benchmark.md").write_text(text,encoding="utf-8")
    print(text,end="")


def run_shared(mode=None, lanes=None):
    checkpoint = read_json(SHARED/"weights.json")
    trajectory = SHARED/"trajectory.json.gz"
    modes = MODES if mode is None else (mode,)
    lanes = lanes or SHARED_HYBRID_LANES
    hybrid_build = SHARED_HYBRID_BUILD if lanes == 2048 else SHARED_BASELINE_BUILD
    builds = {variant:hybrid_build if variant == "hybrid" else SHARED_OUT/variant for variant in MODES}
    for variant in modes:
        compile_kv260_5m(checkpoint,builds[variant],variant,lanes if variant == "hybrid" else None)

    def replay(mode):
        verify_kv260(builds[mode],trajectory)
        verify_kv260(builds[mode],trajectory,trace_limit=1)

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(replay,variant) for variant in modes]
        for variant in reversed(modes):
            synthesize(variant,build=builds[variant])
        for job in jobs:
            job.result()
    report_modes = tuple(variant for variant in MODES
                         if (builds[variant]/"resources.json").is_file())
    shared_report(report_modes,hybrid_build=hybrid_build)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=(*MODES,"report","bpe","bpe-report","shared-5m","shared-5m-report"))
    parser.add_argument("--mode",choices=MODES,help="Run one shared-5m backend")
    parser.add_argument("--lanes",type=int,choices=(1024,2048),help="Width of the shared-profile hybrid engine")
    args = parser.parse_args()
    if args.lanes and (args.phase not in ("shared-5m","shared-5m-report") or args.mode == "tiled"):
        parser.error("--lanes selects the shared-profile hybrid engine")
    if args.phase == "report":
        report()
    elif args.phase == "bpe-report":
        bpe_report()
    elif args.phase == "shared-5m":
        run_shared(args.mode,args.lanes)
    elif args.phase == "shared-5m-report":
        shared_report(hybrid_build=SHARED_BASELINE_BUILD if args.lanes == 1024 else SHARED_HYBRID_BUILD)
    else:
        synthesize(args.phase)


if __name__ == "__main__":
    main()
