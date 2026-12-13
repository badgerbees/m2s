# Model-to-Silicon Compiler (M2S)

M2S is an independent open-source compiler that turns 1.58-bit (`{-1, 0, +1}`) PyTorch weight exports into SystemVerilog. It supports bias-free two-layer MLPs and causal Transformers. Inference uses on-chip weights and, for Transformers, an on-chip KV cache. [badgerbees/m2s](https://github.com/badgerbees/m2s)

## Flagship Target: AMD Kria KV260 (`xck26`) — 4.92M-Parameter Zero-DRAM Transformer

The flagship `shared_5m` is a **compact proof-of-concept language model** with 4.92M weight-shared ternary parameters and a 96-token context. It tests bit-exact lowering and on-chip execution on the KV260 (`xck26-sfvc784-2lv-c`).

| Metric | Full-chip PS–PL result |
|---|---|
| **Throughput** | **13,409 tokens/s** from **9,322 PL cycles/token** at the closed nominal 125 MHz clock. The Verilator sweep includes the AXI4-Lite RTL boundary and covers all 96 context positions. Weights and KV state stay on chip during decode. |
| **Power** | **4.455 W** Vivado vectorless on-chip estimate for the full PS+PL design. The earlier **2.764 W** estimate covers the OOC PL core and uses SAIF with 7.7% net toggle coverage. |
| **Bit-exact parity** | **393,216 / 393,216** PyTorch logits and **192 / 192** greedy tokens matched through the registered boundary in Verilator. |
| **FPGA footprint** | **79,759 LUT sites (68.1%)**, **59,177 FFs**, **132 BRAM36 + 8 BRAM18**, **58 / 64 UltraRAMs**, and **1,152 DSP48E2s**. |

**Verification scope.** Vivado 2026.1 closed the full-chip PS–PL design with **+0.033 ns setup**, **+0.010 ns hold**, and **zero routing errors**. Vivado exported the `.bit` and `m2s_kv260.xsa`. Vitis import and board bring-up are pending. The calculated PL throughput excludes processor software and PS transport. [Full-chip reports](reports/kv260_fullchip/retry1/README.md)

The checkpoint used for the routed design scored **32.72** held-out perplexity, 13.37% Rep-4, and 22.04% Distinct-2. A separate continued-training checkpoint scored **16.83** held-out perplexity. [Shared-profile benchmark](build/kv260_transformer/shared_5m/benchmark.md) · [CPU benchmark](build/cpu_baseline/benchmark.md)

### Batch-one `shared_5m` comparison

| Backend | CPU threads | Mean µs/token | Tokens/s | Timing source |
|---|---:|---:|---:|---|
| M2S KV260 PS–PL | — | 74.58 | **13,409** | Verilator PL cycles at the closed 125 MHz clock |
| PyTorch eager FP32 CPU | 1 | 10,326.32 | 97 | Host wall time |
| PyTorch eager FP32 CPU | 4 | 18,031.14 | 55 | Host wall time |
| PyTorch eager FP32 CPU | 8 | 17,753.36 | 56 | Host wall time |
| AVX2 packed ternary CPU | 1 | 9,722.51 | 103 | Host wall time |
| AVX2 packed ternary CPU | 4 | 15,787.98 | 63 | Host wall time |
| AVX2 packed ternary CPU | 8 | 17,178.71 | 58 | Host wall time |
| PyTorch `torch.compile` CUDA FP32 | 1 host | 5,433.54 | 184 | Host wall time, synchronized per token |
| PyTorch `torch.compile` CUDA mixed FP16 | 1 host | 10,117.33 | 99 | Host wall time, synchronized per token |
| Lamb Labs KV260, external architectural reference | — | — | 12,000 token steps/s | [Published board result](https://lamb-labs.com/) |

The Windows software runs use an i9-14900HX and RTX 4060 Laptop GPU with PyTorch 2.10. Each replays the same two 96-token sequences at batch one and matches all 192 greedy IDs and 393,216 logits. Reported rates include prompt positions and greedy continuation positions. Vivado was idle. The CUDA timings varied between runs on this host. The FPGA rate covers the PL interface and core, with software and PS transport excluded. [Software results](reports/baselines/shared_5m_software_baselines.md) · [Reproduce](benchmarks/README.md)

Lamb Labs reports a physical-board result in the same sub-5M, 96-token, zero-DRAM-read KV260 design space. The checkpoints differ, and topology, token definitions, and workload may differ. The earlier **343 tokens/s** single-thread FP32 result used a different PyTorch build and remains in the [historical CPU benchmark](build/cpu_baseline/benchmark.md).

## Architecture

```mermaid
flowchart TD
    weights["PyTorch QAT export<br/>Ternary weights in JSON"]
    compiler["M2S compiler<br/>Select mode and target"]
    parity["Verilator<br/>Replay against PyTorch"]

    weights --> compiler
    compiler -.->|Generated RTL| parity
    compiler --> unrolled["Unrolled<br/>Weights hardcoded in LUT logic"]
    compiler --> tiled["Tiled<br/>Weights packed in on-chip RAM"]
    compiler --> hybrid["Hybrid<br/>Sparse weight packets + LUT logic"]

    unrolled --> ecp5["Lattice ECP5-85F<br/>Yosys + nextpnr"]
    unrolled --> gowin["Sipeed Tang 20K<br/>Yosys + nextpnr + gowin_pack"]
    tiled --> gowin
    hybrid --> gowin
    tiled --> kv260["Kria KV260<br/>Yosys + Vivado place and route"]
    hybrid --> kv260
```

The Gowin flow produces `.fs` bitstreams. Unrolled builds support both Tang Nano 20K and Tang Primer 20K. Tiled and hybrid Gowin builds target Tang Nano 20K.

The 96-token `shared_5m` profile executes six width-512 layers and has 4,915,200 unique ternary parameters. Consecutive layer pairs share attention weights, and all six layers share the FFN. The default 2,048-lane hybrid processes 128 output rows by 16 input columns, packs five trits per byte in BRAM and UltraRAM, and uses DSP48E2 `FOUR12` stages. It pins the first input tile of each Q/K/V/O and FFN row group in LUTs and overlaps key scoring with the V projection. The remaining tiles use resident on-chip memory. Both weight banks load once over AXI after reset. There are zero external DDR reads during inference. [Shared-profile benchmark](build/kv260_transformer/shared_5m/benchmark.md)

The output head reuses a registered comparison tree across eight logits per cycle and breaks ties by lowest token ID. The revised 2,048-lane hybrid uses **8,688 cycles** at position 1 and **10,200 cycles** at position 96. The previous 1,024-lane hybrid averaged **19,547 cycles/token**.

## KV260 build and verification

[Full-chip PS–PL build and AXI register map](hw/boards/kv260/README.md)

```bash
make kv260-benchmark KV260_PROFILE=shared_5m
```

### Compact BPE build

The Compact BPE profile uses a TinyStories Transformer with four width-384 layers, six attention heads, and a 2,048-token byte-level BPE vocabulary. The hybrid core uses 512 ternary product lanes and a 512-token int8 KV cache. Its packed weight ROM uses BRAM36 and its per-head key and value banks use UltraRAM.

```bash
python -m m2s compile --target kv260 --mode hybrid --weights examples/kv260_transformer/bpe/weights.json
make kv260-benchmark
```

The benchmark uses frozen PyTorch exports and runs with Yosys and Verilator. The [KV260 benchmark](build/kv260_transformer/benchmark.md) records RTL parity, subword throughput projections, decoded samples, and mapped resources. The earlier WikiText-2 character comparison is available through `make kv260-character-benchmark`. The [KV260 example](examples/kv260_transformer/README.md) documents both AXI4-Stream interfaces and QAT reproduction commands.

`make kv260-sweep` checks block memory for the requested byte and BPE profiles, synthesizes the fitting profile, and measures its AXI cycles at positions 1, 256, and 512. It writes the [KV260 workload matrix](build/kv260_transformer/workload_sweep.md).

### Historical KV260 out-of-context timing

```bash
make kv260-vivado                           # shared_5m
make kv260-vivado KV260_CLOCK_MHZ=200        # start with a fresh 5.000 ns constraint
make kv260-vivado KV260_PROFILE=bpe          # Compact BPE TinyStories
make kv260-vivado KV260_PROFILE=all
```

Use an AMD Vivado installation with K26 device support. The wrapper checks `PATH`, `C:/Xilinx/Vivado/*/bin/vivado.bat`, and `C:/AMDDesignTools/*/Vivado/bin/vivado.bat`. `VIVADO` or `--vivado` selects a specific launcher. Vivado uses its installed license configuration. [AMD Vivado License Manager](https://docs.amd.com/r/2026.1-English/ug973-vivado-release-notes-install-license/Managing-Licenses-with-the-Vivado-License-Manager)

Vivado routes the AXI core out of context with a 4.000 ns clock and zero external I/O delay. If timing stays open, the 200 MHz fallback applies a 5.000 ns clock to the saved route and reruns static timing and power analysis. The benchmark reports timing for the full OOC interface and the internal fabric separately. Decode rate is calculated from the checked core frequency and Verilator cycles. Energy efficiency uses estimated on-chip power at the checked frequency. Reports include setup, hold, pulse-width slack, physical LUT sites, native cell counts, and estimated on-chip power. The run directories are `build/kv260_transformer/shared_5m/vivado/` and `build/kv260_transformer/bpe/vivado/`. [Vivado timing reports](https://docs.amd.com/r/en-US/ug835-vivado-tcl-commands/report_timing_summary)

For a fresh 200 MHz run, `--clock-mhz 200 --hold-fallback` reroutes once at 150 MHz (6.668 ns) if hold slack is negative. The fallback starts from the saved 200 MHz placement when available. Use the same flags with `--prepare-only` to capture SAIF for both clocks. When hold and pulse-width checks pass, the report also gives the setup-derived frequency from the single-cycle path requirement and WNS. It identifies the clock used for the power estimate.

For independent `shared_5m` implementations, run `python -m scripts.run_kv260_vivado --profile shared_5m --packing-sweep run-<seed>`. The seed is a verified EDIF run with the original `200mhz/preplace.dcp`. The two jobs start from that checkpoint and run with separate 5.000 ns and 6.668 ns XDC constraints and clock-specific SAIF captures. Both run `ExploreArea`. The 200 MHz job remaps enables in control sets of at most eight flip-flops and uses `ExtraNetDelay_low` placement. The 150 MHz job uses `Explore` placement.

The archived 125 MHz attempt used `python -m synth.kv260_lutpack mapped.json packed.json --audit lut_pack_audit.json` to combine eligible functions into `LUT6_2` sites. It passed placement and was stopped during routing. The RTL revision banks activations in BRAM, shifts six weight stripes from UltraRAM to BRAM, and reuses a smaller greedy selector across eight logits per cycle. [Shared-profile benchmark](build/kv260_transformer/shared_5m/benchmark.md)

Run `python -m scripts.run_kv260_vivado --profile all --prepare-only` in the Verilator environment before implementation to prepare both profiles for SAIF power analysis. This checks every golden logit using the RTL's behavioral primitive models and captures the first 16 decode replies at both clock periods after weight loading and prompt prefill. The Vivado wrapper checks the staged RTL and fixture hashes before using the traces. Run `python -m scripts.run_kv260_vivado --profile all` on the Vivado host against the same workspace. A run without SAIF uses vectorless activity. The power estimate covers the routed AXI core and reports how many design nets matched the RTL trace. Host transport and board power are outside the benchmark.

If Vivado's inferred memory mapping exceeds the K26 LUTRAM budget, run `python -m scripts.run_kv260_vivado --profile all --prepare-edif` in the Yosys environment and `python -m scripts.run_kv260_vivado --profile all --use-edif` on the Vivado host. The EDIF path maps the same verified RTL to UltraScale+ primitives with Yosys and runs placement, routing, and SAIF power estimation in Vivado. [Vivado netlist implementation](https://docs.amd.com/r/2026.1-English/ug904-vivado-implementation/link_design)

Resume an interrupted implementation with `python -m scripts.run_kv260_vivado --profile shared_5m --resume run-<id>`. The run identifier is the directory name under that profile's `vivado/` directory. The wrapper checks the saved RTL and SAIF and opens the latest placement or routing checkpoint.

<details>
<summary>Latest Vivado runner status</summary>

- Shared 5M — <!-- kv260-vivado:shared_5m -->**13,412 tokens/s calculated at 125 MHz** for the earlier OOC core. The OOC run reported +0.271 ns internal setup, +0.010 ns internal hold, and −1.954 ns boundary hold under its zero-delay I/O model. The OOC run estimated 2.764 W of on-chip PL core power with 7.7% SAIF net coverage, giving 4,852 tokens/J for that scope. Setup-derived internal core Fmax was 129.383 MHz.<!-- /kv260-vivado:shared_5m -->
- Compact BPE — <!-- kv260-vivado:bpe -->22,386 / 27,983 tokens/s at 200 / 250 MHz, cycle-projected. Vivado timing open (WNS -5.367 ns at 250 MHz / -4.367 ns at 200 MHz)<!-- /kv260-vivado:bpe -->

</details>

### CPU and task-quality benchmarks

`make baseline-cpu` replays the frozen exports with one PyTorch CPU thread and checks every logit. These timings use an Intel Core i9-14900HX with PyTorch 2.7.1+cpu, including greedy selection for language models. CartPole and Tiny LM use ready-to-run input vectors. The Transformer references maintain their KV caches, and Compact BPE times held-out generation after prefill. The 343 tokens/s result describes the unoptimized single-thread FP32 PyTorch reference for this checkpoint. It uses standard dense FP32 operations on the exported ternary values, with no custom ternary kernels. [CPU methodology and measurements](build/cpu_baseline/benchmark.md)

`make task-quality` evaluates 512 held-out TinyStories stories, replays greedy generation on 64 prompts in Verilator, and adds five captured RTL completions to the shared-profile report. PPL scores each next-token target once in per-story windows with up to 96 input tokens. Rep-4 measures repeated four-gram occurrences within completions. Distinct-2 measures unique bigrams across completions. The trainer selects checkpoints on separate validation windows. [TinyStories quality benchmark](build/kv260_transformer/shared_5m/benchmark.md)

### Projected / Open-Timing Profiles

These rates use Verilator cycle counts and assumed clock frequencies.

| Profile | Cycle-projected throughput | Evaluation | Implementation status |
|---|---|---|---|
| Compact BPE | **22,386 / 27,983 tokens/s** at 200 / 250 MHz | Validation PPL 16.50 on prefix windows. Single-thread PyTorch at 918.28 µs/token, or 1,089 tokens/s. | Vivado timing open (setup WNS −5.367 ns at 250 MHz and −4.367 ns at 200 MHz). [Compact BPE benchmark](build/kv260_transformer/benchmark.md) |
| Shared 5M, continued QAT | **22,875 / 28,594 tokens/s** at 200 / 250 MHz | 64 prompts. Held-out PPL 16.83, Rep-4 11.26%, Distinct-2 26.74%. | Verilator cycle projections at assumed clocks. [Continued-QAT benchmark](build/kv260_transformer/shared_5m/benchmark.md#tinystories-continued-qat-checkpoint) |

## Quickstart

Run from the repository root on Linux x86-64 or WSL2. Use Python 3.10+, GNU Make 4.3+, and a C++ compiler. The pinned OSS CAD Suite provides Yosys, Verilator, nextpnr, gowin_pack, and openFPGALoader. [OSS CAD Suite release](https://github.com/YosysHQ/oss-cad-suite-build/releases/tag/2026-12-08)

```bash
mkdir -p tools
suite_release=2026-12-08
suite_archive=oss-cad-suite-linux-x64-20261208.tgz
curl -fL "https://github.com/YosysHQ/oss-cad-suite-build/releases/download/${suite_release}/${suite_archive}" \
  -o "tools/${suite_archive}"
printf '%s  %s\n' bc7a32cd11a494863282267031187fea70ea00b1e5beb8b5554d18d5edec99c3 \
  "tools/${suite_archive}" | sha256sum -c - && tar -xzf "tools/${suite_archive}" -C tools
export PATH="$PWD/tools/oss-cad-suite/bin:$PATH"

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
m2s compile --mode unrolled --weights model/robotics/weights.json \
  --target tangnano20k --ii 2 --delta-gating --tau 1
m2s verify --mode unrolled --weights model/robotics/weights.json \
  --trajectory model/robotics/golden_trajectory_tau1.json --ii 2 --delta-gating --tau 1
```

`python -m m2s` works from the checkout. The compile command emits `build/tangnano20k/m2s_core.sv` and `rtl.json` with the target, initiation interval (II), and latency. The verify command recompiles the requested configuration and checks every output against the supplied PyTorch trajectory in Verilator. Give both commands the same II, delta-gating, and deadband settings. `--ii 1` selects the baseline adder tree, `--ii 4` uses one bit plane per clock, and `--ii 2` uses two. `--delta-gating` enables delta updates and register clock enables. A positive `--tau` holds the last effective input until the change exceeds the deadband in int4 steps. The clock network continues to run.

For your own model, export `layers` as two `[output][input]` ternary weight matrices and `right_shifts` as one integer per layer. See [`model/train_export.py`](model/train_export.py) for the PyTorch exporter. Golden trajectories contain ordered frames with signed int4 `input` and `output` arrays.

`m2s benchmark` runs `make benchmark` on the seeded fixture. `make robotics` replays the frozen CartPole weights and writes the [post-route comparison](build/comparison/benchmark.md). These targets use the committed weights and vectors. Install PyTorch to regenerate them or rerun the deadband sweep.

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.5.5 gymnasium==1.2.3
make model
make robotics-policy
python model/eval_deadband.py --export-tau1 model/robotics/golden_trajectory_tau1.json
make ce-sweep
```

## Additional Targets & Early Architecture Proofs

### Supported boards

| Target | Device | Build |
|---|---|---|
| Sipeed Tang Nano 20K | `GW2AR-LV18QN88C8/I7`, 20,736 LUT4 sites | `make bitstream-nano20k` → `build/m2s_nano20k.fs` |
| Sipeed Tang Primer 20K Dock | `GW2A-LV18PG256C8/I7`, 20,736 LUT4 sites | `make bitstream` → `build/m2s_primer20k.fs` |
| Lattice ECP5-85F | `LFE5U-85F-6BG381C` | `make synth` routes the core out of context |

[Sipeed Nano 20K documentation](https://en.wiki.sipeed.com/hardware/en/tang/tang-nano-20k/nano-20k.html) · [Sipeed Primer 20K datasheet](https://dl.sipeed.com/fileList/TANG/Primer_20K/01_Specification/Sipeed%20Tang%20Primer%2020K%20Datasheet%20V1.0.pdf)

### Workload results

The Tang Nano 20K flow produces board-targeted `.fs` bitstreams and verifies the UART protocol in Verilator. The ECP5-85F flow verifies the RTL and routes the core out of context. These reports document compiler-to-implementation results. Board execution and end-to-end physical throughput require a separate hardware run.

| Workload | Task Quality & Accuracy | PyTorch CPU (batch=1) | Post-route FPGA core |
|---|---|---|--- |
| CartPole τ=1 | 500/500 reward in all 20 episodes | 18.82 µs / 53,134 inf/s | Tang Nano 20K, 0.111 µs at 135 MHz |
| Tiny LM | Held-out PPL 1.25, next-token accuracy 90.49% | 37.32 µs / 26,797 tokens/s | Tang Nano 20K, 8,112 tokens/s at 81 MHz |
| Tiny Transformer | Held-out PPL 4.68, next-token accuracy 49.30% | 109.23 µs / 9,155 tokens/s | Tang Nano 20K, 9,939 tokens/s at 81 MHz |
| Edge Command / QA Parsing | 93.59% held-out exact match (336/359) | — | ECP5-85F, 60.46M action tokens/s |

[Trained CartPole and seeded-weight benchmarks](build/comparison/benchmark.md) · [Tiny LM benchmark](build/tiny_lm/benchmark.md) · [Tiny Transformer benchmark](build/tiny_transformer/benchmark.md) · [Edge-command benchmark](build/edge_commands/benchmark.md)

### Tang Nano 20K results

`--mode unrolled` is the default. It compiles small control policies into combinational and pipelined LUT logic using LUT codebooks, cross-neuron common subexpression elimination, bit-plane unrolling, and optional clock-enable delta gating. `--mode tiled` uses a BSRAM-resident dot-product engine for larger models. The Tiny LM example is a causal character model with 180,224 ternary weights and 32 parallel lanes.

| Post-route metric | Unrolled CartPole, τ=1 | Tiled Tiny LM |
|---|---:|---:|
| LUT4 sites, including carry logic | 15,348 / 20,736 (74.02%) | 2,438 / 20,736 (11.76%) |
| On-chip BSRAM | 0 / 46 blocks | 30 / 46 blocks |
| Fmax | 138.31 MHz | 114.19 MHz |
| Configured core clock | 135 MHz | 81 MHz |
| Core latency | 15 cycles (111.11 ns) | 9,985 cycles (123.27 µs/token) |
| Bitstream | `build/m2s_nano20k.fs` | `build/tiny_lm/m2s_nano20k.fs` |

At τ=1, CartPole recorded **84.56% fewer RTL wire-bit transitions** versus the ungated replay and scored **500/500 in all 20 standard episodes**. The routed unrolled wrapper has **+0.177 ns** setup slack at 135 MHz, and all 200 simulated UART replies matched PyTorch. [Delta clock-enable sweep](build/hw/ce/report.md)

Tiny LM matched all **4,096 PyTorch logits** and **128 UART replies**. The 921600-baud UART replay modeled both 8N1 wire frames and inference, yielding **6,913 tokens/sec** in Verilator. The physical USB-UART bridge and host scheduling require a hardware measurement. [Tiny LM post-route benchmark](build/tiny_lm/benchmark.md)

### CartPole core benchmarks

The trained 64 → 64 → 32 CartPole policy is the same in all rows. `make robotics` verifies the outputs against the frozen PyTorch trajectory, then routes the core on ECP5 and in a six-pin Gowin benchmark harness. II=2 here uses data-only exact delta updates at τ=0. Latency and peak rate use the routed Fmax and cover the core interface.

| Target | Variant | LUT4 sites | Fmax (MHz) | Latency (cycles / ns) | Peak (M inf/s) |
|---|---|---:|---:|---:|---:|
| ECP5-85F | Baseline, II=1 | 7,099 | 88.03 | 4 / 45.44 | 88.03 |
| ECP5-85F | Optimized, II=4 | 5,843 | 174.22 | 24 / 137.76 | 43.55 |
| ECP5-85F | Optimized, II=2 | 9,212 | 148.54 | 15 / 100.98 | 74.27 |
| GW2A-18 | Baseline, II=1 | 7,519 | 94.09 | 4 / 42.51 | 94.09 |
| GW2A-18 | Optimized, II=4 | 6,418 | 219.78 | 24 / 109.20 | 54.95 |
| GW2A-18 | Optimized, II=2 | 9,106 | **196.93** | **15 / 76.17** | **98.46** |

`make ce-sweep` replays 200 frames with PyTorch deadband references. The VCD measurement counts known bit transitions, including the clock, with each aliased identifier counted once. The ungated replay recorded 1,191,863 transitions and the τ=1 replay recorded 184,006.

### Tiled backend

`--mode tiled` emits `m2s_tiled_core.sv`, a packed `weights.mem` initialization file, and `rtl.json`. It targets the Tang Nano 20K and supports 4, 8, 16, 32, or 64 lanes with 16- or 24-bit accumulation. `--mode unrolled` remains the default.

```bash
python -m m2s compile --mode tiled --target tangnano20k --weights examples/tiny_lm/weights.json
python -m m2s verify --mode tiled --weights examples/tiny_lm/weights.json \
  --trajectory examples/tiny_lm/trajectory.json
make tiny-lm
```

`make tiny-lm` verifies the logits and UART token stream, routes the board, and packs the bitstream. See the [Tiny LM example](examples/tiny_lm/README.md) for the model, memory layout, and board replay instructions.

### Hybrid backend

`--mode hybrid` compiles the same two-layer exports using banked sparse schedules, per-layer codebooks, and optional LUT-pinned output rows. The core applies input deltas to cached dot products and clock-enables the activation banks and product lanes. `--tau 0` preserves the original dot products. `--tau 1` holds each effective input until its signed int4 change exceeds one step and needs a matching PyTorch deadband reference for general inputs.

```bash
python -m m2s compile --mode hybrid --target tangnano20k --tau 0 \
  --weights examples/tiny_lm/weights.json
make hybrid-lm
```

The build compiles and routes both Tiny LM backends, verifies the frozen trajectory, and writes a [side-by-side benchmark](build/hybrid_lm/benchmark.md). The hybrid bitstream is `build/hybrid_lm/m2s_nano20k.fs`. The current Tiny LM is a causal character MLP with a fixed context window.

The Tiny LM's `onehot7` export enables a column-read specialization. It uses the two selected columns of a changed character tile to update 32 cached dot products in parallel. Unchanged tiles suppress ROM reads and clock-enable the decoder and dot-product lanes. The generic hybrid backend still accepts dense signed int4 tiles.

### Tiny Transformer

`make tiny-transformer` compiles and routes both `--mode tiled` and `--mode hybrid` for the 16-wide causal [Tiny Transformer](examples/tiny_transformer/README.md). It uses quantized ternary projections, fixed-point softmax, and a 128-entry int8 BSRAM KV cache. Verilator checks every logit and feeds the hardware's predicted token back after the prompt. See the [routed benchmark](build/tiny_transformer/benchmark.md).

`make edge-commands` trains and verifies a ternary classifier on 12 CLINC150 device-command and question classes, then routes its argmax core on ECP5-85F. The held-out score uses exact canonical intent matches after normalized deduplication. The core emits one action ID per inference. Host text encoding and transport fall outside the core rate. [Edge-command benchmark](build/edge_commands/benchmark.md)

### Tang Nano 20K and Primer Dock bring-up

Build the frozen CartPole image with `make bitstream-nano20k`. It checks 200 UART transactions in Verilator, routes the package pins, and packs the timing-checked design. The JSON manifest next to the bitstream records the timing and image digest.

```bash
make bitstream-nano20k
openFPGALoader -b tangnano20k build/m2s_nano20k.fs
python -m pip install pyserial==3.5
python scripts/hil_serial_benchmark.py --port /dev/ttyUSB1 \
  --vectors model/robotics/golden_trajectory_tau1.json --output build/hil_nano20k.json
```

Press S1 after loading and before each replay to clear activation history. Substitute the board's actual serial device, such as `COM5` on Windows. The runner sends one request at a time and checks all 32 output logits and core cycle counts. It records host round-trip latency and the FPGA cycle counter.

The protocol uses 921600 baud and 8N1 by default. A request packs 64 signed int4 inputs into 32 bytes, low nibble first. The 24-byte response contains the two-byte `I1` marker, 16 bytes of signed int4 logits, a little-endian 32-bit completion timestamp, and a little-endian 16-bit core cycle count. The timestamp is in core clocks. An incomplete request expires after about 4 ms of silence.

The Nano uses pin 4 for the 27 MHz reference, pin 88 for S1, and pins 69/70 for UART TX/RX. Six active-low LEDs show heartbeat, inference complete, PLL lock, busy, RX activity, and action 1. `PWM=1` exposes PWM, launch, and valid on FPGA pins 25–27 on J6. Those pins share the RGB LCD connector. [Sipeed Nano 20K schematic](https://dl.sipeed.com/fileList/TANG/Nano_20K/2_Schematic/Tang_Nano_20K_3921_Schematics.pdf)

For the Primer Dock, run `make bitstream` and load `build/m2s_primer20k.fs` with `openFPGALoader -b tangprimer20k build/m2s_primer20k.fs`. Reset with S0 and use `model/robotics/golden_trajectory.json` for the Dock's τ=0 image.

## Prior art

| Project | Hardware and compilation scope |
|---|---|
| M2S | Per-model SystemVerilog generation for unrolled LUT logic and on-chip tiled or hybrid inference. The causal Transformer cores keep K/V on chip. |
| LogicNets | Co-designs sparse, quantized neurons and maps them directly to pipelined FPGA truth tables. [LogicNets paper](https://arxiv.org/abs/2004.03021) |
| FINN | Compiles quantized networks into network-specific streaming FPGA dataflow, with HLS and RTL layer implementations. [FINN documentation](https://finn.readthedocs.io/en/latest/) |
| hls4ml | Generates HLS for low-latency spatial inference with on-chip weights and tunable reuse. Its public support documentation excludes LLMs. [hls4ml FAQ](https://fastmachinelearning.org/hls4ml/intro/faq.html) |
| TernaryCore | Reusable FPGA ternary GEMM accelerator with a host interface for loading packed weights and on-board weight BRAM. [TernaryCore repository](https://github.com/Ternarycore/ternarycore) |
| PENSA | Spatial accelerator for BitNet b1.58 2B4T on Alveo U50. Fixed matrix engines stream packed weights from eight HBM channels. [PENSA paper](https://arxiv.org/abs/2611.10648) |

Copyright 2026 Vyrgi Rapabel Fevalend. Released under [Apache-2.0](LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md).
