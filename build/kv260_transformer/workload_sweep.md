# KV260 workload sensitivity sweep

Kria KV260 part `xck26-sfvc784-2lv-c`, 512-lane M2S hybrid backend, zero external DDR for the measured profile. Lamb Labs publishes **12,000 FPGA token steps/s** for Little Lamb. Its public description leaves the tokenizer, context distribution and fabric clock unspecified. [Lamb Labs](https://lamb-labs.com/)

## Memory feasibility and mapped utilization

| Profile | Width / layers / heads / vocab / context | Int8 K/V bits | URAM288 | BRAM36 equivalents | LUT6 | RTL parity |
|---|---|---:|---:|---:|---:|---|
| 1 · Byte/char | 512 / 6 / 8 / 256 / 512 | 25,165,824 | — | — | — | Cache exceeds block memory by 983,040 bits |
| 2 · Compact BPE | 384 / 4 / 6 / 2,048 / 512 | 12,582,912 | 48 / 64 | 135 / 144 | 7,682 | 4,915,200 logits and 2,400 token IDs matched |
| 3 · Larger BPE | 512 / 6 / 8 / 4,096 / 512 | 25,165,824 | — | — | — | Cache exceeds block memory by 983,040 bits |

The existing cache stores one full-width int8 key and value per layer and position. Its size is `2 × layers × width × context × 8` bits. The KV260 has 24,182,784 nominal bits across 64 URAM288 and 144 BRAM36 blocks. Both six-layer profiles exceed that budget with K/V alone, even when both memory types are pooled and all capacity is assigned to the cache. Profiles 1 and 3 stopped at memory preflight. [AMD K26 programmable logic specifications](https://docs.amd.com/r/en-US/ds987-k26-som/Programmable-Logic)

## Measured cycles per token

| Profile | Cycles at pos 1 | Cycles at pos 256 | Uniform mean cycles | Cycles at pos 512 | Held-out mean cycles |
|---|---:|---:|---:|---:|---:|
| 1 · Byte/char | — | — | — | — | — |
| 2 · Compact BPE | 8,382 | 12,462 | 12,470.0 | 16,558 | 8,934.0 |
| 3 · Larger BPE | — | — | — | — | — |

Positions are one-based. Position 1 attends to one token and position 512 attends to all 512 tokens. Verilator measures the frozen PyTorch fixture, including 32 held-out prompts and a separate full-cache replay. The uniform mean uses every token in that replay. The held-out completion rows use only greedy generation. The counts include the AXI input and output handshakes and exclude injected backpressure.

## Clock projections

| Profile | Workload | Projected steps/s at 200 MHz | Projected steps/s at 250 MHz |
|---|---|---:|---:|
| 1 · Byte/char | Exceeds block memory | — | — |
| 2 · Compact BPE | Position 1 | 23,861 | 29,826 |
| 2 · Compact BPE | Position 256 | 16,049 | 20,061 |
| 2 · Compact BPE | Uniform positions 1–512 | 16,038 | 20,048 |
| 2 · Compact BPE | Position 512 | 12,079 | 15,098 |
| 2 · Compact BPE | Held-out greedy completions | 22,386 | 27,983 |
| 3 · Larger BPE | Exceeds block memory | — | — |

KV260 throughput divides assumed fabric clocks by cycle-accurate Verilator counts. Resource counts come from `yosys synth_xilinx -family xcup -uram`. KV260 timing closure and on-board throughput remain unverified. The Tang Nano 20K results use timing closed after place-and-route. [Tang Nano 20K post-route benchmark](../tiny_transformer/benchmark.md)

## Shared 5M, 96-token workload

The `shared_5m` profile executes six width-512 layers with eight heads and a 1,536-channel FFN. It has 4,915,200 unique ternary parameters through weight sharing, a 2,048-token BPE vocabulary, and a 96-token int8 cache. Each mode passed both full-context Verilator replays against PyTorch. See the [shared-profile report](shared_5m/benchmark.md) for exact parity totals, switching activity, and initialization.

| Mode | URAM288 | BRAM36 equivalents | LUT6 | Cycles at pos 1 | Mean cycles | Cycles at pos 95 | 200 MHz tokens/s | 250 MHz tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tiled | 61 / 64 | 120 / 144 | 16,320 | 607,708 | 608,848.0 | 609,964 | 328 | 411 |
| hybrid | 56 / 64 | 100 / 144 | 18,334 | 18,407 | 19,547.0 | 20,663 | 10,232 | 12,790 |
