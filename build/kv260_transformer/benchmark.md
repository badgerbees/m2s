# Kria KV260 TinyStories BPE benchmark

<!-- kv260-vivado:start -->
## Vivado post-route timing and Verilator parity

Verilator matched 2,400 token replies and 4,915,200 logits for the staged RTL.
Vivado implemented the AXI core out of context with synchronous ports and zero external I/O delay. Synthesis used `Yosys 0.71+218 (git sha1 6291ebf7e, Release, Clang /usr/bin/clang++ 21.1.8)` and native Windows Vivado implemented the EDIF netlist.

| Tested clock | Status | WNS (ns) | WHS (ns) | WPWS (ns) | CLB LUT sites | LUT6 / LUT6_2 | FF | DSP48E2 | BRAM36 cells / equivalents | URAM288 | On-chip W | Tokens/s | Tokens/J |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 250 MHz | Open | -5.367 | -1.879 | 1.200 | 75,892 | 7,657 / 0 | 58,159 | 384 | 132 / 135 | 48 | 2.918 (saif) | — | — |
| 200 MHz | Open | -4.367 | -1.879 | 1.700 | 75,892 | 7,657 / 0 | 58,159 | 384 | 132 / 135 | 48 | 2.393 (saif) | — | — |

Rates use 13,722,624 Verilator cycles over 1,536 tokens in the held-out decode after prefill. The highest tested closed clock is reported as the closed frequency. Power and energy efficiency are on-chip estimates.

Vivado estimated switching activity for nets outside the SAIF mapping.

Vivado 2026.1 at 250 MHz. Used `phys_opt_design -hold_fix` and `route_design -directive Default`. [Timing](bpe/vivado/run-b74h5n7_/250mhz/timing_summary.rpt) · [Utilization](bpe/vivado/run-b74h5n7_/250mhz/utilization.rpt) · [Power](bpe/vivado/run-b74h5n7_/250mhz/power.rpt) · [Route status](bpe/vivado/run-b74h5n7_/250mhz/route_status.rpt) · [SAIF unmatched nets](bpe/vivado/run-b74h5n7_/250mhz/saif_mapping.rpt), 11,893 of 189,228 design nets matched (6.3%)
Vivado 2026.1 at 200 MHz. Static timing and power were rechecked on the 250 MHz route. [Timing](bpe/vivado/run-b74h5n7_/200mhz/timing_summary.rpt) · [Utilization](bpe/vivado/run-b74h5n7_/200mhz/utilization.rpt) · [Power](bpe/vivado/run-b74h5n7_/200mhz/power.rpt) · [Route status](bpe/vivado/run-b74h5n7_/200mhz/route_status.rpt) · [SAIF unmatched nets](bpe/vivado/run-b74h5n7_/200mhz/saif_mapping.rpt), 11,893 of 189,228 design nets matched (6.3%)

<!-- kv260-vivado:end -->

The hybrid configuration uses width 384, four layers, six 64-channel attention heads, a 96-channel FFN, a tied rank-64 embedding and output table, and a 2,048-token byte-level BPE vocabulary. The 512-token int8 KV cache and frozen weight ROM stay on chip. The checkpoint has 2,834,432 ternary weights and was trained for 16,000 QAT steps on TinyStories V2 GPT-4. [Pinned TinyStories corpus](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64)

| Metric | Result |
|---|---:|
| Validation subword perplexity | 16.497 |
| Exact 48-token held-out continuations | 0 / 32 |
| Bit-exact logits and AXI replies | 4,915,200 / 4,915,200 logits, 2,400 / 2,400 replies |
| Generated text parity | 32 / 32 prompts |
| LUT6 primitives | 7,682 |
| LUT1–LUT6 cells | 79,246 / 117,120 |
| CARRY8 / FDRE / DSP48E2 | 64 / 56,977 / 384 |
| BRAM36 equivalents | 135 / 144 |
| URAM288 blocks | 48 / 64 |
| Cycles per generated subword, mean / worst at context 512 | 8,934.0 / 16,558 |
| Decoded character equivalents per subword | 3.656 |
| RTL bit transitions, first 16 AXI input tokens | 816,833,351 |

| Throughput projected from RTL cycles | 200 MHz | 250 MHz |
|---|---:|---:|
| True BPE subwords/s | 22,386 | 27,983 |
| Decoded character equivalents/s | 81,836 | 102,295 |
| True BPE subwords/s at context 512 | 12,079 | 15,098 |
| Numeric ratio to 12,000 FPGA token steps/s | 1.87 | 2.33 |
| Mean latency in µs per subword | 44.67 | 35.74 |

Verilator feeds the hardware greedy token back after each of 32 held-out prompts and checks all 2,048 int16 logits per reply. The completion rate uses 1,536 generated BPE tokens, including 5,615 decoded Unicode characters with special tokens omitted from the character count. It excludes prompt prefill and injected output backpressure. The VCD uses the first 16 input tokens from the first task and counts distinct traced signal-bit transitions through four levels of hierarchy.

KV260 uses Verilator cycle counts and `Yosys 0.71+218 (git sha1 6291ebf7e, Release, Clang /usr/bin/clang++ 21.1.8)` UltraScale+ synthesis. The open-source throughput table uses assumed clocks at 200 and 250 MHz. The Tang Nano 20K Tiny Transformer numbers come from completed place-and-route. [Tang Nano post-route benchmark](../tiny_transformer/benchmark.md)

Lamb Labs publishes 12,000 FPGA token steps/s for its Little Lamb KV260 demo. Its public description identifies the checkpoint as Little Lamb and leaves its tokenizer and held-out workload unspecified. This table compares rates numerically. A like-for-like result requires a shared tokenizer, checkpoint, workload and physical measurement. [Little Lamb demo description](https://lamb-labs.com/)

Several held-out samples contain related sentences about the same characters. Other samples repeat phrases or lose narrative continuity. The exact-match row measures reproduction of the 48-token reference continuation.

## Held-out decoded completions

```text
Prompt     u don't have to be scared of the loud dog
Completion . The dog said, "I am careful and you can't. I can't see your friend. I can't see your friend. I can't see your friend. I can't see your friend. I can't. I can
```

```text
Prompt     Once upon a time there was a poor girl who
Completion  loved to play. One day, she saw a big tree. The tree was very nice. The tree was very nice. The tree wanted to play with the tree.
The tree wanted to play with the tree. The tree was very
```

```text
Prompt     Once upon a time, in a small house, there
Completion  was a little girl named Lucy. Lucy wanted to play with her friends.
One day, Lucy saw a big, friendly cat. The cat was very sad. Lucy wanted to play with her friends. Lucy said, "I want to
```

```text
Prompt     Once upon a time, there was a little boy named
Completion  Tim. Tim was very sad that he could not find his friends.
One day, Tim saw a big, friendly bear. Tim wanted to help. He asked his friend, "Can I help you help. I help you?" Tim
```
