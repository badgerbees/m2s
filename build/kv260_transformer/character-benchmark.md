# KV260 causal Transformer benchmark

Part `xck26-sfvc784-2lv-c`, AXI4-Stream, zero external DDR. The checkpoint has 69,632 ternary projection weights, two 64-channel blocks, four 16-channel attention heads, 128-channel FFNs and a 512-token int8 KV cache. The validation corpus is lowercased WikiText-2 raw v1, using a fixed 64-character vocabulary. The QAT run used 2,200 training steps and the validation perplexity covers 16,384 teacher-forced targets. [Pinned corpus](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)

| Metric | PyTorch integer reference | Tiled | Hybrid |
|---|---:|---:|---:|
| Exact held-out continuations (64 character tokens) | 0 / 32 | 0 / 32 | 0 / 32 |
| Validation perplexity (teacher-forced) | 12.670 | — | — |
| Validation next-character accuracy | 26.09% | — | — |
| Bit-exact logits | Reference | 229,376 / 229,376 | 229,376 / 229,376 |
| Bit-exact AXI token replies | Reference | 3,584 / 3,584 | 3,584 / 3,584 |
| Generated-text parity | Reference | 32 / 32 prompts | 32 / 32 prompts |
| Ternary product lanes | — | 32 | 512 |
| Main projection ROM bits | — | 139,264 | 114,688 |
| LUT1–LUT6 cells (117,120 sites available) | — | 16,358 | 34,597 |
| LUT6 | — | 1,728 | 8,480 |
| CARRY8 | — | 4 | 64 |
| CARRY4 | — | 1,881 | 2,863 |
| FDRE | — | 12,597 | 21,502 |
| DSP48E2 | — | 128 | 128 |
| RAMB36E2 | — | 4 | 14 |
| RAMB18E2 | — | 13 | 29 |
| URAM288 | — | 16 | 16 |
| BRAM36-equivalent blocks | — | 10.5 / 144 | 28.5 / 144 |
| URAM dedicated KV banks | — | 16 / 64 | 16 / 64 |
| Mean cycles per generated token | — | 6,461.0 | 868.0 |
| Worst observed cycles at context 512 | — | 8,255 | 2,662 |
| Traced RTL bit transitions | — | 238,503,507 | 140,841,113 |
| RTL transition reduction vs. tiled | — | — | +40.95% |
| Projected latency at 200 MHz (µs/token) | — | 32.30 | 4.34 |
| Projected character tokens/s at 200 MHz | — | 30,955 | 230,415 |
| Numeric ratio to published 12,000 steps/s at 200 MHz | — | 2.58× | 19.20× |
| Projected character tokens/s at context 512 and 200 MHz | — | 24,228 | 75,131 |
| Projected latency at 250 MHz (µs/token) | — | 25.84 | 3.47 |
| Projected character tokens/s at 250 MHz | — | 38,694 | 288,018 |
| Numeric ratio to published 12,000 steps/s at 250 MHz | — | 3.22× | 24.00× |
| Projected character tokens/s at context 512 and 250 MHz | — | 30,285 | 93,914 |
| Measured PyTorch character tokens/s, batch 32, incl. prefill | 19,317 | — | — |

Verilator checks 32 held-out 32-character prompts and greedily generates 64 characters per prompt by feeding back each hardware argmax. It also checks a separate 512-entry cache task and stalled AXI output stability. Equality covers all logits from these runs. The full teacher-forced validation perplexity is computed in PyTorch. Equivalent completion accuracy here means both backends reproduce the same generated strings, including the same misses against the held-out continuation.

Decode throughput uses the mean simulated handshake-to-handshake cycles over 2,048 generated tokens. It excludes prompt prefill and deliberately injected backpressure. Both VCD runs use the first full prompt and completion with identical timed inputs and idle padding. Signal transitions are counted on distinct VCD identifiers across the traced RTL hierarchy. Board power requires a hardware measurement.

Synthesis uses `Yosys 0.71+218 (git sha1 6291ebf7e, Release, Clang /usr/bin/clang++ 21.1.8)` with `synth_xilinx -family xcup -uram`. Resource counts are mapped primitives. The 200 and 250 MHz columns are cycle-based projections. Place-and-route, hardware timing closure, and physical AXI throughput are unverified. Lamb Labs quotes 12,000 FPGA token steps/s for Little Lamb. A like-for-like speed comparison requires a common model, token vocabulary and task on both systems. [Lamb Labs](https://lamb-labs.com/) · [AMD K26 programmable logic specifications](https://docs.amd.com/r/en-US/ds987-k26-som/Programmable-Logic)

## Held-out completions

```text
Prompt     ng his role by playing some snap
Generated  ed the seran searan war was as andendedend tind teffindes tendes
```

```text
Prompt      and al key , known as " the fly
Generated   the seand the soranining the soricaninin anican wan ickedededic
```

```text
Prompt     st political movement " . \n to f
Generated  e sener seand the se seand was andundindindindundindindindindund
```
