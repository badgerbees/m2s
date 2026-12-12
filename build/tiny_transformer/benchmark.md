# Tiny causal Transformer on Tang Nano 20K

| Metric | Tiled | Hybrid |
|---|---:|---:|
| Ternary projection weights | 2,560 | 2,560 |
| Logical projection ROM bits | 5,120 | 4,480 |
| BSRAM blocks | 13 / 46 | 13 / 46 |
| KV cache BSRAM blocks | 8 | 8 |
| LUT4 sites | 4,074 (19.65%) | 4,172 (20.12%) |
| Post-route Fmax | 108.55 MHz | 102.88 MHz |
| Core clock | 81 MHz | 81 MHz |
| First to last token cycles | 5,610–10,690 | 5,610–10,690 |
| Mean core throughput | 9,938.7 tok/s | 9,938.7 tok/s |
| Verified logits | 4,096 | 4,096 |
| Verified greedy tokens after prompt | 117 | 117 |

The cache holds 128 int8 key/value pairs. The Verilator test fills the cache, feeds back the hardware argmax after the prompt, and checks a fresh token after reset. Core throughput uses the fixed board clock and the measured 128-token simulation cycle count.
