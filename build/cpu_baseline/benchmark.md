# PyTorch CPU baseline

Intel(R) Core(TM) i9-14900HX, PyTorch 2.7.1+cpu, 1 CPU intra-op thread(s), 5 repeats.

| Model | Mean latency (µs) | Median latency (µs) | Throughput | Verified logits |
|---|---:|---:|---:|---:|
| CartPole τ=1 | 18.82 | 18.30 | 53,134 inf/s | 6,400 |
| Tiny LM | 37.32 | 36.20 | 26,797 tokens/s | 4,096 |
| Tiny Transformer | 109.23 | 102.65 | 9,155 tokens/s | 4,096 |
| KV260 Compact BPE | 918.28 | 813.97 | 1,089 tokens/s | 4,915,200 |
| KV260 shared 5M | 2914.29 | 2696.98 | 343 tokens/s | 393,216 |

Batch 1 with warm weights, eager PyTorch FP32 kernels implementing the exact quantized forward, and greedy selection for language models. Compact BPE times held-out generation after prefill. Tiny Transformer and the shared 5M model time all context positions. Tokenization, model loading and host transport are outside timing.
