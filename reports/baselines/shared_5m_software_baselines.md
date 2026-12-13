# shared_5m software baselines

Intel Core i9-14900HX · NVIDIA GeForce RTX 4060 Laptop GPU · PyTorch 2.10.0+cu128 · batch 1 · 5 timed replays.
Host platform `Windows-10-10.0.26300-SP0`. OpenMP wait policy `PASSIVE`.

| Backend | CPU intra-op or kernel threads | Mean (µs/token) | Median (µs/token) | Tokens/s | Exact tokens/logits |
|---|---:|---:|---:|---:|---:|
| PyTorch eager FP32 CPU | 1 | 10,326.32 | 7,890.95 | 97 | 192 / 393,216 |
| PyTorch eager FP32 CPU | 4 | 18,031.14 | 11,396.10 | 55 | 192 / 393,216 |
| PyTorch eager FP32 CPU | 8 | 17,753.36 | 12,885.55 | 56 | 192 / 393,216 |
| AVX2 packed ternary CPU | 1 | 9,722.51 | 7,636.70 | 103 | 192 / 393,216 |
| AVX2 packed ternary CPU | 4 | 15,787.98 | 10,698.90 | 63 | 192 / 393,216 |
| AVX2 packed ternary CPU | 8 | 17,178.71 | 10,616.15 | 58 | 192 / 393,216 |
| PyTorch compile FP32 CUDA | 1 | 5,433.54 | 4,302.00 | 184 | 192 / 393,216 |
| PyTorch compile FP16 CUDA | 1 | 10,117.33 | 4,671.75 | 99 | 192 / 393,216 |

Every row replays the frozen two 96-token sequences used for KV260 parity. Prompt positions use the fixture input; continuation positions feed back the backend's own greedy token. Tokenization, model loading, compilation, and a complete parity warm-up are outside timing. Greedy selection is timed. CUDA rows use a resident KV cache, mask unused context positions, and synchronize after each token. FP16 uses half-precision projection inputs with FP32 dot-product outputs and FP32 attention arithmetic. The AVX2 rows replace PyTorch linear layers with a 2-bit packed ternary GEMV called from the eager forward. PyTorch attention runs on one CPU thread for every AVX2 row.
