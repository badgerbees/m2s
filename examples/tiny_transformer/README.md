# Tiny causal Transformer

This character model has a 32-symbol vocabulary, one 16-wide causal attention head, and a 32-wide feed-forward layer. All seven projection matrices are ternary. Training uses PyTorch straight-through quantization-aware training on a synthetic sentence grammar. The frozen export includes an int4 embedding table, a prompt followed by greedy generation, and held-out metrics.

```bash
make tiny-transformer
```

The target builds tiled and hybrid images at `build/tiny_transformer/{tiled,hybrid}/m2s_nano20k.fs`. Both modes use the same integer engine. Tiled stores direct 2-bit weights. Hybrid stores four-weight 7-bit codebook words and holds the RAM output while consuming the remaining lanes of a word. The build reports both routes in `build/tiny_transformer/benchmark.md` and enforces the 44-block BSRAM ceiling. Regenerate the export with `python examples/tiny_transformer/train_export.py` in the PyTorch environment.

The query, key and value projections saturate to signed int8. The BSRAM cache stores keys and values for positions 0 through 127. Each score is `Q · K >>> 2`, which applies `1/sqrt(16)`. The engine subtracts each score from the prefix maximum and uses `128 >> min(8, distance >> 5)` for the softmax numerator. A restoring integer divider normalizes the weighted values with floor rounding. The attention output projection and feed-forward layer include residual connections. The engine uses no floating point or external memory.

Verilator checks all 4,096 logits and feeds the actual hardware argmax back for generated tokens. The test fills the cache, checks that readiness deasserts, and replays the first token after reset. The board uses one byte per token and one byte per reply at 921600 baud, 8N1. Press S1 to start a new sequence after 128 tokens.
