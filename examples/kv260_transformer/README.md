# TinyStories BPE Transformer on Kria KV260

`make kv260-benchmark` replays the frozen TinyStories BPE checkpoint and held-out vectors. It compiles `--target kv260 --mode hybrid`, checks all logits and greedy IDs in Verilator, maps the design through `synth_xilinx -family xcup -uram`, and writes [the benchmark](../../build/kv260_transformer/benchmark.md). The build emits a 4 ns clock constraint and projects rates from measured RTL cycles. The [Tang Nano 20K benchmark](../../build/tiny_transformer/benchmark.md) uses completed place-and-route.

## BPE model and interface

The four width-384 layers use six 64-channel attention heads, a 96-channel FFN, and context 512. A tied rank-64 table supplies both the 2,048-token embedding and the vocabulary projection. Each 864-bit BRAM word holds one 512-lane product tile. Five 5-bit lookup IDs and one 2-bit ternary encode 16 weights per row. Twelve head-specific K/V banks hold two 256-bit halves per token and layer.

The AXI token ports are 16 bits wide. Token IDs occupy bits 10 through 0. Each accepted input produces one greedy BPE ID with `m_axis_tlast` asserted. An accepted input with `s_axis_tuser` set starts a new context. A full context accepts only a new-context beat. Output data and `m_axis_tlast` hold while `m_axis_tready` is low. The testbench compares all 2,048 internal int16 logits before accepting each reply.

```bash
python -m pip install torch tokenizers==0.20.3
make kv260-train
make kv260-benchmark
```

Training supports CUDA and CPU and downloads pinned TinyStories V2 GPT-4 train and validation data. The exported tokenizer uses byte-level BPE. See the report for the frozen run's training steps and dataset revision. The corpus and its extracts follow the dataset license. [TinyStories dataset and license](https://huggingface.co/datasets/roneneldan/TinyStories)

## Shared 5M profile

`make kv260-shared` verifies and synthesizes `shared_5m` in both modes. The model has 4,915,200 unique ternary parameters with paired-layer attention sharing, one shared FFN, and a tied rank-64 BPE embedding and output projection. Each of the six width-512 layer executions has independent KV state. The profile uses eight heads, a 1,536-channel FFN, 2,048 BPE tokens, and context 96.

The hybrid core issues 2,048 ternary products per cycle across 128 rows and 16 inputs. It stripes five-trit bytes across block RAM and UltraRAM and stores the first tile of each attention and FFN row group in LUTs. Key scoring overlaps the V projection. Pass `--lanes 1024` or `--lanes 512` to select a narrower hybrid configuration.

```bash
make kv260-train-shared
python -m m2s compile --target kv260 --mode hybrid \
  --weights examples/kv260_transformer/shared_5m/weights.json
make kv260-shared
```

After reset, the AXI sink first accepts the `boot_words` 16-bit words from `kv260_boot.mem` in file order. Each line is one hexadecimal AXI beat. The 2,048-lane build loads both weight banks over AXI. The tiled and narrower hybrid builds initialize their BRAM pages at configuration and load the UltraRAM packets over AXI. Send the first token with `s_axis_tuser` after the last loader beat. Benchmark cycles and SAIF activity start after this load. [AMD UltraRAM power-up behavior](https://docs.amd.com/r/en-US/ug573-ultrascale-memory-resources/UltraRAM-Key-Features) · [Shared workload results](../../build/kv260_transformer/shared_5m/benchmark.md)

## Task quality and continued QAT

`make task-quality` replays the frozen shared profile on 64 TinyStories prompts and one cache-boundary sequence. It measures PPL on 512 validation stories outside the checkpoint-selection split and calculates Rep-4 and Distinct-2 from captured RTL completions.

For continued QAT, run `python -m examples.kv260_transformer.train_bpe` with `--profile shared_5m`, `--init-weights` pointing to the frozen export, and a separate `--output` directory. `--target-ppl 6` stops when the selection split clears the threshold. `--init-state` loads `best.pt` and starts a fresh optimizer and learning-rate schedule. `python -m scripts.eval_task_quality freeze --state ... --output ...` exports that state and its training provenance for the independent replay.

## Earlier WikiText-2 comparison

`make kv260-character-benchmark` replays the original 64-character checkpoint with tiled and hybrid engines. It writes the [character comparison](../../build/kv260_transformer/character-benchmark.md).

Two blocks use width 64, four attention heads of width 16, a 128-wide FFN, and context 512. Embeddings are signed int4. Attention uses int8 Q/K/V, a two-bit right shift for score scaling, a power-of-two integer softmax, and floor division. There are eight dedicated KV banks, with separate key and value memories for each head. Each bank addresses both layers and stores 1,024 128-bit words. A token ID selects one embedding row directly.

Tiled uses 2-bit ternaries and processes two output rows by 16 input channels per packet. Hybrid processes 32 rows by 16 channels. A seven-bit codebook index encodes four ternaries. The LM output head's packets are LUT truth tables. Hybrid keeps the effective input and raw integer dot product for each projection. At `--tau 0`, only changed input columns contribute to the next dot product. Zero activations skip packet issue when an entire block is idle, and zero ternaries hold product registers. `--tau 1` changes the effective input; the normal benchmark uses `--tau 0` for exact parity.

The larger six-layer configurations require a different cache/weight budget. At width 384 and context 512, the raw int8 K/V arrays alone consume 2,359,296 bytes, the nominal capacity of all 64 URAM288 blocks, before partitioning by head and storing weights.

## AXI4-Stream

The core takes a single clock and synchronous active-low reset. An accepted `s_axis_tdata[7:0]` beat supplies a token ID from 0 to 63. Assert `s_axis_tuser` with a beat to start a new context and supply its first token. After 512 tokens, the input accepts only another context start. The core emits one greedy token per input beat on `m_axis_tdata[7:0]` with `m_axis_tlast` high. It holds the beat until `m_axis_tready`. The next input is accepted after the prior output transfers. The Verilator check also compares all internal int8 logits before the output handshake.

## Regenerate the checkpoint

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install pyarrow==19.0.1
make kv260-train-character
make kv260-character-benchmark
```

The exporter downloads pinned WikiText-2 Parquet files under `build/kv260_corpus` and records their SHA-256 checksums. Training uses the training split and reports completion exact match on 32 held-out validation prompts. It separately computes teacher-forced perplexity across 16,384 validation characters. Corpus extracts follow WikiText's source licensing. [WikiText-2 dataset, license and citation](https://huggingface.co/datasets/Salesforce/wikitext)
