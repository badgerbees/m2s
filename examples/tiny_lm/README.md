# Tiled Tiny LM

Tiny LM predicts the next character from a fixed window of ten characters. It uses 32 symbols, a 320 → 512 → 32 causal MLP, and 180,224 ternary weights. The PyTorch export uses straight-through quantization-aware training. Training and evaluation use separate sequences from the same synthetic sentence grammar.

## Compile and verify

```bash
make tiny-lm
```

The target compiles the frozen weights and checks 128 consecutive teacher-forced frames against 4,096 PyTorch logits. Verilator also bit-bangs the board UART and checks every predicted token. Yosys maps the memories to Gowin BSRAM and nextpnr routes the Nano 20K pinout at an 81 MHz PLL clock. The build writes `build/tiny_lm/m2s_nano20k.fs`, a JSON manifest, and `build/tiny_lm/benchmark.md`.

Regenerate the fixtures with `python examples/tiny_lm/train_export.py` in the PyTorch environment. The export includes held-out next-token accuracy and perplexity in `metrics.json`.

## Datapath and weight format

`weights.mem` contains one hexadecimal word per tile in layer, output row, and input tile order. The first lane occupies the least significant two bits. Encodings `00`, `01`, and `10` represent 0, +1, and −1. The compiler zero-pads short rows. `--lanes` sets the word width and the number of parallel products at compile time. `--accumulator-bits` selects 16 or 24 bits, and the compiler checks the worst-case accumulator range.

The core accepts complete input tiles while `ready` is high. Fill the first activation bank and then pulse `start` on a separate clock. The second bank stores hidden activations and supplies the second layer. Both banks use BSRAM. Final logits stream on `out_valid`, with `out_last` marking completion. Lane registers capture nonzero products and the reduction pipeline advances only on valid tiles. The PLL clock runs continuously.

The hidden layer applies an arithmetic right shift, ReLU, and uint4 saturation. With `rms_norm` enabled, the sum of hidden squares selects a power-of-two approximation of `4 / RMS` before the second dot product. The normalizer uses fixed integer thresholds, shifts, and saturation. The output layer right-shifts and saturates its signed logits to the requested four or eight bits. The reference checks the same integer operations in PyTorch.

## Physical token replay

```bash
openFPGALoader -b tangnano20k build/tiny_lm/m2s_nano20k.fs
python -m pip install pyserial==3.5
python examples/tiny_lm/uart_benchmark.py --port /dev/ttyUSB1
```

Press S1 before replay to clear the ten-token history to spaces. Substitute the board's enumerated serial port. The interface uses 921600 baud, 8N1, one input token byte, and one reply token byte per request. Token IDs are indices in the vocabulary in `metrics.json`. Send the next request after receiving the reply.

The build report's UART rate uses a clocked RTL replay and includes the time for both wire frames. The host runner measures throughput through the physical USB-UART bridge.

## Hybrid build

Run `make hybrid-lm` to build the tiled reference and the hybrid image, verify both against PyTorch, and compare post-route timing, resources, cycle counts, and UART throughput. The report at `build/hybrid_lm/benchmark.md` includes VCD counts over 32 consecutive inputs with the same number of simulated clock edges. Program `build/hybrid_lm/m2s_nano20k.fs` and use the same UART replay script.

The frozen export declares `input_encoding: onehot7`. Each tile contains one activation of 7. The compiler lays out the first matrix by input column so each active column read updates 32 cached hidden dot products. A changed tile adds the new column and subtracts the old column, and an unchanged tile issues neither read. Four-weight subvectors use per-layer dictionary IDs when that saves bits and direct 2-bit encodings otherwise. Up to four leading output rows are stored as LUT truth tables by default. Use `--pin-output-rows 0` to keep the whole output head in memory.

Each tile is loaded once before `start`. The one-hot path holds its coefficient registers and dot-product lanes on idle columns. The generic hybrid path uses banked eight-weight packets with clock-enabled descriptors, registered codebook outputs, and retained effective int4 inputs. `HYBRID_TAU=1 make hybrid-lm` selects the one-step deadband. A one-hot activation changes by seven steps when a character changes, so either threshold matches the frozen trajectory. Generic int4 inputs need a matching thresholded reference.

Weight streams, effective inputs, cached dot products, and intermediate activations use on-chip BSRAM. This fixed-window MLP has no attention or KV cache.
