# Contributing to M2S

Use the pinned OSS CAD Suite and setup commands in the [README](README.md). Run changes against the exported fixtures before comparing results. Use the same weights, target device, timing constraint, and placement seed when comparing area or timing. [badgerbees/m2s](https://github.com/badgerbees/m2s)

## Repository layout

| Directory | Contents |
|---|---|
| `m2s/`, `rtl_gen/` | CLI and SystemVerilog generators |
| `hw/` | Reusable RTL cores, UART logic, and the KV260 Vivado Tcl flow |
| `hw/boards/` | Board wrappers and their pin and timing constraints, grouped by board |
| `sim/`, `synth/` | Simulation, synthesis, and place-and-route runners |
| `model/`, `examples/` | Training and export code, frozen weights, and golden fixtures |
| `scripts/`, `build/` | Benchmark and hardware tools, and their generated results |

## Add a board target

1. Add the board top under `hw/boards/<board>/` and instantiate the inference core. Document its FPGA part and package, oscillator, reset polarity, and host interface. Reuse the UART logic when the board supports the existing protocol.
2. Keep the pin assignments and timing constraints beside the wrapper. Check pin numbers, I/O standards, and clock pins against the board schematic. Keep optional I/O constraints separate if the pins are shared with other peripherals.
3. Wire the top, constraints, device, and artifact name into the appropriate synthesis runner. `synth/bitstream.py` handles the Gowin board images. `synth/run.py` has the ECP5 core flow. Expose the board in the Makefile and the CLI target list in `m2s/__main__.py`. Name the image `build/m2s_<board>` followed by the target's bitstream extension.
4. Simulate the wrapper with its golden vectors, then run place-and-route with the real package constraints and require positive setup slack at the configured clock. Record the LUT count, constrained clock, routed Fmax, and programming command in the target's documentation.

## Add a compiler pass

1. Keep the weight and activation semantics in the PyTorch exports reproducible. The generators in `rtl_gen/` implement signed int4 input and output, uint4 hidden activations, per-layer arithmetic right shifts, and saturation. Keep the `m2s_core` valid/reset interface and report the actual initiation interval and latency in `rtl.json`.
2. Run the seeded and trained-policy regressions. Temporal optimizations should also be checked on sequential vectors with bubbles and reset. Use the matching PyTorch deadband reference for a nonzero threshold.
3. Compare the pass with the existing baseline on the same workload. Report post-route resources, Fmax, latency, and throughput. For switching changes, use identical VCD replay windows and state the comparison baseline.

```bash
make benchmark
make robotics
make bitstream-nano20k
make tiny-lm
```

Include the commands and measurements with the change. Keep generated logs, netlists, waveforms, and bitstreams out of commits. Markdown benchmark reports may be committed.
