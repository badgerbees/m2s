# M2S Tiny LM on Tang Nano 20K

Both configurations use the same frozen 180,224-weight causal character MLP.

| Metric | Tiled | Hybrid |
|---|---:|---:|
| BSRAM blocks | 30 / 46 | 27 / 46 |
| LUT4 sites | 2,438 (11.76%) | 5,825 (28.09%) |
| Routed Fmax | 114.19 MHz | 128.30 MHz |
| Core clock | 81 MHz | 81 MHz |
| Core cycles/token | 9,985 | 1,745 |
| Core latency/token | 123.27 µs | 21.54 µs |
| Exact UART token replies | 128 | 128 |
| Simulated tokens/sec at 921,600 baud | 6,913.0 | 23,295.9 |
| DUT VCD bit transitions | 17,143,748 | 6,353,620 |
| VCD reduction versus tiled | — | +62.94% |

Hybrid used τ=0 and pinned 4 leading output rows in LUTs. The first projection selects only the old and new columns of changed one-hot tiles. There are at most 832 packet slots per token across both layers, and unused first-layer slots hold the ROM, codebook and lane registers. Codebook index widths were 7 and 6 bits per four weights. The stored packets use 308,224 logical bits, versus 356,352 for the same layout with direct encoding.

The VCD totals count known DUT bit transitions across 32 consecutive frames. Idle padding gives both simulations identical stimulus and clock windows. The trace includes RTL clock transitions. UART throughput includes both serial frames and inference in simulation.
