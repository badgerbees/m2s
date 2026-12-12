# M2S Tiny LM on Tang Nano 20K

| Metric | Result |
|---|---:|
| Ternary weights | 180,224 |
| Routed BSRAM blocks | 30 / 46 (65.22%) |
| Initialized weight BSRAM blocks | 22 |
| Routed LUT4 sites | 2,438 / 20,736 (11.76%) |
| Routed Fmax | 114.19 MHz |
| Configured core clock | 81 MHz |
| Core cycles per token | 9,985 |
| Exact UART token replies | 128 |
| Simulated UART at 921,600 baud | 6,913.0 tokens/sec |

UART performance uses a clocked Verilator replay and includes both 8N1 wire frames and inference. Physical USB bridge and host scheduling time require a hardware run.
